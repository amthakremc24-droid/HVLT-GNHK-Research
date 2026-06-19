import os
import argparse
import torch
import torch.nn.functional as F

from dataset import get_dataloaders, NUM_CLASSES, decode_prediction, EOS_IDX
from model import build_model


# ─────────────────────────────────────────────
def compute_car_war(preds, targets):
    correct_words = 0
    total_chars   = 0
    correct_chars = 0
    for pred, gt in zip(preds, targets):
        if pred == gt:
            correct_words += 1
        total_chars   += max(len(gt), len(pred))
        matches = sum(p == g for p, g in zip(pred, gt))
        correct_chars += matches
    n = len(preds)
    car = correct_chars / max(total_chars, 1)
    war = correct_words / max(n, 1)
    return car, war


# ─────────────────────────────────────────────
# GREEDY DECODING (original)
# ─────────────────────────────────────────────
@torch.no_grad()
def evaluate_greedy(model, loader, device, batch_max_length):
    model.eval()
    all_preds, all_gts = [], []

    for batch_idx, (images, labels, raw_texts) in enumerate(loader):
        images = images.to(device)
        labels = labels.to(device)

        preds    = model(images, labels, is_train=False)
        pred_ids = preds.argmax(dim=-1)

        for i in range(pred_ids.size(0)):
            pred_str = decode_prediction(pred_ids[i].tolist())
            all_preds.append(pred_str)
            all_gts.append(raw_texts[i])

        if (batch_idx + 1) % 10 == 0:
            print(f"  Processed {(batch_idx + 1) * loader.batch_size} samples...",
                  end='\r')

    car, war = compute_car_war(all_preds, all_gts)
    return car, war, all_preds, all_gts


# ─────────────────────────────────────────────
# BEAM SEARCH DECODING
# ─────────────────────────────────────────────
@torch.no_grad()
def beam_search_decode(model, images, batch_max_length, beam_width, device):
    """
    Beam search decoding for attention-based sequence model.
    Runs one image at a time for simplicity and correctness.

    Args:
        model:           trained model
        images:          (B, C, H, W) tensor
        batch_max_length: max sequence length
        beam_width:      number of beams (3-5 recommended)
        device:          cuda or cpu

    Returns:
        list of predicted strings, one per image
    """
    from dataset import GO_IDX, EOS_IDX, PAD_IDX

    B = images.size(0)
    results = []

    for b in range(B):
        img = images[b:b+1]  # (1, C, H, W)

        # Each beam: (score, token_list)
        beams = [(0.0, [GO_IDX])]
        completed = []

        for step in range(batch_max_length + 1):
            new_beams = []

            for score, tokens in beams:
                if tokens[-1] == EOS_IDX:
                    completed.append((score, tokens))
                    continue

                # Build label tensor from current tokens
                label = torch.tensor(tokens, dtype=torch.long).unsqueeze(0).to(device)
                # Pad to batch_max_length + 2
                pad_len = batch_max_length + 2 - label.size(1)
                if pad_len > 0:
                    label = F.pad(label, (0, pad_len), value=PAD_IDX)

                # Forward pass
                logits = model(img, label, is_train=False)  # (1, T, C)
                # Get logits at current step position
                step_idx = min(len(tokens) - 1, logits.size(1) - 1)
                log_probs = F.log_softmax(logits[0, step_idx], dim=-1)

                # Get top beam_width tokens
                topk_scores, topk_ids = log_probs.topk(beam_width)

                for k in range(beam_width):
                    new_score = score + topk_scores[k].item()
                    new_tokens = tokens + [topk_ids[k].item()]
                    new_beams.append((new_score, new_tokens))

            if not new_beams:
                break

            # Keep top beam_width beams (normalize by length to avoid short bias)
            new_beams.sort(key=lambda x: x[0] / max(len(x[1]), 1), reverse=True)
            beams = new_beams[:beam_width]

            # If all beams ended with EOS, stop
            if all(t[-1] == EOS_IDX for _, t in beams):
                completed.extend(beams)
                break

        # Add remaining beams to completed
        completed.extend(beams)

        # Pick best completed sequence
        if completed:
            completed.sort(key=lambda x: x[0] / max(len(x[1]), 1), reverse=True)
            best_tokens = completed[0][1]
        else:
            best_tokens = beams[0][1] if beams else [EOS_IDX]

        results.append(decode_prediction(best_tokens[1:]))  # skip GO_IDX

    return results


@torch.no_grad()
def evaluate_beam(model, loader, device, batch_max_length, beam_width=5):
    model.eval()
    all_preds, all_gts = [], []

    for batch_idx, (images, labels, raw_texts) in enumerate(loader):
        images = images.to(device)
        labels = labels.to(device)

        preds = beam_search_decode(
            model, images, batch_max_length, beam_width, device
        )
        all_preds.extend(preds)
        all_gts.extend(raw_texts)

        if (batch_idx + 1) % 5 == 0:
            processed = min((batch_idx + 1) * loader.batch_size, len(loader.dataset))
            print(f"  Processed {processed}/{len(loader.dataset)} samples...",
                  end='\r')

    car, war = compute_car_war(all_preds, all_gts)
    return car, war, all_preds, all_gts


# ─────────────────────────────────────────────
def print_samples(all_preds, all_gts, n=20):
    print(f"\n{'─'*55}")
    print(f"  {'Ground Truth':<25}  {'Predicted':<25}  Match")
    print(f"{'─'*55}")
    for i in range(min(n, len(all_preds))):
        gt   = all_gts[i]
        pred = all_preds[i]
        mark = "✅" if pred == gt else "❌"
        print(f"  {gt:<25}  {pred:<25}  {mark}")
    print(f"{'─'*55}")


# ─────────────────────────────────────────────
def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🔍 Evaluating on: {device}")
    if device.type == 'cuda':
        print(f"   GPU: {torch.cuda.get_device_name(0)}")

    _, val_loader = get_dataloaders(
        root_dir      = args.data_dir,
        batch_size    = args.batch_size,
        imgH          = args.imgH,
        imgW          = args.imgW,
        max_label_len = args.batch_max_length,
        num_workers   = args.workers,
    )

    model = build_model(NUM_CLASSES, config={
        'input_channel'   : 1,
        'imgH'            : args.imgH,
        'imgW'            : args.imgW,
        'hidden_size'     : args.hidden_size,
        'batch_max_length': args.batch_max_length,
        'num_fiducial'    : args.num_fiducial,
        'dropout'         : args.dropout,
    }).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"📐 Model parameters: {total_params:,}")

    if not os.path.exists(args.saved_model):
        print(f"\n❌ Model file not found: {args.saved_model}")
        return

    model.load_state_dict(torch.load(args.saved_model, map_location=device))
    print(f"✅ Loaded weights from: {args.saved_model}")

    # ── Greedy evaluation ─────────────────────
    print(f"\n📊 Running GREEDY decoding...")
    print(f"Evaluating on validation set ({len(val_loader.dataset)} samples)...")
    g_car, g_war, g_preds, g_gts = evaluate_greedy(
        model, val_loader, device, args.batch_max_length
    )
    print(f"\n  Greedy  → CAR: {g_car:.4f} ({g_car*100:.2f}%)  "
          f"WAR: {g_war:.4f} ({g_war*100:.2f}%)")

    # ── Beam search evaluation ─────────────────
    print(f"\n📊 Running BEAM SEARCH decoding (beam={args.beam_width})...")
    print(f"   Note: beam search is slower — please wait...")
    b_car, b_war, b_preds, b_gts = evaluate_beam(
        model, val_loader, device, args.batch_max_length,
        beam_width=args.beam_width
    )
    print(f"\n  Beam({args.beam_width}) → CAR: {b_car:.4f} ({b_car*100:.2f}%)  "
          f"WAR: {b_war:.4f} ({b_war*100:.2f}%)")

    # ── Final results ──────────────────────────
    gain_car = (b_car - g_car) * 100
    gain_war = (b_war - g_war) * 100

    print(f"\n{'='*65}")
    print(f"  FINAL EVALUATION RESULTS")
    print(f"{'='*65}")
    print(f"  Total samples            : {len(g_gts)}")
    print(f"")
    print(f"  {'Method':<20} {'CAR':>10} {'WAR':>10}")
    print(f"  {'─'*42}")
    print(f"  {'Greedy':<20} {g_car:>10.4f} {g_war:>10.4f}")
    print(f"  {'Beam Search':<20} {b_car:>10.4f} {b_war:>10.4f}")
    print(f"  {'Gain':<20} {gain_car:>+10.2f}% {gain_war:>+10.2f}%")
    print(f"{'='*65}")

    print(f"\n📊 COMPARISON TABLE")
    print(f"{'─'*65}")
    print(f"  {'Model':<38} {'CAR':>8} {'WAR':>8}")
    print(f"{'─'*65}")
    print(f"  {'GNHK Paper (BiLSTM+Attn)':<38} {'0.8610':>8} {'0.5510':>8}")
    print(f"  {'Your BiLSTM model (Clova)':<38} {'0.8803':>8} {'0.7112':>8}")
    print(f"  {'Your Hybrid (Greedy)':<38} {g_car:>8.4f} {g_war:>8.4f}")
    print(f"  {'Your Hybrid (Beam Search)':<38} {b_car:>8.4f} {b_war:>8.4f}")
    print(f"{'─'*65}")

    if args.show_samples:
        print(f"\n--- Greedy Samples ---")
        print_samples(g_preds, g_gts, n=args.num_samples)
        print(f"\n--- Beam Search Samples ---")
        print_samples(b_preds, b_gts, n=args.num_samples)

    # ── Save results ───────────────────────────
    results_path = os.path.join(
        os.path.dirname(args.saved_model), 'eval_results_beam.txt'
    )
    with open(results_path, 'w') as f:
        f.write(f"Model: {args.saved_model}\n")
        f.write(f"Total samples: {len(g_gts)}\n\n")
        f.write(f"Greedy:      CAR={g_car:.4f}  WAR={g_war:.4f}\n")
        f.write(f"Beam({args.beam_width}):    CAR={b_car:.4f}  WAR={b_war:.4f}\n")
        f.write(f"Gain:        CAR={gain_car:+.2f}%  WAR={gain_war:+.2f}%\n\n")
        f.write(f"Comparison:\n")
        f.write(f"GNHK Paper        CAR=0.8610  WAR=0.5510\n")
        f.write(f"Your BiLSTM       CAR=0.8803  WAR=0.7112\n")
        f.write(f"Your Hybrid Greedy  CAR={g_car:.4f}  WAR={g_war:.4f}\n")
        f.write(f"Your Hybrid Beam    CAR={b_car:.4f}  WAR={b_war:.4f}\n")
    print(f"\n💾 Results saved to: {results_path}")


def get_args():
    p = argparse.ArgumentParser(
        description='Evaluate with Greedy + Beam Search decoding')
    p.add_argument('--data_dir',         default='data')
    p.add_argument('--saved_model',
                   default='saved_models/hybrid_gnhk/best_accuracy.pth')
    p.add_argument('--batch_size',       type=int,   default=16)
    p.add_argument('--batch_max_length', type=int,   default=25)
    p.add_argument('--imgH',             type=int,   default=32)
    p.add_argument('--imgW',             type=int,   default=100)
    p.add_argument('--hidden_size',      type=int,   default=256)
    p.add_argument('--num_fiducial',     type=int,   default=20)
    p.add_argument('--dropout',          type=float, default=0.15)
    p.add_argument('--workers',          type=int,   default=4)
    p.add_argument('--beam_width',       type=int,   default=5,
                   help='Beam width for beam search (3-10, default 5)')
    p.add_argument('--show_samples',     action='store_true', default=True)
    p.add_argument('--num_samples',      type=int,   default=20)
    return p.parse_args()


if __name__ == '__main__':
    main(get_args())
# import os
# import argparse
# import torch

# from dataset import get_dataloaders, NUM_CLASSES, decode_prediction, EOS_IDX
# from model import build_model


# # ─────────────────────────────────────────────
# # Exact same compute_car_war as train.py
# # ─────────────────────────────────────────────
# def compute_car_war(preds, targets):
#     correct_words = 0
#     total_chars   = 0
#     correct_chars = 0
#     for pred, gt in zip(preds, targets):
#         if pred == gt:
#             correct_words += 1
#         total_chars   += max(len(gt), len(pred))
#         matches = sum(p == g for p, g in zip(pred, gt))
#         correct_chars += matches
#     n = len(preds)
#     car = correct_chars / max(total_chars, 1)
#     war = correct_words / max(n, 1)
#     return car, war


# # ─────────────────────────────────────────────
# # Evaluate on full dataset (val or test split)
# # ─────────────────────────────────────────────
# @torch.no_grad()
# def evaluate(model, loader, device, batch_max_length, split_name="Val"):
#     model.eval()
#     all_preds = []
#     all_gts   = []

#     for batch_idx, (images, labels, raw_texts) in enumerate(loader):
#         images = images.to(device)
#         labels = labels.to(device)

#         preds    = model(images, labels, is_train=False)
#         pred_ids = preds.argmax(dim=-1)

#         for i in range(pred_ids.size(0)):
#             pred_str = decode_prediction(pred_ids[i].tolist())
#             all_preds.append(pred_str)
#             all_gts.append(raw_texts[i])

#         # Progress indicator every 10 batches
#         if (batch_idx + 1) % 10 == 0:
#             print(f"  Processed {(batch_idx + 1) * loader.batch_size} samples...",
#                   end='\r')

#     car, war = compute_car_war(all_preds, all_gts)
#     return car, war, all_preds, all_gts


# # ─────────────────────────────────────────────
# # Sample predictions printer
# # ─────────────────────────────────────────────
# def print_samples(all_preds, all_gts, n=20):
#     print(f"\n{'─'*55}")
#     print(f"  {'Ground Truth':<25}  {'Predicted':<25}  Match")
#     print(f"{'─'*55}")
#     for i in range(min(n, len(all_preds))):
#         gt   = all_gts[i]
#         pred = all_preds[i]
#         mark = "✅" if pred == gt else "❌"
#         print(f"  {gt:<25}  {pred:<25}  {mark}")
#     print(f"{'─'*55}")


# # ─────────────────────────────────────────────
# # Main
# # ─────────────────────────────────────────────
# def main(args):
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     print(f"\n🔍 Evaluating on: {device}")
#     if device.type == 'cuda':
#         print(f"   GPU: {torch.cuda.get_device_name(0)}")

#     # ── Data ──────────────────────────────────
#     # Uses same get_dataloaders as train.py
#     # val_loader gives the held-out validation set
#     _, val_loader = get_dataloaders(
#         root_dir      = args.data_dir,
#         batch_size    = args.batch_size,
#         imgH          = args.imgH,
#         imgW          = args.imgW,
#         max_label_len = args.batch_max_length,
#         num_workers   = args.workers,
#     )

#     # ── Model — same config as train.py ───────
#     model = build_model(NUM_CLASSES, config={
#         'input_channel'   : 1,
#         'imgH'            : args.imgH,
#         'imgW'            : args.imgW,
#         'hidden_size'     : args.hidden_size,
#         'batch_max_length': args.batch_max_length,
#         'num_fiducial'    : args.num_fiducial,
#         'dropout'         : args.dropout,
#     }).to(device)

#     total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
#     print(f"📐 Model parameters: {total_params:,}")

#     # ── Load weights ──────────────────────────
#     if not os.path.exists(args.saved_model):
#         print(f"\n❌ Model file not found: {args.saved_model}")
#         print("   Make sure the path is correct.")
#         return

#     model.load_state_dict(torch.load(args.saved_model, map_location=device))
#     print(f"✅ Loaded weights from: {args.saved_model}")
#     print(f"\nEvaluating on validation set ({len(val_loader.dataset)} samples)...")

#     # ── Run evaluation ────────────────────────
#     car, war, all_preds, all_gts = evaluate(
#         model, val_loader, device, args.batch_max_length
#     )

#     cer = 1.0 - car

#     # ── Print results ─────────────────────────
#     print(f"\n{'='*60}")
#     print(f"  FINAL EVALUATION RESULTS")
#     print(f"{'='*60}")
#     print(f"  Total samples            : {len(all_gts)}")
#     print(f"")
#     print(f"  Character Accuracy (CAR) : {car:.4f}  ({car*100:.2f}%)")
#     print(f"  Word Accuracy      (WAR) : {war:.4f}  ({war*100:.2f}%)")
#     print(f"  Character Error    (CER) : {cer:.4f}  ({cer*100:.2f}%)")
#     print(f"{'='*60}")

#     # ── Comparison table ──────────────────────
#     print(f"\n📊 COMPARISON TABLE")
#     print(f"{'─'*65}")
#     print(f"  {'Model':<35} {'CAR':>8} {'WAR':>8}")
#     print(f"{'─'*65}")
#     print(f"  {'GNHK Paper (BiLSTM+Attn)':<35} {'0.8610':>8} {'0.5510':>8}")
#     print(f"  {'Your BiLSTM model (Clova)':<35} {'0.8803':>8} {'0.7112':>8}")
#     print(f"  {'Your Hybrid Gated CNN (this)':<35} {car:>8.4f} {war:>8.4f}")
#     print(f"{'─'*65}")

#     # ── Sample predictions ────────────────────
#     if args.show_samples:
#         print_samples(all_preds, all_gts, n=args.num_samples)

#     # ── Save results to file ──────────────────
#     results_path = os.path.join(
#         os.path.dirname(args.saved_model), 'eval_results.txt'
#     )
#     with open(results_path, 'w') as f:
#         f.write(f"Model: {args.saved_model}\n")
#         f.write(f"Total samples: {len(all_gts)}\n\n")
#         f.write(f"CAR: {car:.4f} ({car*100:.2f}%)\n")
#         f.write(f"WAR: {war:.4f} ({war*100:.2f}%)\n")
#         f.write(f"CER: {cer:.4f} ({cer*100:.2f}%)\n\n")
#         f.write(f"Comparison:\n")
#         f.write(f"GNHK Paper       CAR=0.8610  WAR=0.5510\n")
#         f.write(f"Your BiLSTM      CAR=0.8803  WAR=0.7112\n")
#         f.write(f"Your Hybrid CNN  CAR={car:.4f}  WAR={war:.4f}\n")
#     print(f"\n💾 Results saved to: {results_path}")


# def get_args():
#     p = argparse.ArgumentParser(
#         description='Evaluate Hybrid TPS+ResNet+GatedCNN+BiLSTM+Attn on GNHK')

#     # Must match train.py defaults exactly
#     p.add_argument('--data_dir',         default='data')
#     p.add_argument('--saved_model',
#                    default='saved_models/hybrid_gnhk_512/best_accuracy.pth')
#     p.add_argument('--batch_size',       type=int,   default=16)
#     p.add_argument('--batch_max_length', type=int,   default=25)
#     p.add_argument('--imgH',             type=int,   default=32)
#     p.add_argument('--imgW',             type=int,   default=100)
#     p.add_argument('--hidden_size',      type=int,   default=512)
#     p.add_argument('--num_fiducial',     type=int,   default=20)
#     p.add_argument('--dropout',          type=float, default=0.15)
#     p.add_argument('--workers',          type=int,   default=4)

#     # Display options
#     p.add_argument('--show_samples',     action='store_true', default=True,
#                    help='Print sample predictions vs ground truth')
#     p.add_argument('--num_samples',      type=int,   default=20,
#                    help='Number of sample predictions to show')

#     return p.parse_args()


# if __name__ == '__main__':
#     main(get_args())
