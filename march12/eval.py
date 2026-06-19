"""
eval.py — HVLT Evaluation: Greedy + Beam Search + comparison table

Usage:
  python3 eval.py \
    --saved_model saved_models/hvlt_combined/best_accuracy.pth \
    --lmdb_dir /path/to/gnhk_lmdb \
    --use_beam --beam_width 5
"""

import os, argparse
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from editdistance import eval as edit_distance

from dataset import (LmdbDataset, GNHKJsonDataset, collate_fn,
                     NUM_CLASSES, decode_prediction,
                     GO_IDX, EOS_IDX, PAD_IDX)
from model import load_checkpoint

PAPER_BASELINES = [
    ('None+None+CTC   (Paper)',       0.405, 0.000),
    ('TPS+BiLSTM+CTC  (Paper)',       0.416, 0.000),
    ('None+None+Attn  (Paper)',       0.587, 0.430),
    ('TPS+None+Attn   (Paper)',       0.764, 0.453),
    ('None+BiLSTM+Attn(Paper)',       0.808, 0.377),
    ('TPS+BiLSTM+Attn (Paper best)',  0.861, 0.502),
]


def compute_car_war(preds, gts):
    car_sum = war_sum = 0.0
    for pred, gt in zip(preds, gts):
        ed = edit_distance(pred, gt)
        N  = max(len(gt), 1)
        car_sum += 1.0 - ed / N
        war_sum += 1.0 if ed == 0 else 0.0
    n = max(len(preds), 1)
    return car_sum / n, war_sum / n


@torch.no_grad()
def evaluate_greedy(model, loader, device):
    model.eval()
    all_preds, all_gts = [], []
    for images, labels, raw_texts in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images, labels, is_train=False)
        pred_ids = logits.argmax(dim=-1)
        for i in range(pred_ids.size(0)):
            all_preds.append(decode_prediction(pred_ids[i].tolist()))
            all_gts.append(raw_texts[i])
    return compute_car_war(all_preds, all_gts), all_preds, all_gts


@torch.no_grad()
def beam_search_batch(model, images, max_len, beam_width, device):
    B = images.size(0)
    results = []
    memory = model.encode(images)
    for b in range(B):
        mem   = memory[b:b+1]
        beams = [(0.0, [GO_IDX])]
        done  = []
        for step in range(max_len + 1):
            new_beams = []
            for log_prob, seq in beams:
                if seq[-1] == EOS_IDX:
                    done.append((log_prob, seq))
                    continue
                tgt = torch.tensor([seq], dtype=torch.long, device=device)
                pad_len = max_len + 2 - tgt.size(1)
                if pad_len > 0:
                    tgt = F.pad(tgt, (0, pad_len), value=PAD_IDX)
                logits   = model.decode_step(mem, tgt)
                step_idx = min(len(seq) - 1, logits.size(1) - 1)
                log_probs = F.log_softmax(logits[0, step_idx], dim=-1)
                topk_lp, topk_ids = log_probs.topk(beam_width)
                for k in range(beam_width):
                    new_beams.append((log_prob + topk_lp[k].item(),
                                      seq + [topk_ids[k].item()]))
            if not new_beams:
                break
            new_beams.sort(key=lambda x: x[0] / max(len(x[1]), 1), reverse=True)
            beams = new_beams[:beam_width]
            if all(s[-1] == EOS_IDX for _, s in beams):
                done.extend(beams)
                break
        done.extend(beams)
        done.sort(key=lambda x: x[0] / max(len(x[1]), 1), reverse=True)
        best = done[0][1][1:] if done else []
        results.append(decode_prediction(best))
    return results


@torch.no_grad()
def evaluate_beam(model, loader, device, max_len, beam_width=5):
    model.eval()
    all_preds, all_gts = [], []
    for bi, (images, labels, raw_texts) in enumerate(loader):
        images = images.to(device)
        preds  = beam_search_batch(model, images, max_len, beam_width, device)
        all_preds.extend(preds)
        all_gts.extend(raw_texts)
        done = min((bi + 1) * loader.batch_size, len(loader.dataset))
        print(f'  Beam: {done}/{len(loader.dataset)}', end='\r')
    print()
    return compute_car_war(all_preds, all_gts), all_preds, all_gts


def print_table(results):
    paper_best = max(c for _, c, _ in PAPER_BASELINES)
    print(f'\n{"="*72}')
    print(f'  GNHK Recognition Results — HVLT vs Paper Baselines')
    print(f'{"="*72}')
    print(f'  {"Method":<44}  {"CAR":>7}  {"WAR":>7}  Note')
    print(f'  {"─"*62}')
    for name, car, war in PAPER_BASELINES:
        print(f'  {name:<44}  {car:>7.4f}  {war:>7.4f}')
    print(f'  {"─"*62}')
    for method, car, war in results:
        tag = 'BEST ★' if car > paper_best else '------'
        print(f'  {method:<44}  {car:>7.4f}  {war:>7.4f}  {tag}')
    print(f'{"="*72}')
    pb_car = PAPER_BASELINES[-1][1]
    pb_war = PAPER_BASELINES[-1][2]
    best_method, best_car, best_war = max(results, key=lambda x: x[1])
    print(f'\n  Best: {best_method}')
    print(f'  Δ CAR vs paper best: {(best_car - pb_car) * 100:+.2f}%')
    print(f'  Δ WAR vs paper best: {(best_war - pb_war) * 100:+.2f}%')


def print_samples(preds, gts, n=20):
    print(f'\n  {"Ground Truth":<25}  {"Predicted":<25}  OK?')
    print(f'  {"─"*55}')
    for gt, pred in list(zip(gts, preds))[:n]:
        print(f'  {gt:<25}  {pred:<25}  {"OK" if pred == gt else "X"}')


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Evaluating on: {device}')

    config = dict(
        d_model       = args.d_model,
        nhead         = args.nhead,
        num_layers    = args.num_layers,
        dim_ff        = args.dim_ff,
        dropout       = 0.0,
        max_label_len = args.max_label_len,
    )
    model = load_checkpoint(args.saved_model, NUM_CLASSES, config, device)

    # Build validation dataset
    if args.lmdb_dir:
        val_ds = None
        for sub in ['valid', 'val']:
            vp = os.path.join(args.lmdb_dir, sub)
            if os.path.exists(vp):
                val_ds = LmdbDataset(vp, args.max_label_len,
                                     args.imgH, args.imgW, augment=False)
                break
        if val_ds is None:
            raise FileNotFoundError(
                f'No valid/ or val/ subfolder found in {args.lmdb_dir}')
    elif args.json_dir:
        val_ds = GNHKJsonDataset(args.json_dir, args.max_label_len,
                                  args.imgH, args.imgW, augment=False)
    else:
        raise ValueError('Provide --lmdb_dir or --json_dir')

    val_loader = DataLoader(
        val_ds,
        batch_size  = args.batch_size,
        shuffle     = False,
        num_workers = 4,
        collate_fn  = collate_fn,
        pin_memory  = True,
    )
    print(f'Val: {len(val_ds)} samples\n')

    results   = []
    preds_map = {}
    ref_gts   = None

    # ── Greedy ────────────────────────────────────────────────
    print('Running greedy...')
    (g_car, g_war), g_preds, g_gts = evaluate_greedy(model, val_loader, device)
    results.append(('HVLT Greedy (ours)', g_car, g_war))
    preds_map['greedy'] = g_preds
    ref_gts = g_gts
    print(f'  CAR: {g_car:.4f}  WAR: {g_war:.4f}')

    # ── Beam Search ───────────────────────────────────────────
    if args.use_beam:
        print(f'\nRunning beam search (w={args.beam_width})...')
        (b_car, b_war), b_preds, _ = evaluate_beam(
            model, val_loader, device, args.max_label_len, args.beam_width)
        results.append((f'HVLT Beam w={args.beam_width} (ours)', b_car, b_war))
        preds_map['beam'] = b_preds
        print(f'  CAR: {b_car:.4f}  WAR: {b_war:.4f}')

    # ── Report ────────────────────────────────────────────────
    print_table(results)

    if args.show_samples:
        best_key = 'beam' if 'beam' in preds_map else 'greedy'
        print_samples(preds_map[best_key], ref_gts, args.num_samples)

    # ── Save results ──────────────────────────────────────────
    save_dir = os.path.dirname(args.saved_model)
    out = os.path.join(save_dir, 'eval_results.txt')
    with open(out, 'w') as f:
        for n, c, w in PAPER_BASELINES:
            f.write(f'{n}: CAR={c:.4f} WAR={w:.4f}\n')
        f.write('\n')
        for n, c, w in results:
            f.write(f'{n}: CAR={c:.4f} WAR={w:.4f}\n')
    print(f'\nSaved → {out}')


def get_args():
    p = argparse.ArgumentParser(description='HVLT Evaluation — GNHK')
    p.add_argument('--saved_model',   required=True,
                   help='Path to best_accuracy.pth checkpoint')
    p.add_argument('--lmdb_dir',      default=None,
                   help='Root of gnhk_lmdb (contains valid/ subfolder)')
    p.add_argument('--json_dir',      default=None,
                   help='Folder of raw GNHK JSON+image files')
    p.add_argument('--batch_size',    type=int,   default=32)
    p.add_argument('--max_label_len', type=int,   default=25)
    p.add_argument('--imgH',          type=int,   default=128)
    p.add_argument('--imgW',          type=int,   default=512)
    p.add_argument('--d_model',       type=int,   default=512)
    p.add_argument('--nhead',         type=int,   default=8)
    p.add_argument('--num_layers',    type=int,   default=6)
    p.add_argument('--dim_ff',        type=int,   default=2048)
    p.add_argument('--use_beam',      action='store_true', default=False)
    p.add_argument('--beam_width',    type=int,   default=5)
    p.add_argument('--show_samples',  action='store_true', default=True)
    p.add_argument('--num_samples',   type=int,   default=20)
    return p.parse_args()


if __name__ == '__main__':
    main(get_args())