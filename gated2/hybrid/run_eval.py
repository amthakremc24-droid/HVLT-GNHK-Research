
# # # import torch
# # # import os
# # # import sys

# # # # ── adjust these imports to match your project structure ──
# # # from model import build_model          # your model file
# # # from dataset import get_dataloaders 
# # # from utils import AttnLabelConverter   # your label converter
# # # from tta_ensemble_eval import (
# # #     evaluate,
# # #     find_best_temperature
# # # )

# # # # ─────────────────────────────────────────────
# # # # CONFIG — edit these to match your setup
# # # # ─────────────────────────────────────────────
# # # DEVICE        = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# # # NUM_CLASSES   = 97          # ← your actual num_classes
# # # BATCH_SIZE    = 64
# # # MODEL_DIR     = 'saved_models/hybrid_combined4'
# # # CHARACTERS    = 'your_character_set_here'  # ← your charset string

# # # # Checkpoint paths — add all .pth files you want to ensemble
# # # MODEL_PATHS = [
# # #     os.path.join(MODEL_DIR, 'best_accuracy.pth'),
# # #     # Add more if you have them:
# # #     # os.path.join(MODEL_DIR, 'iter_140000.pth'),
# # #     # os.path.join(MODEL_DIR, 'iter_120000.pth'),
# # # ]

# # # # ─────────────────────────────────────────────
# # # # SETUP
# # # # ─────────────────────────────────────────────
# # # converter   = AttnLabelConverter(CHARACTERS)
# # # test_loader = get_test_loader(batch_size=BATCH_SIZE)

# # # def build_fn(num_classes):
# # #     return build_model(num_classes, config={
# # #         'num_gated_layers': 8,   # ← match what you trained with
# # #         'hidden_size'     : 256, # ← match what you trained with
# # #         'dropout'         : 0.15,
# # #     })

# # # # ─────────────────────────────────────────────
# # # # STEP 1: Find best temperature on val set
# # # # ─────────────────────────────────────────────
# # # # Uncomment to run temperature search first:
# # # # val_loader = get_val_loader(batch_size=BATCH_SIZE)
# # # # model_single = build_fn(NUM_CLASSES).to(DEVICE)
# # # # model_single.load_state_dict(torch.load(MODEL_PATHS[0], map_location=DEVICE))
# # # # best_T = find_best_temperature(model_single, val_loader, converter, DEVICE)

# # # best_T = 1.0  # ← replace with result from above after running

# # # # ─────────────────────────────────────────────
# # # # STEP 2: Run Ensemble + TTA evaluation
# # # # ─────────────────────────────────────────────
# # # car, results = evaluate(
# # #     model_paths    = MODEL_PATHS,
# # #     build_model_fn = build_fn,
# # #     num_classes    = NUM_CLASSES,
# # #     test_loader    = test_loader,
# # #     converter      = converter,
# # #     device         = DEVICE,
# # #     use_tta        = True,      # ← TTA on
# # #     use_beam       = False,     # ← set True for beam search (single model only)
# # #     beam_width     = 5,
# # #     temperature    = best_T,
# # # )

# # # # ─────────────────────────────────────────────
# # # # STEP 3: Save error analysis
# # # # ─────────────────────────────────────────────
# # # with open('error_analysis.txt', 'w') as f:
# # #     f.write(f"CAR: {car:.4f}\n\n")
# # #     f.write("=== WRONG PREDICTIONS ===\n")
# # #     for r in results:
# # #         if not r['correct']:
# # #             f.write(f"GT: {r['gt']:<30} PRED: {r['pred']}\n")

# # # print("\n📄 Error analysis saved to error_analysis.txt")
# # """
# # run_eval.py
# # Full evaluation script — Greedy + TTA + Beam Search + Ensemble.

# # Usage examples:

# #   # Single model, greedy only (fastest):
# #   python3 run_eval.py --saved_models saved_models/hybrid_combined4/best_accuracy.pth

# #   # Single model, all three decoding methods:
# #   python3 run_eval.py \
# #       --saved_models saved_models/hybrid_combined4/best_accuracy.pth \
# #       --use_tta --use_beam

# #   # Ensemble of multiple checkpoints with TTA:
# #   python3 run_eval.py \
# #       --saved_models saved_models/hybrid_gnhk/best_accuracy.pth \
# #                      saved_models/hybrid_combined3/best_accuracy.pth \
# #                      saved_models/hybrid_combined4/best_accuracy.pth \
# #       --use_tta

# #   # Find best temperature first, then evaluate:
# #   python3 run_eval.py \
# #       --saved_models saved_models/hybrid_combined4/best_accuracy.pth \
# #       --find_temperature --use_tta
# # """

# # import os
# # import argparse
# # import torch
# # from torch.utils.data import DataLoader

# # # ── Your exact imports — no utils file needed ──
# # from dataset import (
# #     LmdbDataset,
# #     collate_fn,
# #     NUM_CLASSES,
# #     decode_prediction,
# # )
# # from tta_ensemble_eval import (
# #     compute_car_war,
# #     forward_probs,
# #     probs_to_texts,
# #     tta_single_model,
# #     ensemble_tta,
# #     beam_search,
# #     find_best_temperature,
# #     load_model,
# # )

# # # Paper baselines for comparison table
# # PAPER_BASELINES = {
# #     'GNHK Paper (BiLSTM+Attn)':  {'CAR': 0.8610, 'WAR': 0.5510},
# #     'Your BiLSTM (Clova)':        {'CAR': 0.8803, 'WAR': 0.7112},
# # }


# # # ─────────────────────────────────────────────
# # # Greedy Evaluation
# # # ─────────────────────────────────────────────

# # @torch.no_grad()
# # def evaluate_greedy(models, val_loader, device, max_len, temperature=1.0):
# #     """Simple greedy decoding. If multiple models, averages their probs."""
# #     all_preds, all_gts = [], []

# #     for images, labels, raw_texts in val_loader:
# #         images = images.to(device)

# #         if len(models) == 1:
# #             probs = forward_probs(models[0], images, max_len, temperature)
# #         else:
# #             # Simple ensemble without TTA
# #             all_p = [forward_probs(m, images, max_len, temperature)
# #                      for m in models]
# #             probs = torch.stack(all_p).mean(0)

# #         preds = probs_to_texts(probs)
# #         all_preds.extend(preds)
# #         all_gts.extend(raw_texts)

# #     return compute_car_war(all_preds, all_gts), all_preds, all_gts


# # # ─────────────────────────────────────────────
# # # TTA Evaluation
# # # ─────────────────────────────────────────────

# # @torch.no_grad()
# # def evaluate_tta(models, val_loader, device, max_len, temperature=1.0):
# #     """TTA across all models (ensemble if multiple)."""
# #     all_preds, all_gts = [], []

# #     for batch_idx, (images, labels, raw_texts) in enumerate(val_loader):
# #         images = images.to(device)
# #         probs  = ensemble_tta(models, images, max_len, temperature)
# #         preds  = probs_to_texts(probs)
# #         all_preds.extend(preds)
# #         all_gts.extend(raw_texts)

# #         if (batch_idx + 1) % 20 == 0:
# #             done = min((batch_idx + 1) * val_loader.batch_size,
# #                        len(val_loader.dataset))
# #             print(f"  TTA: {done}/{len(val_loader.dataset)}", end='\r')

# #     print()
# #     return compute_car_war(all_preds, all_gts), all_preds, all_gts


# # # ─────────────────────────────────────────────
# # # Beam Search Evaluation (single model only)
# # # ─────────────────────────────────────────────

# # @torch.no_grad()
# # def evaluate_beam(model, val_loader, device, max_len, beam_width=5):
# #     """Beam search decoding — slower but most accurate."""
# #     all_preds, all_gts = [], []

# #     for batch_idx, (images, labels, raw_texts) in enumerate(val_loader):
# #         images = images.to(device)
# #         preds  = beam_search(model, images, max_len, beam_width)
# #         all_preds.extend(preds)
# #         all_gts.extend(raw_texts)

# #         done = min((batch_idx + 1) * val_loader.batch_size,
# #                    len(val_loader.dataset))
# #         print(f"  Beam: {done}/{len(val_loader.dataset)}", end='\r')

# #     print()
# #     return compute_car_war(all_preds, all_gts), all_preds, all_gts


# # # ─────────────────────────────────────────────
# # # Print Samples
# # # ─────────────────────────────────────────────

# # def print_samples(preds, gts, n=20, title="Samples"):
# #     print(f"\n  {title}")
# #     print(f"  {'─'*58}")
# #     print(f"  {'Ground Truth':<25}  {'Predicted':<25}  OK?")
# #     print(f"  {'─'*58}")
# #     for gt, pred in list(zip(gts, preds))[:n]:
# #         mark = "✅" if pred == gt else "❌"
# #         print(f"  {gt:<25}  {pred:<25}  {mark}")
# #     print(f"  {'─'*58}")


# # # ─────────────────────────────────────────────
# # # Results Table
# # # ─────────────────────────────────────────────

# # def print_results_table(results):
# #     """
# #     results: list of (method_name, CAR, WAR)
# #     """
# #     print(f"\n{'='*65}")
# #     print(f"  EVALUATION RESULTS")
# #     print(f"{'='*65}")
# #     print(f"  {'Model / Method':<38}  {'CAR':>7}  {'WAR':>7}")
# #     print(f"  {'─'*55}")

# #     for name, scores in PAPER_BASELINES.items():
# #         print(f"  {name:<38}  {scores['CAR']:>7.4f}  {scores['WAR']:>7.4f}")

# #     print(f"  {'─'*55}")

# #     best_car = max(s['CAR'] for s in PAPER_BASELINES.values())
# #     for method, car, war in results:
# #         marker = "★ " if car > best_car else "  "
# #         print(f"  {marker}{method:<36}  {car:>7.4f}  {war:>7.4f}")

# #     print(f"{'='*65}")

# #     # Delta vs paper best
# #     paper_car = PAPER_BASELINES['GNHK Paper (BiLSTM+Attn)']['CAR']
# #     paper_war = PAPER_BASELINES['GNHK Paper (BiLSTM+Attn)']['WAR']
# #     if results:
# #         best_method, best_car, best_war = max(results, key=lambda x: x[1])
# #         print(f"\n  Best method : {best_method}")
# #         print(f"  vs GNHK paper baseline:")
# #         d_car = (best_car - paper_car) * 100
# #         d_war = (best_war - paper_war) * 100
# #         print(f"    CAR: {'+' if d_car>=0 else ''}{d_car:.2f}%")
# #         print(f"    WAR: {'+' if d_war>=0 else ''}{d_war:.2f}%")


# # # ─────────────────────────────────────────────
# # # Save Results
# # # ─────────────────────────────────────────────

# # def save_results(save_dir, results, preds_dict, gts):
# #     os.makedirs(save_dir, exist_ok=True)

# #     # Summary
# #     summary_path = os.path.join(save_dir, 'eval_summary.txt')
# #     with open(summary_path, 'w') as f:
# #         f.write("GNHK Evaluation Summary\n")
# #         f.write("="*50 + "\n\n")
# #         for name, scores in PAPER_BASELINES.items():
# #             f.write(f"{name}: CAR={scores['CAR']:.4f}  WAR={scores['WAR']:.4f}\n")
# #         f.write("\n")
# #         for method, car, war in results:
# #             f.write(f"{method}: CAR={car:.4f}  WAR={war:.4f}\n")

# #     # Predictions per method
# #     for method, preds in preds_dict.items():
# #         safe_name = method.lower().replace(' ', '_').replace('(', '').replace(')', '')
# #         pred_path = os.path.join(save_dir, f'predictions_{safe_name}.txt')
# #         with open(pred_path, 'w') as f:
# #             f.write("GT\tPred\tCorrect\n")
# #             for gt, pred in zip(gts, preds):
# #                 f.write(f"{gt}\t{pred}\t{'Y' if gt==pred else 'N'}\n")

# #     print(f"\n  Results saved to: {save_dir}/")


# # # ─────────────────────────────────────────────
# # # Main
# # # ─────────────────────────────────────────────

# # def main(args):
# #     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# #     print(f"\n{'='*65}")
# #     print(f"  GNHK Evaluation — Device: {device}")
# #     if device.type == 'cuda':
# #         print(f"  GPU: {torch.cuda.get_device_name(0)}")
# #     print(f"{'='*65}\n")

# #     # ── Config passed to load_model ───────────────────────────
# #     model_config = {
# #         'imgH':             args.imgH,
# #         'imgW':             args.imgW,
# #         'hidden_size':      args.hidden_size,
# #         'cnn_out':          512,
# #         'num_gated_layers': args.num_gated_layers,
# #     }

# #     # ── Load models ───────────────────────────────────────────
# #     print(f"Loading {len(args.saved_models)} model(s)...")
# #     models = []
# #     for path in args.saved_models:
# #         if not os.path.exists(path):
# #             print(f"  WARNING: not found — {path}")
# #             continue
# #         m = load_model(path, NUM_CLASSES, model_config, device)
# #         models.append(m)

# #     if not models:
# #         print("No models loaded. Check your --saved_models paths.")
# #         return

# #     total_params = sum(p.numel() for p in models[0].parameters()
# #                        if p.requires_grad)
# #     print(f"Model params: {total_params:,}\n")

# #     # ── Validation DataLoader ─────────────────────────────────
# #     valid_path = os.path.join(args.data_dir, 'valid')
# #     if not os.path.exists(valid_path):
# #         valid_path = os.path.join(args.data_dir, 'val')

# #     val_ds = LmdbDataset(
# #         root          = valid_path,
# #         max_label_len = args.batch_max_length,
# #         imgH          = args.imgH,
# #         imgW          = args.imgW,
# #         augment       = False
# #     )
# #     val_loader = DataLoader(
# #         val_ds,
# #         batch_size  = args.batch_size,
# #         shuffle     = False,
# #         num_workers = args.workers,
# #         collate_fn  = collate_fn,
# #         pin_memory  = True
# #     )
# #     print(f"Val samples: {len(val_ds)}\n")

# #     # ── Temperature search ────────────────────────────────────
# #     temperature = args.temperature
# #     if args.find_temperature:
# #         temperature = find_best_temperature(
# #             models[0], val_loader, device, args.batch_max_length
# #         )

# #     # ── Run evaluations ───────────────────────────────────────
# #     all_results  = []
# #     all_preds    = {}
# #     reference_gts = None

# #     # 1. Greedy
# #     print("Running greedy decoding...")
# #     (g_car, g_war), g_preds, g_gts = evaluate_greedy(
# #         models, val_loader, device,
# #         args.batch_max_length, temperature
# #     )
# #     label = f"GatedCNN Greedy ({'ensemble' if len(models)>1 else 'single'})"
# #     all_results.append((label, g_car, g_war))
# #     all_preds['greedy'] = g_preds
# #     reference_gts = g_gts
# #     print(f"  Greedy → CAR: {g_car:.4f}  WAR: {g_war:.4f}")

# #     # 2. TTA
# #     if args.use_tta:
# #         print("\nRunning TTA decoding (5 augmentations)...")
# #         (t_car, t_war), t_preds, _ = evaluate_tta(
# #             models, val_loader, device,
# #             args.batch_max_length, temperature
# #         )
# #         label = f"GatedCNN TTA ({'ensemble' if len(models)>1 else 'single'})"
# #         all_results.append((label, t_car, t_war))
# #         all_preds['tta'] = t_preds
# #         print(f"  TTA    → CAR: {t_car:.4f}  WAR: {t_war:.4f}")

# #     # 3. Beam Search (single model only — use best/first model)
# #     if args.use_beam:
# #         print(f"\nRunning beam search (width={args.beam_width})...")
# #         print("  Note: this is slow — ~1-2 sec per batch")
# #         (b_car, b_war), b_preds, _ = evaluate_beam(
# #             models[0], val_loader, device,
# #             args.batch_max_length, args.beam_width
# #         )
# #         all_results.append((f"GatedCNN Beam (w={args.beam_width})", b_car, b_war))
# #         all_preds['beam'] = b_preds
# #         print(f"  Beam   → CAR: {b_car:.4f}  WAR: {b_war:.4f}")

# #     # ── Print results ─────────────────────────────────────────
# #     print_results_table(all_results)

# #     # ── Sample predictions ────────────────────────────────────
# #     if args.show_samples and reference_gts:
# #         best_method = max(all_results, key=lambda x: x[1])[0]
# #         best_key    = ('beam'   if 'Beam' in best_method else
# #                        'tta'    if 'TTA'  in best_method else
# #                        'greedy')
# #         print_samples(all_preds[best_key], reference_gts,
# #                       n=args.num_samples,
# #                       title=f"Sample Predictions ({best_method})")

# #     # ── Save ──────────────────────────────────────────────────
# #     save_dir = os.path.dirname(args.saved_models[0])
# #     save_results(save_dir, all_results, all_preds, reference_gts)


# # # ─────────────────────────────────────────────
# # # Args
# # # ─────────────────────────────────────────────

# # def get_args():
# #     p = argparse.ArgumentParser(
# #         description='GNHK Evaluation — Greedy / TTA / Beam / Ensemble'
# #     )
# #     p.add_argument('--saved_models',    nargs='+', required=True,
# #                    help='One or more .pth checkpoint paths')
# #     p.add_argument('--data_dir',        default='../../recognition/gnhk_lmdb')
# #     p.add_argument('--batch_size',      type=int,   default=64)
# #     p.add_argument('--batch_max_length',type=int,   default=25)
# #     p.add_argument('--imgH',            type=int,   default=32)
# #     p.add_argument('--imgW',            type=int,   default=100)
# #     p.add_argument('--hidden_size',     type=int,   default=256)
# #     p.add_argument('--num_gated_layers',type=int,   default=8)
# #     p.add_argument('--workers',         type=int,   default=4)

# #     # Decoding options
# #     p.add_argument('--use_tta',         action='store_true', default=False)
# #     p.add_argument('--use_beam',        action='store_true', default=False)
# #     p.add_argument('--beam_width',      type=int,   default=5)
# #     p.add_argument('--temperature',     type=float, default=1.0)
# #     p.add_argument('--find_temperature',action='store_true', default=False)

# #     # Display
# #     p.add_argument('--show_samples',    action='store_true', default=True)
# #     p.add_argument('--num_samples',     type=int,   default=20)

# #     return p.parse_args()


# # if __name__ == '__main__':
# #     main(get_args())
# """
# run_eval.py — GNHK Evaluation
# Matches your exact dataset.py and model.py exactly.
# No utils, no tta_ensemble_eval, no external dependencies.

# Run:
#     # Single model
#     python3 run_eval.py \
#         --saved_models saved_models/hybrid_combined4/best_accuracy.pth \
#         --data_dir /home/mca/anushri_research_paper/project/recognition/gnhk_lmdb \
#         --hidden_size 256

#     # Ensemble (multiple checkpoints)
#     python3 run_eval.py \
#         --saved_models saved_models/hybrid_gnhk/best_accuracy.pth \
#                        saved_models/hybrid_combined3/best_accuracy.pth \
#                        saved_models/hybrid_combined4/best_accuracy.pth \
#         --data_dir /home/mca/anushri_research_paper/project/recognition/gnhk_lmdb \
#         --hidden_size 256

#     # With TTA
#     python3 run_eval.py \
#         --saved_models saved_models/hybrid_combined4/best_accuracy.pth \
#         --data_dir /home/mca/anushri_research_paper/project/recognition/gnhk_lmdb \
#         --hidden_size 256 --use_tta
# """

# import os
# import argparse
# import torch
# import torch.nn.functional as F
# from torch.utils.data import DataLoader

# # ── Exact imports from your dataset.py ────────────────────────────────────────
# from dataset import (
#     LmdbDataset,
#     collate_fn,
#     NUM_CLASSES,
#     decode_prediction,
#     GO_IDX,
#     EOS_IDX,
#     PAD_IDX,
# )

# # ── Exact import from your model.py ───────────────────────────────────────────
# from model import HybridTextRecognizer

# try:
#     from editdistance import eval as edit_dist
# except ImportError:
#     def edit_dist(a, b):
#         m, n = len(a), len(b)
#         dp = list(range(n + 1))
#         for i in range(1, m + 1):
#             prev, dp[0] = dp[0], i
#             for j in range(1, n + 1):
#                 prev, dp[j] = dp[j], prev if a[i-1] == b[j-1] \
#                               else 1 + min(prev, dp[j], dp[j-1])
#         return dp[n]

# # ── Paper baselines for comparison ────────────────────────────────────────────
# PAPER_BASELINES = {
#     'VGG+BiLSTM+Attn':    {'CAR': 0.7830, 'WAR': 0.5270},
#     'ResNet+BiLSTM+Attn': {'CAR': 0.8070, 'WAR': 0.5720},
#     'TRBA':               {'CAR': 0.8200, 'WAR': 0.5880},
# }


# # ─────────────────────────────────────────────────────────────────────────────
# # Auto-detect num_gated_layers from checkpoint keys
# # ─────────────────────────────────────────────────────────────────────────────
# def detect_num_gated_layers(state_dict):
#     indices = set()
#     for k in state_dict.keys():
#         parts = k.split('.')
#         # key format: GatedCNN.gated_layers.N.xxx
#         if (len(parts) >= 3
#                 and parts[0] == 'GatedCNN'
#                 and parts[1] == 'gated_layers'
#                 and parts[2].isdigit()):
#             indices.add(int(parts[2]))
#     return max(indices) + 1 if indices else 6


# # ─────────────────────────────────────────────────────────────────────────────
# # Load model — handles all checkpoint formats, auto-detects layer count
# # ─────────────────────────────────────────────────────────────────────────────
# def load_model(path, args, device):
#     raw = torch.load(path, map_location=device)

#     # Unwrap common checkpoint dict formats
#     if isinstance(raw, dict):
#         for key in ('model_state', 'model_state_dict', 'state_dict'):
#             if key in raw:
#                 raw = raw[key]
#                 break

#     # Strip DataParallel 'module.' prefix
#     state = {k.replace('module.', ''): v for k, v in raw.items()}

#     # Auto-detect gated layers from actual checkpoint
#     n_layers = detect_num_gated_layers(state)
#     name = os.path.basename(os.path.dirname(path))
#     print(f"  [{name}] gated_layers={n_layers}, hidden_size={args.hidden_size}")

#     # Build model matching your model.py HybridTextRecognizer.__init__ exactly:
#     #   def __init__(self, num_classes, input_channel=1, imgH=32, imgW=100,
#     #                hidden_size=256, batch_max_length=25, num_fiducial=20,
#     #                num_gated_layers=6, dropout=0.15):
#     model = HybridTextRecognizer(
#         num_classes      = NUM_CLASSES,
#         input_channel    = 1,
#         imgH             = args.imgH,
#         imgW             = args.imgW,
#         hidden_size      = args.hidden_size,
#         batch_max_length = args.batch_max_length,
#         num_fiducial     = args.num_fiducial,
#         num_gated_layers = n_layers,
#         dropout          = 0.0,   # always 0 at inference — disables all dropout
#     ).to(device)

#     model.load_state_dict(state, strict=True)
#     model.eval()

#     # Belt-and-suspenders: force all BN layers into eval mode too
#     for m in model.modules():
#         if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
#             m.eval()

#     return model


# # ─────────────────────────────────────────────────────────────────────────────
# # Build validation DataLoader using your LmdbDataset + collate_fn
# # ─────────────────────────────────────────────────────────────────────────────
# def get_val_loader(args):
#     val_path = os.path.join(args.data_dir, 'valid')
#     val_ds = LmdbDataset(
#         root          = val_path,
#         max_label_len = args.batch_max_length,
#         imgH          = args.imgH,
#         imgW          = args.imgW,
#         augment       = False,   # never augment at eval
#     )
#     return DataLoader(
#         val_ds,
#         batch_size  = args.batch_size,
#         shuffle     = False,
#         num_workers = args.num_workers,
#         collate_fn  = collate_fn,
#         pin_memory  = True,
#     )


# # ─────────────────────────────────────────────────────────────────────────────
# # TTA augmentations — pure tensor ops, no PIL needed
# # ─────────────────────────────────────────────────────────────────────────────
# def tta_augments(images):
#     """
#     Returns 5 augmented versions of input images.
#     images: [B, 1, H, W] normalized to [-1, 1]
#     """
#     k = torch.tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]],
#                      dtype=torch.float32, device=images.device)
#     k = (k / k.sum()).view(1, 1, 3, 3).expand(images.size(1), 1, 3, 3)
#     blurred = F.conv2d(images, k, padding=1, groups=images.size(1))

#     return [
#         images,                                            # original
#         torch.clamp(images * 1.10, -1.0, 1.0),           # brighter
#         torch.clamp(images * 0.90, -1.0, 1.0),           # darker
#         blurred,                                           # gaussian blur
#         torch.clamp(2.0 * images - blurred, -1.0, 1.0),  # sharpened
#     ]


# # ─────────────────────────────────────────────────────────────────────────────
# # Greedy decode — single model, single pass
# # ─────────────────────────────────────────────────────────────────────────────
# @torch.no_grad()
# def greedy_decode(model, images, device):
#     B     = images.size(0)
#     dummy = torch.zeros(B, model.batch_max_length + 1,
#                         dtype=torch.long, device=device)
#     # model.forward(x, text, is_train=False) — your exact signature
#     logits   = model(images, dummy, is_train=False)   # [B, T, num_classes]
#     pred_ids = logits.argmax(dim=2)                   # [B, T]
#     return [decode_prediction(pred_ids[b].tolist()) for b in range(B)]


# # ─────────────────────────────────────────────────────────────────────────────
# # Ensemble greedy — sum logits across all models then argmax
# # ─────────────────────────────────────────────────────────────────────────────
# @torch.no_grad()
# def ensemble_decode(models, images, device):
#     B          = images.size(0)
#     dummy      = torch.zeros(B, models[0].batch_max_length + 1,
#                              dtype=torch.long, device=device)
#     sum_logits = None
#     for m in models:
#         out        = m(images, dummy, is_train=False)
#         sum_logits = out if sum_logits is None else sum_logits + out
#     pred_ids = sum_logits.argmax(dim=2)
#     return [decode_prediction(pred_ids[b].tolist()) for b in range(B)]


# # ─────────────────────────────────────────────────────────────────────────────
# # TTA + Ensemble — average softmax probs over augments × models
# # ─────────────────────────────────────────────────────────────────────────────
# @torch.no_grad()
# def tta_ensemble_decode(models, images, device):
#     B         = images.size(0)
#     dummy     = torch.zeros(B, models[0].batch_max_length + 1,
#                             dtype=torch.long, device=device)
#     augs      = tta_augments(images)
#     sum_probs = None
#     for aug in augs:
#         for m in models:
#             logits    = m(aug, dummy, is_train=False)
#             probs     = torch.softmax(logits, dim=-1)
#             sum_probs = probs if sum_probs is None else sum_probs + probs
#     pred_ids = sum_probs.argmax(dim=2)
#     return [decode_prediction(pred_ids[b].tolist()) for b in range(B)]


# # ─────────────────────────────────────────────────────────────────────────────
# # CAR + WAR using Levenshtein edit distance
# # ─────────────────────────────────────────────────────────────────────────────
# def compute_metrics(all_preds, all_targets):
#     total_chars   = 0
#     correct_chars = 0
#     correct_words = 0

#     for pred, gt in zip(all_preds, all_targets):
#         ed             = edit_dist(pred, gt)
#         ref_len        = max(len(pred), len(gt), 1)
#         correct_chars += ref_len - ed
#         total_chars   += ref_len
#         if pred == gt:
#             correct_words += 1

#     n   = len(all_preds)
#     CAR = correct_chars / total_chars if total_chars else 0.0
#     WAR = correct_words / n           if n           else 0.0
#     return CAR, WAR


# # ─────────────────────────────────────────────────────────────────────────────
# # Main
# # ─────────────────────────────────────────────────────────────────────────────
# def main(args):
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

#     print('\n' + '=' * 65)
#     print(f'  GNHK Evaluation  —  Device: {device}')
#     if device.type == 'cuda':
#         print(f'  GPU: {torch.cuda.get_device_name(0)}')
#     print('=' * 65 + '\n')

#     # Load models
#     print(f'Loading {len(args.saved_models)} model(s)...')
#     models = []
#     for path in args.saved_models:
#         print(f'  {path}')
#         models.append(load_model(path, args, device))
#     print()

#     # Data
#     val_loader = get_val_loader(args)
#     print(f'Validation samples: {len(val_loader.dataset)}\n')

#     # Pick decode mode
#     use_tta      = args.use_tta
#     use_ensemble = len(models) > 1

#     if use_tta and use_ensemble:
#         mode_label = 'TTA + Ensemble'
#     elif use_tta:
#         mode_label = 'TTA'
#     elif use_ensemble:
#         mode_label = 'Ensemble'
#     else:
#         mode_label = 'Greedy'

#     print(f'Mode: {mode_label}')
#     print('Evaluating...\n')

#     all_preds   = []
#     all_targets = []

#     for batch_idx, (images, labels, raw_texts) in enumerate(val_loader):
#         images = images.to(device)

#         if use_tta:
#             preds = tta_ensemble_decode(models, images, device)
#         elif use_ensemble:
#             preds = ensemble_decode(models, images, device)
#         else:
#             preds = greedy_decode(models[0], images, device)

#         all_preds.extend(preds)
#         all_targets.extend(raw_texts)

#         if (batch_idx + 1) % 20 == 0:
#             done = min((batch_idx + 1) * args.batch_size,
#                        len(val_loader.dataset))
#             print(f'  {done}/{len(val_loader.dataset)} done...')

#     # Metrics
#     CAR, WAR = compute_metrics(all_preds, all_targets)

#     # Print table
#     sep = '─' * 65
#     print('\n' + sep)
#     print(f"  {'Method':<32} {'CAR':>8} {'WAR':>8}")
#     print(sep)
#     for baseline, scores in PAPER_BASELINES.items():
#         print(f"  {baseline:<32} {scores['CAR']:>7.2%} {scores['WAR']:>7.2%}")
#     print(sep)
#     our_label = f'Ours ({mode_label})'
#     print(f"  {our_label:<32} {CAR:>7.2%} {WAR:>7.2%}  ◄")
#     print(sep)

#     best_base_CAR = max(v['CAR'] for v in PAPER_BASELINES.values())
#     best_base_WAR = max(v['WAR'] for v in PAPER_BASELINES.values())
#     print(f'\n  Δ CAR vs best baseline: {CAR - best_base_CAR:+.2%}')
#     print(f'  Δ WAR vs best baseline: {WAR - best_base_WAR:+.2%}\n')

#     # Save results
#     out_dir  = os.path.dirname(args.saved_models[0])
#     out_path = os.path.join(out_dir, 'eval_results.txt')
#     with open(out_path, 'w') as f:
#         f.write(f'Models : {args.saved_models}\n')
#         f.write(f'Mode   : {mode_label}\n\n')
#         f.write(f'CAR = {CAR:.4f} ({CAR:.2%})\n')
#         f.write(f'WAR = {WAR:.4f} ({WAR:.2%})\n')
#         f.write(f'ΔCAR = {CAR - best_base_CAR:+.4f}\n')
#         f.write(f'ΔWAR = {WAR - best_base_WAR:+.4f}\n')
#     print(f'Results saved → {out_path}')


# # ─────────────────────────────────────────────────────────────────────────────
# # Args
# # ─────────────────────────────────────────────────────────────────────────────
# def get_args():
#     p = argparse.ArgumentParser(description='GNHK Evaluation')
#     p.add_argument('--saved_models',     nargs='+', required=True,
#                    help='One or more checkpoint .pth paths')
#     p.add_argument('--data_dir',         required=True,
#                    help='Root dir containing valid/ lmdb subfolder')
#     p.add_argument('--hidden_size',      type=int,   default=256)
#     p.add_argument('--imgH',             type=int,   default=32)
#     p.add_argument('--imgW',             type=int,   default=100)
#     p.add_argument('--batch_max_length', type=int,   default=25)
#     p.add_argument('--num_fiducial',     type=int,   default=20)
#     p.add_argument('--batch_size',       type=int,   default=64)
#     p.add_argument('--num_workers',      type=int,   default=4)
#     p.add_argument('--use_tta',          action='store_true',
#                    help='Enable test-time augmentation (5 augments averaged)')
#     return p.parse_args()


# if __name__ == '__main__':
#     main(get_args())

import os
import argparse
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import math

# -- Project Imports --
from dataset import (
    LmdbDataset, collate_fn, NUM_CLASSES, 
    decode_prediction, GO_IDX, EOS_IDX, PAD_IDX
)
from model import HybridTextRecognizer

try:
    from editdistance import eval as edit_dist
except ImportError:
    def edit_dist(a, b):
        m, n = len(a), len(b)
        dp = list(range(n + 1))
        for i in range(1, m + 1):
            prev, dp[0] = dp[0], i
            for j in range(1, n + 1):
                prev, dp[j] = dp[j], prev if a[i-1] == b[j-1] else 1 + min(prev, dp[j], dp[j-1])
        return dp[n]

PAPER_BASELINES = {
    'VGG+BiLSTM+Attn':    {'CAR': 0.7830, 'WAR': 0.5270},
    'ResNet+BiLSTM+Attn': {'CAR': 0.8070, 'WAR': 0.5720},
    'TRBA (Paper Best)':  {'CAR': 0.8200, 'WAR': 0.5880},
}

# ---------------------------------------------------------
# BEAM SEARCH LOGIC
# ---------------------------------------------------------
@torch.no_grad()
def beam_search_decode(models, images, device, beam_width=5):
    """
    Performs beam search decoding. 
    If multiple models are provided, it ensembles their probabilities.
    """
    batch_size = images.size(0)
    max_len = models[0].batch_max_length
    
    # 1. Get Logits/Probs from all models
    # Note: For efficiency in this specific hybrid architecture, we get all logits at once
    combined_probs = None
    dummy = torch.zeros(batch_size, max_len + 1, dtype=torch.long, device=device)
    
    for m in models:
        logits = m(images, dummy, is_train=False)
        probs = F.softmax(logits, dim=-1)
        combined_probs = probs if combined_probs is None else combined_probs + probs
    
    combined_probs /= len(models) # Ensemble average
    
    final_preds = []
    
    for b in range(batch_size):
        # [time_steps, num_classes]
        prob_seq = combined_probs[b] 
        
        # Sequences: list of (score, indices_list)
        beams = [(0.0, [])]
        
        for t in range(max_len):
            new_beams = []
            for score, indices in beams:
                # Get probs for current time step
                char_probs = prob_seq[t]
                top_probs, top_ids = char_probs.topk(beam_width)
                
                for i in range(beam_width):
                    p = top_probs[i].item()
                    idx = top_ids[i].item()
                    # Log-sum for stability
                    new_beams.append((score + math.log(p + 1e-9), indices + [idx]))
            
            # Keep top N
            beams = sorted(new_beams, key=lambda x: x[0], reverse=True)[:beam_width]
            
        # Select best beam and decode
        best_indices = beams[0][1]
        final_preds.append(decode_prediction(best_indices))
        
    return final_preds

# ---------------------------------------------------------
# CORE UTILS
# ---------------------------------------------------------
def detect_num_gated_layers(state_dict):
    indices = set()
    for k in state_dict.keys():
        if 'gated_layers' in k:
            parts = k.split('.')
            for p in parts:
                if p.isdigit(): indices.add(int(p))
    return max(indices) + 1 if indices else 6

def load_model(path, args, device):
    raw = torch.load(path, map_location=device)
    if isinstance(raw, dict):
        for key in ('model_state', 'model_state_dict', 'state_dict'):
            if key in raw: raw = raw[key]; break
    state = {k.replace('module.', ''): v for k, v in raw.items()}
    n_layers = detect_num_gated_layers(state)
    
    model = HybridTextRecognizer(
        num_classes=NUM_CLASSES, input_channel=1, imgH=args.imgH, imgW=args.imgW,
        hidden_size=args.hidden_size, batch_max_length=args.batch_max_length,
        num_fiducial=args.num_fiducial, num_gated_layers=n_layers, dropout=0.0
    ).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model

def compute_metrics(all_preds, all_targets):
    total_chars = 0
    correct_chars = 0
    correct_words = 0
    for pred, gt in zip(all_preds, all_targets):
        ed = edit_dist(pred, gt)
        ref_len = max(len(pred), len(gt), 1)
        correct_chars += (ref_len - ed)
        total_chars += ref_len
        if pred == gt: correct_words += 1
    return (correct_chars/total_chars), (correct_words/len(all_preds))

# ---------------------------------------------------------
# MAIN EXECUTION
# ---------------------------------------------------------
def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nEvaluating on: {device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'})")

    models = [load_model(p, args, device) for p in args.saved_models]
    
    val_ds = LmdbDataset(root=os.path.join(args.data_dir, 'valid'), 
                         max_label_len=args.batch_max_length, 
                         imgH=args.imgH, imgW=args.imgW, augment=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, 
                            num_workers=args.num_workers, collate_fn=collate_fn)

    print(f"Loaded {len(models)} models. Starting {args.beam_width}-width Beam Search...")

    all_preds, all_gts = [], []
    for i, (images, labels, texts) in enumerate(val_loader):
        images = images.to(device)
        
        # Perform Ensemble + Beam Search in one call
        preds = beam_search_decode(models, images, device, beam_width=args.beam_width)
        
        all_preds.extend(preds)
        all_gts.extend(texts)
        if (i+1) % 10 == 0:
            print(f" Progress: {min((i+1)*args.batch_size, len(val_ds))}/{len(val_ds)}", end='\r')

    car, war = compute_metrics(all_preds, all_gts)

    # OUTPUT TABLE
    print(f"\n\n{'─'*50}\n{'Method':<25} {'CAR':>10} {'WAR':>10}\n{'─'*50}")
    for k, v in PAPER_BASELINES.items():
        print(f"{k:<25} {v['CAR']:>10.2%} {v['WAR']:>10.2%}")
    print(f"{'─'*50}")
    label = f"Ours (Ens x{len(models)} + Beam)"
    print(f"{label:<25} {car:>10.2%} {war:>10.2%}  ◄")
    print(f"{'─'*50}\n")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--saved_models', nargs='+', required=True)
    parser.add_argument('--data_dir', required=True)
    parser.add_argument('--hidden_size', type=int, default=256)
    parser.add_argument('--imgH', type=int, default=32)
    parser.add_argument('--imgW', type=int, default=100)
    parser.add_argument('--batch_max_length', type=int, default=25)
    parser.add_argument('--num_fiducial', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--beam_width', type=int, default=5)
    main(parser.parse_args())