# import os
# import argparse
# import torch
# from torch.utils.data import DataLoader
# from dataset import LmdbDataset, collate_fn, NUM_CLASSES, decode_prediction
# from model import build_model
# from editdistance import eval as edit_distance
# PAPER_BASELINES = {
#     'VGG+BiLSTM+CTC':             {'CAR': 0.7380, 'WAR': 0.5120},
#     'ResNet+BiLSTM+Attn (paper)': {'CAR': 0.8803, 'WAR': 0.7112},
# }

# def compute_car_war(preds, targets):
#     car_sum = 0
#     war_sum = 0
#     for pred, gt in zip(preds, targets):
#         ed = edit_distance(pred, gt)
#         N  = max(len(gt), 1)
#         car_sum += 1 - ed / N
#         if ed == 0:
#             war_sum += 1
#     n = len(preds)
#     return car_sum / max(n, 1), war_sum / max(n, 1)

# @torch.no_grad()
# def run_eval(args):
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     print(f"Evaluating on: {device}")
#     valid_path = os.path.join(args.data_dir, 'valid')
#     if not os.path.exists(valid_path):
#         valid_path = os.path.join(args.data_dir, 'val')
#     print(f"Data: {valid_path}")
#     val_ds = LmdbDataset(root=valid_path, max_label_len=args.batch_max_length, imgH=args.imgH, imgW=args.imgW, augment=False)
#     val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, collate_fn=collate_fn, pin_memory=True)
#     model = build_model(NUM_CLASSES, config={
#         'input_channel': 1, 'imgH': args.imgH, 'imgW': args.imgW,
#         'hidden_size': args.hidden_size, 'batch_max_length': args.batch_max_length,
#         'num_fiducial': args.num_fiducial, 'dropout': 0.0}).to(device)
#     model.load_state_dict(torch.load(args.saved_model, map_location=device))
#     model.eval()
#     print(f"Loaded: {args.saved_model}")
#     all_preds, all_gts = [], []
#     for images, labels, raw_texts in val_loader:
#         images = images.to(device)
#         labels = labels.to(device)
#         preds = model(images, labels, is_train=False)
#         pred_ids = preds.argmax(dim=-1)
#         for i in range(pred_ids.size(0)):
#             all_preds.append(decode_prediction(pred_ids[i].tolist()))
#             all_gts.append(raw_texts[i])
#     car, war = compute_car_war(all_preds, all_gts)
#     print(f"\n{'='*65}")
#     print(f"  GNHK Handwriting Recognition - Evaluation Results")
#     print(f"{'='*65}")
#     print(f"  {'Model':<45}  {'CAR':>7}  {'WAR':>7}")
#     print(f"  {'-'*60}")
#     for name, scores in PAPER_BASELINES.items():
#         print(f"  {name:<45}  {scores['CAR']:>7.4f}  {scores['WAR']:>7.4f}")
#     print(f"  {'-'*60}")
#     marker = 'BEST' if car > max(v['CAR'] for v in PAPER_BASELINES.values()) else '--->'
#     print(f"  {marker} TPS+ResNet+GatedCNN+BiLSTM+Attn (Ours)  {car:>7.4f}  {war:>7.4f}")
#     print(f"{'='*65}")
#     delta_car = car - PAPER_BASELINES['ResNet+BiLSTM+Attn (paper)']['CAR']
#     delta_war = war - PAPER_BASELINES['ResNet+BiLSTM+Attn (paper)']['WAR']
#     print(f"\n  Delta vs paper baseline:")
#     print(f"    CAR: {'+' if delta_car>=0 else ''}{delta_car*100:.2f}%")
#     print(f"    WAR: {'+' if delta_war>=0 else ''}{delta_war*100:.2f}%")
#     print(f"  Total samples: {len(all_gts)}")
#     with open('eval_predictions.txt', 'w') as f:
#         f.write("GT\tPred\tCorrect\n")
#         for gt, pred in zip(all_gts, all_preds):
#             f.write(f"{gt}\t{pred}\t{'Y' if gt==pred else 'N'}\n")
#     with open('eval_summary.txt', 'w') as f:
#         f.write(f"Model: TPS+ResNet+GatedCNN+BiLSTM+Attn\n")
#         f.write(f"Checkpoint: {args.saved_model}\n")
#         f.write(f"CAR: {car:.4f} ({car*100:.2f}%)\n")
#         f.write(f"WAR: {war:.4f} ({war*100:.2f}%)\n")
#         f.write(f"Samples: {len(all_gts)}\n")
#     print(f"  Saved: eval_predictions.txt, eval_summary.txt")
#     return car, war

# def get_args():
#     p = argparse.ArgumentParser()
#     p.add_argument('--data_dir',         default='../../recognition/gnhk_lmdb')
#     p.add_argument('--saved_model',      default='saved_models/hybrid_gnhk/best_accuracy.pth')
#     p.add_argument('--batch_size',       type=int, default=64)
#     p.add_argument('--batch_max_length', type=int, default=25)
#     p.add_argument('--imgH',             type=int, default=32)
#     p.add_argument('--imgW',             type=int, default=100)
#     p.add_argument('--hidden_size',      type=int, default=256)
#     p.add_argument('--num_fiducial',     type=int, default=20)
#     return p.parse_args()

# if __name__ == '__main__':
#     run_eval(get_args())
import os
import argparse
import torch
from torch.utils.data import DataLoader
from dataset import LmdbDataset, collate_fn, NUM_CLASSES, decode_prediction
from model import build_model
from editdistance import eval as edit_distance

PAPER_BASELINES = {
    'VGG+BiLSTM+CTC':             {'CAR': 0.7380, 'WAR': 0.5120},
    'ResNet+BiLSTM+Attn (paper)': {'CAR': 0.8803, 'WAR': 0.7112},
}


def compute_car_war(preds, targets):
    car_sum = war_sum = 0
    for pred, gt in zip(preds, targets):
        ed = edit_distance(pred, gt)
        N  = max(len(gt), 1)
        car_sum += 1 - ed / N
        if ed == 0:
            war_sum += 1
    n = max(len(preds), 1)
    return car_sum / n, war_sum / n


@torch.no_grad()
def run_eval(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Evaluating on: {device}")

    valid_path = os.path.join(args.data_dir, 'valid')
    if not os.path.exists(valid_path):
        valid_path = os.path.join(args.data_dir, 'val')
    print(f"Data: {valid_path}")

    val_ds = LmdbDataset(
        root=valid_path,
        max_label_len=args.batch_max_length,
        imgH=args.imgH,
        imgW=args.imgW,
        augment=False
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=True
    )

    model = build_model(NUM_CLASSES, config={
        'input_channel'   : 1,
        'imgH'            : args.imgH,
        'imgW'            : args.imgW,
        'hidden_size'     : args.hidden_size,
        'batch_max_length': args.batch_max_length,
        'num_fiducial'    : args.num_fiducial,
        'num_gated_layers': args.num_gated_layers,   # ← passed through now
        'dropout'         : 0.0,                      # no dropout at eval
    }).to(device)

    # Load checkpoint — handles both raw state_dict and wrapped checkpoints
    ckpt = torch.load(args.saved_model, map_location=device)
    state = ckpt.get('model_state', ckpt)
    model.load_state_dict(state)
    model.eval()
    print(f"Loaded: {args.saved_model}")
    print(f"Gated layers: {args.num_gated_layers} | Hidden: {args.hidden_size}\n")

    all_preds, all_gts = [], []
    for images, labels, raw_texts in val_loader:
        images = images.to(device)
        labels = labels.to(device)
        preds  = model(images, labels, is_train=False)
        pred_ids = preds.argmax(dim=-1)
        for i in range(pred_ids.size(0)):
            all_preds.append(decode_prediction(pred_ids[i].tolist()))
            all_gts.append(raw_texts[i])

    car, war = compute_car_war(all_preds, all_gts)

    print(f"\n{'='*65}")
    print(f"  GNHK Handwriting Recognition - Evaluation Results")
    print(f"{'='*65}")
    print(f"  {'Model':<45}  {'CAR':>7}  {'WAR':>7}")
    print(f"  {'-'*60}")
    for name, scores in PAPER_BASELINES.items():
        print(f"  {name:<45}  {scores['CAR']:>7.4f}  {scores['WAR']:>7.4f}")
    print(f"  {'-'*60}")
    marker = 'BEST' if car > max(v['CAR'] for v in PAPER_BASELINES.values()) else '---->'
    print(f"  {marker} TPS+ResNet+GatedCNN+BiLSTM+Attn (Ours)  {car:>7.4f}  {war:>7.4f}")
    print(f"{'='*65}")

    base = PAPER_BASELINES['ResNet+BiLSTM+Attn (paper)']
    delta_car = car - base['CAR']
    delta_war = war - base['WAR']
    print(f"\n  Delta vs paper baseline:")
    print(f"    CAR: {'+' if delta_car >= 0 else ''}{delta_car*100:.2f}%")
    print(f"    WAR: {'+' if delta_war >= 0 else ''}{delta_war*100:.2f}%")
    print(f"  Total samples: {len(all_gts)}")

    with open('eval_predictions.txt', 'w') as f:
        f.write("GT\tPred\tCorrect\n")
        for gt, pred in zip(all_gts, all_preds):
            f.write(f"{gt}\t{pred}\t{'Y' if gt == pred else 'N'}\n")

    with open('eval_summary.txt', 'w') as f:
        f.write(f"Model: TPS+ResNet+GatedCNN({args.num_gated_layers}L)+BiLSTM+Attn\n")
        f.write(f"Checkpoint: {args.saved_model}\n")
        f.write(f"CAR: {car:.4f} ({car*100:.2f}%)\n")
        f.write(f"WAR: {war:.4f} ({war*100:.2f}%)\n")
        f.write(f"Samples: {len(all_gts)}\n")

    print(f"  Saved: eval_predictions.txt, eval_summary.txt")
    return car, war


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir',          default='../../recognition/gnhk_lmdb')
    p.add_argument('--saved_model',       default='saved_models/hybrid_gnhk/best_accuracy.pth')
    p.add_argument('--batch_size',        type=int,   default=64)
    p.add_argument('--batch_max_length',  type=int,   default=25)
    p.add_argument('--imgH',              type=int,   default=32)
    p.add_argument('--imgW',              type=int,   default=100)
    p.add_argument('--hidden_size',       type=int,   default=256)
    p.add_argument('--num_fiducial',      type=int,   default=20)
    p.add_argument('--num_gated_layers',  type=int,   default=8,
                   help='Number of gated CNN layers (must match checkpoint)')
    return p.parse_args()


if __name__ == '__main__':
    run_eval(get_args())
