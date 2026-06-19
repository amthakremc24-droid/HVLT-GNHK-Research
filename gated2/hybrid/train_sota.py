import os
import time
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR

from dataset_sota import get_dataloaders, NUM_CLASSES, decode_prediction
from model_sota import build_model


def compute_car_war(preds, targets):
    correct_words = 0
    total_chars   = 0
    correct_chars = 0
    for pred, gt in zip(preds, targets):
        pred_n = pred.lower()
        gt_n   = gt.lower()
        if pred_n == gt_n:
            correct_words += 1
        total_chars   += max(len(gt_n), len(pred_n))
        correct_chars += sum(p == g for p, g in zip(pred_n, gt_n))
    return correct_chars / max(total_chars, 1), correct_words / max(len(preds), 1)


@torch.no_grad()
def evaluate(model, val_loader, device, batch_max_length):
    model.eval()
    all_preds, all_gts = [], []
    for images, labels, raw_texts in val_loader:
        images = images.to(device)
        labels = labels.to(device)
        preds  = model(images, labels, is_train=False)
        pred_ids = preds.argmax(dim=-1)
        for i in range(pred_ids.size(0)):
            all_preds.append(decode_prediction(pred_ids[i].tolist()))
            all_gts.append(raw_texts[i])
    model.train()
    return compute_car_war(all_preds, all_gts)


def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 Training started on: {device}")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print(f"📋 Architecture: TPS → ResNet → GatedCNN → BiLSTM → Attention")
    print(f"✨ Improvements: LabelSmoothing + LRWarmup + StrongAugment + CaseNorm + CombinedData")

    os.makedirs(args.save_dir, exist_ok=True)

    # ── Data ──────────────────────────────────────────────────────────────────
    train_loader, val_loader = get_dataloaders(
        root_dir       = args.data_dir,
        batch_size     = args.batch_size,
        imgH           = args.imgH,
        imgW           = args.imgW,
        max_label_len  = args.batch_max_length,
        num_workers    = args.workers,
        gnhk_train_dir = args.gnhk_train_dir,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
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
    print(f"📐 Parameters: {total_params:,}")

    # ── Loss with Label Smoothing ✨ ───────────────────────────────────────────
    criterion = nn.CrossEntropyLoss(
        ignore_index    = 2,
        label_smoothing = 0.1,
    ).to(device)

    # ── Optimiser ─────────────────────────────────────────────────────────────
    optimizer = optim.Adadelta(model.parameters(),
                                lr=args.lr, rho=0.95, eps=1e-8)

    # ── LR Warmup + Cosine Annealing ✨ ───────────────────────────────────────
    warmup_iters = 2000
    warmup    = LinearLR(optimizer, start_factor=0.1, end_factor=1.0,
                          total_iters=warmup_iters)
    cosine    = CosineAnnealingLR(optimizer,
                                   T_max   = args.num_iter - warmup_iters,
                                   eta_min = 1e-6)
    scheduler = SequentialLR(optimizer,
                              schedulers = [warmup, cosine],
                              milestones = [warmup_iters])

    # ── Resume ────────────────────────────────────────────────────────────────
    best_car   = 0.0
    start_iter = 1

    if args.resume and os.path.exists(args.resume):
        model.load_state_dict(torch.load(args.resume, map_location=device))
        best_car   = args.resume_car
        start_iter = args.resume_iter + 1
        print(f"▶️  Resumed from: {args.resume}  (iter {start_iter}, CAR {best_car:.4f})")

        if args.resume_lr > 0:
            # ✅ FIXED: Directly set LR to exact value from training log
            # Avoids scheduler warmup loop which causes wrong LR position
            for param_group in optimizer.param_groups:
                param_group['lr'] = args.resume_lr
            print(f"   LR set to: {args.resume_lr} (from --resume_lr)")
        else:
            # Fallback: step scheduler to position (only works if num_iter matches original)
            print(f"   Stepping scheduler to iter {args.resume_iter} position...")
            for _ in range(args.resume_iter):
                scheduler.step()
            print(f"   LR at resume: {optimizer.param_groups[0]['lr']:.6f}")
    else:
        print("🆕 Starting fresh training")

    # ── Early stopping ────────────────────────────────────────────────────────
    no_improve   = 0
    best_car_es  = best_car

    # ── Loop ──────────────────────────────────────────────────────────────────
    log_path   = os.path.join(args.save_dir, 'training_log.txt')
    iter_data  = iter(train_loader)
    start_time = time.time()

    print(f"\n{'Iter':>8}  {'Loss':>10}  {'CAR':>8}  {'WAR':>8}  {'LR':>10}  {'ETA':>10}")
    print('-' * 68)

    for iteration in range(start_iter, args.num_iter + 1):
        model.train()

        try:
            images, labels, _ = next(iter_data)
        except StopIteration:
            iter_data = iter(train_loader)
            images, labels, _ = next(iter_data)

        images = images.to(device)
        labels = labels.to(device)

        preds = model(images, labels[:, :-1], is_train=True)
        B, T, C = preds.shape
        loss = criterion(preds.reshape(B*T, C), labels[:, 1:].reshape(B*T))

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()

        if iteration % args.val_interval == 0 or iteration == args.num_iter:
            val_car, val_war = evaluate(model, val_loader, device,
                                         args.batch_max_length)
            elapsed    = time.time() - start_time
            iters_done = iteration - start_iter + 1
            eta_sec    = (elapsed / max(iters_done, 1)) * (args.num_iter - iteration)
            eta_str    = time.strftime('%H:%M:%S', time.gmtime(eta_sec))
            cur_lr     = optimizer.param_groups[0]['lr']

            print(f"{iteration:>8}  {loss.item():>10.4f}  "
                  f"{val_car:>8.4f}  {val_war:>8.4f}  "
                  f"{cur_lr:>10.6f}  {eta_str:>10}")

            with open(log_path, 'a') as f:
                f.write(f"{iteration},{loss.item():.4f},"
                        f"{val_car:.4f},{val_war:.4f},{cur_lr:.6f}\n")

            if val_car > best_car:
                best_car = val_car
                torch.save(model.state_dict(),
                            os.path.join(args.save_dir, 'best_accuracy.pth'))
                print(f"  💾 Best model saved  CAR={best_car:.4f}")

            if val_car > best_car_es + 0.001:
                best_car_es = val_car
                no_improve  = 0
            else:
                no_improve += 1
                if no_improve >= args.patience:
                    print(f"\n⏹️  Early stopping at iter {iteration}")
                    print(f"   Best CAR: {best_car:.4f} ({best_car*100:.2f}%)")
                    break

        if iteration % 10000 == 0:
            torch.save(model.state_dict(),
                        os.path.join(args.save_dir, f'iter_{iteration}.pth'))
            print(f"  📌 Checkpoint saved iter_{iteration}.pth")

    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"✅ Done in {time.strftime('%H:%M:%S', time.gmtime(total_time))}")
    print(f"🏆 Best CAR: {best_car:.4f} ({best_car*100:.2f}%)")
    print(f"📁 Saved: {args.save_dir}/best_accuracy.pth")


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir',         default='../../recognition/gnhk_lmdb')
    p.add_argument('--gnhk_train_dir',   default='',
                   help='Path to gnhk_dataset/train_data/train for extra real data')
    p.add_argument('--save_dir',         default='saved_models/hybrid_sota')
    p.add_argument('--num_iter',         type=int,   default=100000)
    p.add_argument('--val_interval',     type=int,   default=500)
    p.add_argument('--batch_size',       type=int,   default=16)
    p.add_argument('--batch_max_length', type=int,   default=25)
    p.add_argument('--imgH',             type=int,   default=32)
    p.add_argument('--imgW',             type=int,   default=100)
    p.add_argument('--hidden_size',      type=int,   default=256)
    p.add_argument('--num_fiducial',     type=int,   default=20)
    p.add_argument('--lr',               type=float, default=1.0)
    p.add_argument('--dropout',          type=float, default=0.15)
    p.add_argument('--workers',          type=int,   default=4)
    p.add_argument('--resume',           type=str,   default='')
    p.add_argument('--resume_iter',      type=int,   default=0)
    p.add_argument('--resume_car',       type=float, default=0.0)
    p.add_argument('--resume_lr',        type=float, default=0.0,
                   help='Exact LR to resume from (read from training_log.txt). '
                        'If 0, falls back to scheduler stepping (less accurate).')
    p.add_argument('--patience',         type=int,   default=25)
    return p.parse_args()


if __name__ == '__main__':
    train(get_args())
# import os
# import time
# import argparse
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR

# from dataset_sota import get_dataloaders, NUM_CLASSES, decode_prediction
# from model_sota import build_model


# def compute_car_war(preds, targets):
#     correct_words = 0
#     total_chars   = 0
#     correct_chars = 0
#     for pred, gt in zip(preds, targets):
#         # Case-insensitive comparison
#         pred_n = pred.lower()
#         gt_n   = gt.lower()
#         if pred_n == gt_n:
#             correct_words += 1
#         total_chars   += max(len(gt_n), len(pred_n))
#         correct_chars += sum(p == g for p, g in zip(pred_n, gt_n))
#     return correct_chars / max(total_chars, 1), correct_words / max(len(preds), 1)


# @torch.no_grad()
# def evaluate(model, val_loader, device, batch_max_length):
#     model.eval()
#     all_preds, all_gts = [], []
#     for images, labels, raw_texts in val_loader:
#         images = images.to(device)
#         labels = labels.to(device)
#         preds  = model(images, labels, is_train=False)
#         pred_ids = preds.argmax(dim=-1)
#         for i in range(pred_ids.size(0)):
#             all_preds.append(decode_prediction(pred_ids[i].tolist()))
#             all_gts.append(raw_texts[i])
#     model.train()
#     return compute_car_war(all_preds, all_gts)


# def train(args):
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     print(f"🚀 Training started on: {device}")
#     print(f"📋 Architecture: TPS → ResNet → GatedCNN → BiLSTM → Attention")
#     print(f"✨ Improvements: LabelSmoothing + LRWarmup + StrongAugment + CaseNorm + CombinedData")

#     os.makedirs(args.save_dir, exist_ok=True)

#     # ── Data ──────────────────────────────────────────────────────────────────
#     train_loader, val_loader = get_dataloaders(
#         root_dir       = args.data_dir,
#         batch_size     = args.batch_size,
#         imgH           = args.imgH,
#         imgW           = args.imgW,
#         max_label_len  = args.batch_max_length,
#         num_workers    = args.workers,
#         gnhk_train_dir = args.gnhk_train_dir,   # ✨ combine with real GNHK data
#     )

#     # ── Model ─────────────────────────────────────────────────────────────────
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
#     print(f"📐 Parameters: {total_params:,}")

#     # ── Loss with Label Smoothing ✨ ───────────────────────────────────────────
#     criterion = nn.CrossEntropyLoss(
#         ignore_index    = 2,         # ignore PAD
#         label_smoothing = 0.1,       # ✨ prevents overconfident predictions
#     ).to(device)

#     # ── Optimiser ─────────────────────────────────────────────────────────────
#     optimizer = optim.Adadelta(model.parameters(),
#                                 lr=args.lr, rho=0.95, eps=1e-8)

#     # ── LR Warmup + Cosine Annealing ✨ ───────────────────────────────────────
#     warmup_iters = 2000
#     warmup    = LinearLR(optimizer, start_factor=0.1, end_factor=1.0,
#                           total_iters=warmup_iters)
#     cosine    = CosineAnnealingLR(optimizer,
#                                    T_max   = args.num_iter - warmup_iters,
#                                    eta_min = 1e-6)
#     scheduler = SequentialLR(optimizer,
#                               schedulers = [warmup, cosine],
#                               milestones = [warmup_iters])

#     # ── Resume ────────────────────────────────────────────────────────────────
#     best_car   = 0.0
#     start_iter = 1
#     if args.resume and os.path.exists(args.resume):
#         model.load_state_dict(torch.load(args.resume, map_location=device))
#         best_car   = args.resume_car
#         start_iter = args.resume_iter + 1
#         print(f"▶️  Resumed from: {args.resume}  (iter {start_iter}, CAR {best_car:.4f})")
#         for _ in range(args.resume_iter):
#             scheduler.step()
#     else:
#         print("🆕 Starting fresh training")

#     # ── Early stopping ────────────────────────────────────────────────────────
#     no_improve   = 0
#     best_car_es  = best_car

#     # ── Loop ──────────────────────────────────────────────────────────────────
#     log_path   = os.path.join(args.save_dir, 'training_log.txt')
#     iter_data  = iter(train_loader)
#     start_time = time.time()

#     print(f"\n{'Iter':>8}  {'Loss':>10}  {'CAR':>8}  {'WAR':>8}  {'LR':>10}  {'ETA':>10}")
#     print('-' * 68)

#     for iteration in range(start_iter, args.num_iter + 1):
#         model.train()

#         try:
#             images, labels, _ = next(iter_data)
#         except StopIteration:
#             iter_data = iter(train_loader)
#             images, labels, _ = next(iter_data)

#         images = images.to(device)
#         labels = labels.to(device)

#         preds = model(images, labels[:, :-1], is_train=True)
#         B, T, C = preds.shape
#         loss = criterion(preds.reshape(B*T, C), labels[:, 1:].reshape(B*T))

#         optimizer.zero_grad()
#         loss.backward()
#         nn.utils.clip_grad_norm_(model.parameters(), 5.0)
#         optimizer.step()
#         scheduler.step()

#         if iteration % args.val_interval == 0 or iteration == args.num_iter:
#             val_car, val_war = evaluate(model, val_loader, device,
#                                          args.batch_max_length)
#             elapsed    = time.time() - start_time
#             iters_done = iteration - start_iter + 1
#             eta_sec    = (elapsed / max(iters_done, 1)) * (args.num_iter - iteration)
#             eta_str    = time.strftime('%H:%M:%S', time.gmtime(eta_sec))
#             cur_lr     = optimizer.param_groups[0]['lr']

#             print(f"{iteration:>8}  {loss.item():>10.4f}  "
#                   f"{val_car:>8.4f}  {val_war:>8.4f}  "
#                   f"{cur_lr:>10.6f}  {eta_str:>10}")

#             with open(log_path, 'a') as f:
#                 f.write(f"{iteration},{loss.item():.4f},"
#                         f"{val_car:.4f},{val_war:.4f},{cur_lr:.6f}\n")

#             if val_car > best_car:
#                 best_car = val_car
#                 torch.save(model.state_dict(),
#                             os.path.join(args.save_dir, 'best_accuracy.pth'))
#                 print(f"  💾 Best model saved  CAR={best_car:.4f}")

#             # Early stopping
#             if val_car > best_car_es + 0.001:
#                 best_car_es = val_car
#                 no_improve  = 0
#             else:
#                 no_improve += 1
#                 if no_improve >= args.patience:
#                     print(f"\n⏹️  Early stopping at iter {iteration}")
#                     break

#         if iteration % 10000 == 0:
#             torch.save(model.state_dict(),
#                         os.path.join(args.save_dir, f'iter_{iteration}.pth'))
#             print(f"  📌 Checkpoint saved iter_{iteration}.pth")

#     total_time = time.time() - start_time
#     print(f"\n{'='*60}")
#     print(f"✅ Done in {time.strftime('%H:%M:%S', time.gmtime(total_time))}")
#     print(f"🏆 Best CAR: {best_car:.4f} ({best_car*100:.2f}%)")
#     print(f"📁 Saved: {args.save_dir}/best_accuracy.pth")


# def get_args():
#     p = argparse.ArgumentParser()
#     p.add_argument('--data_dir',         default='../../recognition/gnhk_lmdb')
#     p.add_argument('--gnhk_train_dir',   default='',
#                    help='Path to gnhk_dataset/train_data/train for extra real data')
#     p.add_argument('--save_dir',         default='saved_models/hybrid_sota')
#     p.add_argument('--num_iter',         type=int,   default=100000)
#     p.add_argument('--val_interval',     type=int,   default=500)
#     p.add_argument('--batch_size',       type=int,   default=16)
#     p.add_argument('--batch_max_length', type=int,   default=25)
#     p.add_argument('--imgH',             type=int,   default=32)
#     p.add_argument('--imgW',             type=int,   default=100)
#     p.add_argument('--hidden_size',      type=int,   default=256)
#     p.add_argument('--num_fiducial',     type=int,   default=20)
#     p.add_argument('--lr',               type=float, default=1.0)
#     p.add_argument('--dropout',          type=float, default=0.15)
#     p.add_argument('--workers',          type=int,   default=4)
#     p.add_argument('--resume',           type=str,   default='')
#     p.add_argument('--resume_iter',      type=int,   default=0)
#     p.add_argument('--resume_car',       type=float, default=0.0)
#     p.add_argument('--patience',         type=int,   default=25)
#     return p.parse_args()


# if __name__ == '__main__':
#     train(get_args())
