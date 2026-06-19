# import os
# import re
# import six
# import lmdb
# import torch
# import numpy as np
# from PIL import Image
# from torch.utils.data import Dataset, DataLoader
# import torchvision.transforms as transforms

# # ── Special tokens to exclude from GNHK ──────────────────────────────────────
# EXCLUDE_TOKENS = {'%math%', '%SC%', '%NA%', '%sp%', '%ignore%'}

# # ── Character vocabulary ──────────────────────────────────────────────────────
# CHARS = ' !"#$%&\'()*+,-./0123456789:;<=>?@' \
#         'ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`' \
#         'abcdefghijklmnopqrstuvwxyz{|}~'

# GO_IDX  = 0
# EOS_IDX = 1
# PAD_IDX = 2
# UNK_IDX = 3

# CHAR_TO_IDX = {c: i + 4 for i, c in enumerate(CHARS)}
# IDX_TO_CHAR = {v: k for k, v in CHAR_TO_IDX.items()}
# IDX_TO_CHAR.update({GO_IDX: '<GO>', EOS_IDX: '<EOS>',
#                     PAD_IDX: '<PAD>', UNK_IDX: '<UNK>'})

# NUM_CLASSES = len(CHARS) + 4


# def encode_label(text, max_len):
#     tokens = [GO_IDX]
#     for c in text[:max_len]:
#         tokens.append(CHAR_TO_IDX.get(c, UNK_IDX))
#     tokens.append(EOS_IDX)
#     while len(tokens) < max_len + 2:
#         tokens.append(PAD_IDX)
#     return torch.tensor(tokens[:max_len + 2], dtype=torch.long)


# def decode_prediction(indices):
#     chars = []
#     for idx in indices:
#         if idx == EOS_IDX:
#             break
#         if idx in IDX_TO_CHAR and idx not in (GO_IDX, PAD_IDX):
#             chars.append(IDX_TO_CHAR[idx])
#     return ''.join(chars)


# # ─────────────────────────────────────────────────────────────────────────────
# class LmdbDataset(Dataset):
#     """
#     Reads word-crop images and labels from an LMDB database.
#     Compatible with the Clova AI deep-text-recognition-benchmark LMDB format.
#     """

#     def __init__(self, root, max_label_len=25, imgH=32, imgW=100, augment=False):
#         self.root          = root
#         self.max_label_len = max_label_len
#         self.imgH          = imgH
#         self.imgW          = imgW

#         # Open LMDB
#         self.env = lmdb.open(root, max_readers=32, readonly=True,
#                               lock=False, readahead=False, meminit=False)
#         if not self.env:
#             raise RuntimeError(f'Cannot open LMDB at {root}')

#         with self.env.begin(write=False) as txn:
#             self.num_samples = int(txn.get(b'num-samples').decode())

#         # Filter valid indices
#         self.filtered_index_list = []
#         with self.env.begin(write=False) as txn:
#             for idx in range(1, self.num_samples + 1):
#                 label_key = f'label-{idx:09d}'.encode()
#                 label = txn.get(label_key)
#                 if label is None:
#                     continue
#                 label = label.decode('utf-8')

#                 # Skip excluded tokens
#                 if label.strip() in EXCLUDE_TOKENS:
#                     continue
#                 if not label.strip():
#                     continue
#                 if len(label) > max_label_len:
#                     continue

#                 self.filtered_index_list.append(idx)

#         print(f'[LmdbDataset] {root}: {len(self.filtered_index_list)} '
#               f'valid samples (of {self.num_samples} total)')

#         # Transforms
#         ops = []
#         if augment:
#             ops += [
#                 transforms.RandomAffine(degrees=3, translate=(0.02, 0.02),
#                                          scale=(0.95, 1.05)),
#                 transforms.ColorJitter(brightness=0.3, contrast=0.3),
#             ]
#         ops += [
#             transforms.Grayscale(num_output_channels=1),
#             transforms.Resize((imgH, imgW)),
#             transforms.ToTensor(),
#             transforms.Normalize(mean=[0.5], std=[0.5]),
#         ]
#         self.transform = transforms.Compose(ops)

#     def __len__(self):
#         return len(self.filtered_index_list)

#     def __getitem__(self, idx):
#         real_idx = self.filtered_index_list[idx]

#         with self.env.begin(write=False) as txn:
#             label_key = f'label-{real_idx:09d}'.encode()
#             label = txn.get(label_key).decode('utf-8')

#             img_key = f'image-{real_idx:09d}'.encode()
#             imgbuf  = txn.get(img_key)

#         # Decode image
#         buf   = six.BytesIO()
#         buf.write(imgbuf)
#         buf.seek(0)
#         image = Image.open(buf).convert('RGB')
#         image = self.transform(image)

#         encoded = encode_label(label, self.max_label_len)
#         return image, encoded, label


# # ─────────────────────────────────────────────────────────────────────────────
# def collate_fn(batch):
#     images, labels, raw_texts = zip(*batch)
#     images = torch.stack(images, 0)
#     labels = torch.stack(labels, 0)
#     return images, labels, list(raw_texts)


# def get_dataloaders(root_dir, batch_size=32, imgH=32, imgW=100,
#                     max_label_len=25, num_workers=4):
#     """
#     root_dir should contain train/ and valid/ LMDB folders.
#     e.g.  ../../recognition/gnhk_lmdb
#     """
#     train_path = os.path.join(root_dir, 'train')
#     valid_path = os.path.join(root_dir, 'valid')

#     train_ds = LmdbDataset(train_path, max_label_len=max_label_len,
#                             imgH=imgH, imgW=imgW, augment=True)
#     val_ds   = LmdbDataset(valid_path, max_label_len=max_label_len,
#                             imgH=imgH, imgW=imgW, augment=False)

#     train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
#                                num_workers=num_workers, collate_fn=collate_fn,
#                                pin_memory=True, drop_last=True)
#     val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
#                                num_workers=num_workers, collate_fn=collate_fn,
#                                pin_memory=True)
#     return train_loader, val_loader

import os
import sys
import time
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from dataset import get_dataloaders, NUM_CLASSES, decode_prediction, EOS_IDX
from model import build_model


# ─────────────────────────────────────────────
def compute_car_war(preds, targets):
    """
    Character Accuracy Rate (CAR) and Word Accuracy Rate (WAR).
    preds:   list of predicted strings
    targets: list of ground-truth strings
    """
    correct_words = 0
    total_chars   = 0
    correct_chars = 0

    for pred, gt in zip(preds, targets):
        if pred == gt:
            correct_words += 1
        # character-level edit distance (simple per-position match)
        total_chars   += max(len(gt), len(pred))
        matches = sum(p == g for p, g in zip(pred, gt))
        correct_chars += matches

    n = len(preds)
    car = correct_chars / max(total_chars, 1)
    war = correct_words / max(n, 1)
    return car, war


# ─────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, val_loader, device, batch_max_length):
    model.eval()
    all_preds, all_gts = [], []

    for images, labels, raw_texts in val_loader:
        images = images.to(device)
        labels = labels.to(device)

        # During inference pass dummy text (model uses greedy decode)
        preds = model(images, labels, is_train=False)  # [B, T, C]
        pred_ids = preds.argmax(dim=-1)                 # [B, T]

        for i in range(pred_ids.size(0)):
            ids   = pred_ids[i].tolist()
            pred_str = decode_prediction(ids)
            all_preds.append(pred_str)
            all_gts.append(raw_texts[i])

    car, war = compute_car_war(all_preds, all_gts)
    model.train()
    return car, war


# ─────────────────────────────────────────────
def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 Training started on: {device}")

    os.makedirs(args.save_dir, exist_ok=True)

    # ── Data ──────────────────────────────────
    train_loader, val_loader = get_dataloaders(
        root_dir        = args.data_dir,
        batch_size      = args.batch_size,
        imgH            = args.imgH,
        imgW            = args.imgW,
        max_label_len   = args.batch_max_length,
        num_workers     = args.workers,
    )

    # ── Model ─────────────────────────────────
    model = build_model(NUM_CLASSES, config={
        'input_channel'  : 1,
        'imgH'           : args.imgH,
        'imgW'           : args.imgW,
        'hidden_size'    : args.hidden_size,
        'batch_max_length': args.batch_max_length,
        'num_fiducial'   : args.num_fiducial,
    }).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"📐 Model parameters: {total_params:,}")
    print(f"📋 Architecture: TPS → ResNet → GatedCNN → BiLSTM → Attention")

    # ── Loss & Optimiser ──────────────────────
    criterion = nn.CrossEntropyLoss(ignore_index=2).to(device)  # ignore PAD=2
    optimizer = optim.Adadelta(model.parameters(),
                                lr=args.lr, rho=0.95, eps=1e-8)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.num_iter, eta_min=1e-6)

    # ── Resume from checkpoint ─────────────────
    best_car    = 0.0
    start_iter  = 1
    if args.resume:
        if os.path.exists(args.resume):
            model.load_state_dict(torch.load(args.resume, map_location=device))
            best_car   = args.resume_car
            start_iter = args.resume_iter + 1
            print(f"▶️  Resumed from {args.resume}")
            print(f"   Starting at iteration {start_iter}, best CAR so far: {best_car:.4f}")
        else:
            print(f"⚠️  Checkpoint not found at {args.resume}, starting fresh.")

    # ── Training loop ─────────────────────────
    log_path  = os.path.join(args.save_dir, 'training_log.txt')
    iter_data = iter(train_loader)
    start_time = time.time()

    print(f"\n{'Iter':>8}  {'Train Loss':>12}  {'Val CAR':>9}  {'Val WAR':>9}  {'ETA':>10}")
    print('-' * 60)

    for iteration in range(start_iter, args.num_iter + 1):
        model.train()

        try:
            images, labels, _ = next(iter_data)
        except StopIteration:
            iter_data = iter(train_loader)
            images, labels, _ = next(iter_data)

        images = images.to(device)
        labels = labels.to(device)

        # Teacher-forcing: input is [GO + text], target is [text + EOS]
        text_input  = labels[:, :-1]   # [B, T]   drop last
        text_target = labels[:, 1:]    # [B, T]   drop [GO]

        preds = model(images, text_input, is_train=True)  # [B, T, C]

        # Flatten for CrossEntropy
        B, T, C = preds.shape
        loss = criterion(preds.reshape(B * T, C),
                          text_target.reshape(B * T))

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()

        # ── Validation & logging ───────────────
        if iteration % args.val_interval == 0 or iteration == args.num_iter:
            val_car, val_war = evaluate(model, val_loader, device,
                                         args.batch_max_length)

            elapsed  = time.time() - start_time
            iters_left = args.num_iter - iteration
            eta_sec  = (elapsed / iteration) * iters_left
            eta_str  = time.strftime('%H:%M:%S', time.gmtime(eta_sec))

            print(f"{iteration:>8}  {loss.item():>12.4f}  "
                  f"{val_car:>9.4f}  {val_war:>9.4f}  {eta_str:>10}")

            with open(log_path, 'a') as f:
                f.write(f"{iteration},{loss.item():.4f},"
                        f"{val_car:.4f},{val_war:.4f}\n")

            # Save best model
            if val_car > best_car:
                best_car = val_car
                ckpt = os.path.join(args.save_dir, 'best_accuracy.pth')
                torch.save(model.state_dict(), ckpt)
                print(f"  💾 Saved best model  CAR={best_car:.4f}  → {ckpt}")

        # Periodic checkpoint
        if iteration % (args.val_interval * 10) == 0:
            ckpt = os.path.join(args.save_dir, f'iter_{iteration}.pth')
            torch.save(model.state_dict(), ckpt)

    # ── Final summary ─────────────────────────
    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"✅ Training complete in {time.strftime('%H:%M:%S', time.gmtime(total_time))}")
    print(f"🏆 Best CAR: {best_car:.4f} ({best_car*100:.2f}%)")
    print(f"📁 Model saved to: {args.save_dir}/best_accuracy.pth")


# ─────────────────────────────────────────────
def get_args():
    p = argparse.ArgumentParser(
        description='Train Hybrid TPS+ResNet+GatedCNN+BiLSTM+Attn on GNHK')
    p.add_argument('--data_dir',        default='data',   help='Root data directory')
    p.add_argument('--save_dir',        default='saved_models/hybrid_gnhk')
    p.add_argument('--num_iter',        type=int,   default=25000)
    p.add_argument('--val_interval',    type=int,   default=500)
    p.add_argument('--batch_size',      type=int,   default=32)
    p.add_argument('--batch_max_length',type=int,   default=25)
    p.add_argument('--imgH',            type=int,   default=32)
    p.add_argument('--imgW',            type=int,   default=100)
    p.add_argument('--hidden_size',     type=int,   default=256)
    p.add_argument('--num_fiducial',    type=int,   default=20)
    p.add_argument('--lr',              type=float, default=1.0)
    p.add_argument('--workers',         type=int,   default=4)
    p.add_argument('--resume',          type=str,   default='',    help='Path to checkpoint to resume from')
    p.add_argument('--resume_iter',     type=int,   default=25000, help='Iteration the checkpoint was saved at')
    p.add_argument('--resume_car',      type=float, default=0.6694,help='Best CAR at the checkpoint')
    return p.parse_args()


if __name__ == '__main__':
    train(get_args())


