# import os
# import time
# import argparse

# import torch
# import torch.nn as nn
# import torch.optim as optim

# from datasetcombined import get_dataloaders, NUM_CLASSES, EOS_IDX
# from model import build_model


# def parse_args():
#     parser = argparse.ArgumentParser()

#     parser.add_argument('--data_dir', type=str, required=True)
#     parser.add_argument('--gnhk_train_dir', type=str, required=True)
#     parser.add_argument('--save_dir', type=str, required=True)

#     parser.add_argument('--batch_size', type=int, default=16)
#     parser.add_argument('--hidden_size', type=int, default=256)
#     parser.add_argument('--num_iter', type=int, default=10000)
#     parser.add_argument('--lr', type=float, default=1e-4)

#     parser.add_argument('--resume', type=str, required=True)
#     parser.add_argument('--device', type=str, default='cuda')

#     parser.add_argument('--patience', type=int, default=20)

#     return parser.parse_args()


# def freeze_backbone(model):
#     for name, param in model.named_parameters():
#         # Only train sequence model (BiLSTM) and prediction (Attention) layers.
#         if ('SequenceModeling' in name) or ('Prediction' in name):
#             param.requires_grad = True
#         else:
#             param.requires_grad = False


# def train():
#     opt = parse_args()
#     os.makedirs(opt.save_dir, exist_ok=True)

#     device = torch.device(opt.device if torch.cuda.is_available() else 'cpu')

#     # Data loaders (same combined loader as traincombined.py)
#     train_loader, val_loader = get_dataloaders(
#         data_dir=opt.data_dir,
#         gnhk_train_dir=opt.gnhk_train_dir,
#         batch_size=opt.batch_size,
#         num_workers=4,
#         is_finetune=True   # if your get_dataloaders ignores this, it’s fine
#     )

#     # Model
#     model = build_model(num_classes=NUM_CLASSES, hidden_size=opt.hidden_size)
#     model.to(device)

#     # Load base checkpoint
#     ckpt = torch.load(opt.resume, map_location=device)
#     model.load_state_dict(ckpt if isinstance(ckpt, dict) and 'state_dict' not in ckpt else ckpt['state_dict'], strict=False)

#     # Freeze backbone
#     freeze_backbone(model)

#     # Optimizer on trainable params only
#     optimizer = optim.Adam(
#         filter(lambda p: p.requires_grad, model.parameters()),
#         lr=opt.lr
#     )
#     criterion = nn.CrossEntropyLoss(ignore_index=EOS_IDX)

#     best_car = 0.0
#     best_path = os.path.join(opt.save_dir, 'best_accuracy.pth')
#     no_improve = 0

#     model.train()
#     start_time = time.time()
#     global_step = 0

#     while global_step < opt.num_iter:
#         for images, labels, label_lengths in train_loader:
#             global_step += 1
#             images = images.to(device)
#             labels = labels.to(device)

#             preds = model(images, labels, is_train=True)
#             # preds: [T, B, C], labels: [B, T]
#             preds = preds.permute(1, 0, 2)  # [B, T, C]
#             preds = preds.reshape(-1, preds.size(-1))
#             labels = labels.reshape(-1)

#             loss = criterion(preds, labels)

#             optimizer.zero_grad()
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
#             optimizer.step()

#             if global_step % 500 == 0:
#                 car = evaluate(model, val_loader, device)
#                 elapsed = time.time() - start_time
#                 print(f'{global_step:7d}  Loss {loss.item():.4f}  CAR {car:.4f}  time {elapsed/60:.1f}m')

#                 if car > best_car:
#                     best_car = car
#                     no_improve = 0
#                     torch.save(model.state_dict(), best_path)
#                     print(f'  💾 New best CAR {best_car:.4f}, saved to {best_path}')
#                 else:
#                     no_improve += 1
#                     if no_improve >= opt.patience:
#                         print(f'⏹️  Early stopping at iter {global_step}, best CAR {best_car:.4f}')
#                         print('Training finished.')
#                         return

#             if global_step >= opt.num_iter:
#                 break

#     print(f'Training finished. Best CAR {best_car:.4f}')


# @torch.no_grad()
# def evaluate(model, val_loader, device):
#     model.eval()
#     total_chars = 0
#     correct_chars = 0

#     for images, labels, label_lengths in val_loader:
#         images = images.to(device)
#         labels = labels.to(device)

#         preds = model(images, labels=None, is_train=False)  # teacher forcing off
#         # preds: [T, B, C]
#         pred_ids = preds.argmax(dim=-1)  # [T, B]
#         pred_ids = pred_ids.permute(1, 0)  # [B, T]

#         # Compare per-character up to EOS_IDX
#         for pi, li in zip(pred_ids, labels):
#             for p, t in zip(pi.tolist(), li.tolist()):
#                 if t == EOS_IDX:
#                     break
#                 total_chars += 1
#                 if p == t:
#                     correct_chars += 1

#     model.train()
#     if total_chars == 0:
#         return 0.0
#     return correct_chars / total_chars


# if __name__ == '__main__':
#     train()
import os
import time
import argparse

import torch
import torch.nn as nn
import torch.optim as optim

from dataset_combined import get_dataloaders, NUM_CLASSES, EOS_IDX
from model import build_model


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--gnhk_train_dir', type=str, required=True)
    parser.add_argument('--save_dir', type=str, required=True)

    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--hidden_size', type=int, default=256)
    parser.add_argument('--num_iter', type=int, default=10000)
    parser.add_argument('--lr', type=float, default=1e-4)

    parser.add_argument('--resume', type=str, required=True)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--patience', type=int, default=20)

    return parser.parse_args()


def freeze_backbone(model):
    for name, param in model.named_parameters():
        # Only fine-tune sequence model + prediction layers
        if ('SequenceModeling' in name) or ('Prediction' in name):
            param.requires_grad = True
        else:
            param.requires_grad = False


def train():
    opt = parse_args()
    os.makedirs(opt.save_dir, exist_ok=True)

    device = torch.device(opt.device if torch.cuda.is_available() else 'cpu')

    # Data loaders (same combined data as traincombined.py)
        # Data loaders (same combined data as dataset_combined.py)
    train_loader, val_loader = get_dataloaders(
        root_dir=opt.data_dir,
        batch_size=opt.batch_size,
        gnhk_train_dir=opt.gnhk_train_dir,
        num_workers=4
    )

    # Model
    # model = build_model(num_classes=NUM_CLASSES, hidden_size=opt.hidden_size)
    model = build_model(NUM_CLASSES)
    model.to(device)

    # Load base checkpoint
    ckpt = torch.load(opt.resume, map_location=device)
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        model.load_state_dict(ckpt['state_dict'], strict=False)
    else:
        model.load_state_dict(ckpt, strict=False)

    # Freeze backbone
    freeze_backbone(model)

    # Optimizer on trainable params only
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=opt.lr
    )
    criterion = nn.CrossEntropyLoss(ignore_index=EOS_IDX)

    best_car = 0.0
    best_path = os.path.join(opt.save_dir, 'best_accuracy.pth')
    no_improve = 0

    model.train()
    start_time = time.time()
    global_step = 0

    while global_step < opt.num_iter:
        for images, labels, label_lengths in train_loader:
            global_step += 1
            images = images.to(device)
            labels = labels.to(device)

            # forward with teacher forcing
            preds = model(images, labels, is_train=True)  # [T_pred, B, C]
            preds = preds.permute(1, 0, 2)  # [B, T_pred, C]

            B, T_pred, C = preds.size()
            _, T_lab = labels.size()

            T = min(T_pred, T_lab)
            preds = preds[:, :T, :]          # [B, T, C]
            labels_trim = labels[:, :T]      # [B, T]

            preds = preds.reshape(-1, C)     # [B*T, C]
            labels_flat = labels_trim.reshape(-1)  # [B*T]

            loss = criterion(preds, labels_flat)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            if global_step % 500 == 0:
                car = evaluate(model, val_loader, device)
                elapsed = (time.time() - start_time) / 60.0
                print(f'{global_step:7d}  Loss {loss.item():.4f}  CAR {car:.4f}  time {elapsed:.1f}m')

                if car > best_car:
                    best_car = car
                    no_improve = 0
                    torch.save(model.state_dict(), best_path)
                    print(f'  💾 New best CAR {best_car:.4f}, saved to {best_path}')
                else:
                    no_improve += 1
                    if no_improve >= opt.patience:
                        print(f'⏹️  Early stopping at iter {global_step}, best CAR {best_car:.4f}')
                        print('Training finished.')
                        return

            if global_step >= opt.num_iter:
                break

    print(f'Training finished. Best CAR {best_car:.4f}')


@torch.no_grad()
def evaluate(model, val_loader, device):
    model.eval()
    total_chars = 0
    correct_chars = 0

    for images, labels, label_lengths in val_loader:
        images = images.to(device)
        labels = labels.to(device)

        preds = model(images, labels=None, is_train=False)  # [T, B, C]
        pred_ids = preds.argmax(dim=-1)  # [T, B]
        pred_ids = pred_ids.permute(1, 0)  # [B, T]

        for pi, li in zip(pred_ids, labels):
            for p, t in zip(pi.tolist(), li.tolist()):
                if t == EOS_IDX:
                    break
                total_chars += 1
                if p == t:
                    correct_chars += 1

    model.train()
    if total_chars == 0:
        return 0.0
    return correct_chars / total_chars


if __name__ == '__main__':
    train()