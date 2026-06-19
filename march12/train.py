import os, math, argparse, warnings, csv
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

# Updated imports to match your dataset.py classes and variable names
from dataset import LmdbDataset as GNHKDataset, decode_prediction, PAD_IDX, EOS_IDX, GO_IDX
from model import HVLTModel 

# Alias GO_IDX to SOS_IDX for compatibility with the training loop
SOS_IDX = GO_IDX

def get_args():
    p = argparse.ArgumentParser(description='HVLT Training v2')
    # Pointing to the absolute path verified on your server
    p.add_argument('--lmdb_dir', default='/home/mca/anushri_research_paper/project/recognition/gnhk_lmdb')
    p.add_argument('--saved_dir', default='saved_models/hvlt_v2')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch_size', type=int, default=32) # Set to 32 for stability
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--grad_accum', type=int, default=2)
    p.add_argument('--early_stop', type=int, default=10)
    return p.parse_args()

class LabelSmoothCE(nn.Module):
    def __init__(self, num_classes, smoothing=0.15, ignore_index=2):
        super().__init__()
        self.smoothing = smoothing
        self.num_classes = num_classes
        self.ignore_index = ignore_index

    def forward(self, pred, target):
        # Flattened shapes: pred [N, C], target [N]
        # Safety check for index mismatch
        if pred.size(0) != target.size(0):
            target = target[:pred.size(0)]

        pred = pred.log_softmax(dim=-1)
        with torch.no_grad():
            smooth = torch.full_like(pred, self.smoothing / (self.num_classes - 1))
            # Fix for the "Expected index smaller than self" error
            smooth.scatter_(1, target.unsqueeze(1).clamp(min=0, max=self.num_classes-1), 1.0 - self.smoothing)
        
        mask = (target != self.ignore_index)
        return -(smooth * pred)[mask].sum() / mask.sum().clamp(min=1)

def train(opt):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(opt.saved_dir, exist_ok=True)
    print(f"Using device: {device}")

    # 1. Data Setup (Resolution 160x640)
    train_ds = GNHKDataset(os.path.join(opt.lmdb_dir, 'train'), augment=True, imgH=160, imgW=640)
    val_ds = GNHKDataset(os.path.join(opt.lmdb_dir, 'valid'), augment=False, imgH=160, imgW=640)
    
    def collate_fn(batch):
        imgs, labels, texts = zip(*batch)
        return torch.stack(imgs, 0), torch.stack(labels, 0)

    train_loader = DataLoader(train_ds, batch_size=opt.batch_size, shuffle=True, 
                              num_workers=4, collate_fn=collate_fn, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=opt.batch_size, shuffle=False, 
                            num_workers=4, collate_fn=collate_fn, pin_memory=True)

    # 2. Model Setup (Corrected vocab_size -> num_classes)
    model = HVLTModel(num_classes=98).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=opt.lr, weight_decay=1e-4)
    criterion = LabelSmoothCE(num_classes=98, ignore_index=PAD_IDX)
    scaler = GradScaler()
    
    print("Starting Training...")
    for epoch in range(opt.epochs):
        model.train()
        epoch_loss = 0
        optimizer.zero_grad()

        for i, (imgs, labels) in enumerate(train_loader):
            imgs = imgs.to(device)
            tgt = labels.to(device) 

            with autocast():
                # Transformer input: <GO> char1 char2... (Input length N-1)
                tgt_input = tgt[:, :-1]
                # Target: char1 char2 <EOS>... (Output length N-1)
                tgt_expected = tgt[:, 1:]

                output = model(imgs, tgt_input) 

                # Reshape for loss: [Batch * SeqLen, Classes] vs [Batch * SeqLen]
                loss = criterion(
                    output.contiguous().view(-1, 98), 
                    tgt_expected.contiguous().view(-1)
                )
                loss = loss / opt.grad_accum

            scaler.scale(loss).backward()

            if (i + 1) % opt.grad_accum == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            
            epoch_loss += loss.item() * opt.grad_accum

        # 3. Simple Epoch Logging
        avg_loss = epoch_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{opt.epochs}] | Loss: {avg_loss:.4f}")

        # Save Checkpoint
        if (epoch + 1) % 5 == 0:
            save_path = f"{opt.saved_dir}/hvlt_epoch_{epoch+1}.pth"
            torch.save(model.state_dict(), save_path)
            print(f"Checkpoint saved: {save_path}")

if __name__ == "__main__":
    train(get_args())
# # import os, math, argparse, warnings, csv
# # import torch
# # import torch.nn as nn
# # import torch.optim as optim
# # from torch.cuda.amp import GradScaler, autocast
# # from torch.utils.data import DataLoader

# # # These assume your existing files dataset.py and model.py are in the same folder
# # from dataset import GNHKDataset, decode_prediction, PAD_IDX, EOS_IDX, SOS_IDX
# # from model import HVLTModel 

# # def get_args():
# #     p = argparse.ArgumentParser(description='HVLT Training v2')
# #     p.add_argument('--lmdb_dir', default='/home/mca/anushri_research_paper/project/recognition/gnhk_lmdb')
# #     p.add_argument('--saved_dir', default='saved_models/hvlt_v2')
# #     p.add_argument('--epochs', type=int, default=100)
# #     p.add_argument('--batch_size', type=int, default=64)
# #     p.add_argument('--lr', type=float, default=1e-4)
# #     p.add_argument('--grad_accum', type=int, default=2)
# #     p.add_argument('--early_stop', type=int, default=10)
# #     return p.parse_args()

# # class LabelSmoothCE(nn.Module):
# #     def __init__(self, num_classes, smoothing=0.15, ignore_index=0):
# #         super().__init__()
# #         self.smoothing = smoothing
# #         self.num_classes = num_classes
# #         self.ignore_index = ignore_index

# #     def forward(self, pred, target):
# #         pred = pred.log_softmax(dim=-1)
# #         with torch.no_grad():
# #             smooth = torch.full_like(pred, self.smoothing / (self.num_classes - 1))
# #             smooth.scatter_(1, target.unsqueeze(1).clamp(min=0), 1.0 - self.smoothing)
# #         mask = (target != self.ignore_index)
# #         return -(smooth * pred)[mask].sum() / mask.sum().clamp(min=1)

# # def train(opt):
# #     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# #     os.makedirs(opt.saved_dir, exist_ok=True)

# #     # Data Setup
# #     train_loader = DataLoader(GNHKDataset(os.path.join(opt.lmdb_dir, 'train'), True), 
# #                               batch_size=opt.batch_size, shuffle=True, num_workers=4)
# #     val_loader = DataLoader(GNHKDataset(os.path.join(opt.lmdb_dir, 'valid'), False), 
# #                             batch_size=opt.batch_size, shuffle=False, num_workers=4)

# #     # Model Setup
# #     model = HVLTModel(vocab_size=98).to(device)
# #     optimizer = optim.AdamW(model.parameters(), lr=opt.lr, weight_decay=1e-4)
# #     criterion = LabelSmoothCE(num_classes=98, ignore_index=PAD_IDX)
# #     scaler = GradScaler()
    
# #     best_car = 0.0
# #     patience_counter = 0

# #     for epoch in range(opt.epochs):
# #         model.train()
# #         epoch_loss = 0
# #         optimizer.zero_grad()

# #         for i, (imgs, labels) in enumerate(train_loader):
# #             imgs = imgs.to(device)
# #             # You'll need to use your tokenizer.encode here or within the dataset
# #             # Assuming labels are already tensors from GNHKDataset
# #             tgt = labels.to(device) 

# #             with autocast():
# #                 output = model(imgs, tgt[:-1, :])
# #                 loss = criterion(output.view(-1, 98), tgt[1:, :].reshape(-1))
# #                 loss = loss / opt.grad_accum

# #             scaler.scale(loss).backward()

# #             if (i + 1) % opt.grad_accum == 0:
# #                 scaler.unscale_(optimizer)
# #                 nn.utils.clip_grad_norm_(model.parameters(), 1.0)
# #                 scaler.step(optimizer)
# #                 scaler.update()
# #                 optimizer.zero_grad()
            
# #             epoch_loss += loss.item()

# #         # Validation Logic
# #         model.eval()
# #         # (Insert your validation metrics calculation here)
        
# #         print(f"Epoch {epoch+1} | Loss: {epoch_loss/len(train_loader):.4f}")

# #         # Simple Save
# #         if (epoch + 1) % 5 == 0:
# #             torch.save(model.state_dict(), f"{opt.saved_dir}/hvlt_epoch_{epoch+1}.pth")

# # if __name__ == "__main__":
# #     train(get_args())
# import os, math, argparse, warnings, csv
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.cuda.amp import GradScaler, autocast
# from torch.utils.data import DataLoader

# # Updated imports to match your dataset.py classes and variable names
# from dataset import LmdbDataset as GNHKDataset, decode_prediction, PAD_IDX, EOS_IDX, GO_IDX
# from model import HVLTModel 

# # Alias GO_IDX to SOS_IDX for compatibility with the training loop
# SOS_IDX = GO_IDX

# def get_args():
#     p = argparse.ArgumentParser(description='HVLT Training v2')
#     # Default path updated based on your project structure
#     p.add_argument('--lmdb_dir', default='/home/mca/anushri_research_paper/project/recognition/gnhk_lmdb')
#     p.add_argument('--saved_dir', default='saved_models/hvlt_v2')
#     p.add_argument('--epochs', type=int, default=100)
#     p.add_argument('--batch_size', type=int, default=64)
#     p.add_argument('--lr', type=float, default=1e-4)
#     p.add_argument('--grad_accum', type=int, default=2)
#     p.add_argument('--early_stop', type=int, default=10)
#     return p.parse_args()

# class LabelSmoothCE(nn.Module):
#     def __init__(self, num_classes, smoothing=0.15, ignore_index=2):
#         super().__init__()
#         self.smoothing = smoothing
#         self.num_classes = num_classes
#         self.ignore_index = ignore_index

#     def forward(self, pred, target):
#         pred = pred.log_softmax(dim=-1)
#         with torch.no_grad():
#             smooth = torch.full_like(pred, self.smoothing / (self.num_classes - 1))
#             # Clamp target to ensure indices don't go out of bounds during smoothing
#             smooth.scatter_(1, target.unsqueeze(1).clamp(min=0, max=self.num_classes-1), 1.0 - self.smoothing)
#         mask = (target != self.ignore_index)
#         return -(smooth * pred)[mask].sum() / mask.sum().clamp(min=1)

# def train(opt):
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     os.makedirs(opt.saved_dir, exist_ok=True)
#     print(f"Using device: {device}")

#     # 1. Data Setup (Updated resolution to match dataset.py default 160x640)
#     train_ds = GNHKDataset(os.path.join(opt.lmdb_dir, 'train'), augment=True, imgH=160, imgW=640)
#     val_ds = GNHKDataset(os.path.join(opt.lmdb_dir, 'valid'), augment=False, imgH=160, imgW=640)
    
#     # We use a custom collate_fn if your dataset returns (image, label, text)
#     def collate_fn(batch):
#         imgs, labels, texts = zip(*batch)
#         return torch.stack(imgs, 0), torch.stack(labels, 0)

#     train_loader = DataLoader(train_ds, batch_size=opt.batch_size, shuffle=True, 
#                               num_workers=4, collate_fn=collate_fn, pin_memory=True)
#     val_loader = DataLoader(val_ds, batch_size=opt.batch_size, shuffle=False, 
#                             num_workers=4, collate_fn=collate_fn, pin_memory=True)

#     # 2. Model Setup (Vocab size 98 as per your dataset definition)
#     model = HVLTModel(num_classes=98).to(device)
#     optimizer = optim.AdamW(model.parameters(), lr=opt.lr, weight_decay=1e-4)
#     criterion = LabelSmoothCE(num_classes=98, ignore_index=PAD_IDX)
#     scaler = GradScaler()
    
#     print("Starting Training...")
#     for epoch in range(opt.epochs):
#         model.train()
#         epoch_loss = 0
#         optimizer.zero_grad()

#         for i, (imgs, labels) in enumerate(train_loader):
#             imgs = imgs.to(device)
#             tgt = labels.to(device) 

#             with autocast():
#                 # Transformer input: shift targets for teacher forcing
#                 # Input: <GO> char1 char2... -> Target: char1 char2 <EOS>...
#                 output = model(imgs, tgt[:, :-1]) 
#                 loss = criterion(output.contiguous().view(-1, 98), tgt[:, 1:].contiguous().view(-1))
#                 loss = loss / opt.grad_accum

#             scaler.scale(loss).backward()

#             if (i + 1) % opt.grad_accum == 0:
#                 scaler.unscale_(optimizer)
#                 nn.utils.clip_grad_norm_(model.parameters(), 1.0)
#                 scaler.step(optimizer)
#                 scaler.update()
#                 optimizer.zero_grad()
            
#             epoch_loss += loss.item() * opt.grad_accum

#         # 3. Simple Epoch Logging
#         avg_loss = epoch_loss / len(train_loader)
#         print(f"Epoch [{epoch+1}/{opt.epochs}] | Loss: {avg_loss:.4f}")

#         # Save Checkpoint
#         if (epoch + 1) % 5 == 0:
#             save_path = f"{opt.saved_dir}/hvlt_epoch_{epoch+1}.pth"
#             torch.save(model.state_dict(), save_path)
#             print(f"Checkpoint saved: {save_path}")

# if __name__ == "__main__":
#     train(get_args())