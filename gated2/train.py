import os
import time
import json
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from dataset import GNHKDataset, build_char_vocab
from model import GatedCNNTextRecognizer


# ─────────────────────────────────────────────
# Argument Parser
# ─────────────────────────────────────────────
def get_args():
    parser = argparse.ArgumentParser(description="Gated CNN Text Recognition - GNHK")

    # Data
    parser.add_argument("--data_dir",     default="data/crops",      help="Folder of cropped word images")
    parser.add_argument("--labels_file",  default="data/labels.json", help="JSON file with image->label mapping")
    parser.add_argument("--saved_dir",    default="saved_models",     help="Where to save checkpoints")

    # Model
    parser.add_argument("--img_h",        type=int, default=32)
    parser.add_argument("--img_w",        type=int, default=128)
    parser.add_argument("--cnn_out",      type=int, default=512,  help="CNN feature channels")
    parser.add_argument("--hidden_size",  type=int, default=512,  help="Gated CNN hidden size")
    parser.add_argument("--num_layers",   type=int, default=6,    help="Number of Gated Conv layers")
    parser.add_argument("--max_label_len",type=int, default=32,   help="Max label length")

    # Training
    parser.add_argument("--num_iter",     type=int,   default=25000)
    parser.add_argument("--batch_size",   type=int,   default=64)
    parser.add_argument("--lr",           type=float, default=1e-3)
    parser.add_argument("--val_interval", type=int,   default=500)
    parser.add_argument("--workers",      type=int,   default=4)
    parser.add_argument("--val_split",    type=float, default=0.2,  help="Fraction for validation")

    return parser.parse_args()


# ─────────────────────────────────────────────
# Accuracy Computation
# ─────────────────────────────────────────────
def compute_accuracy(logits, targets, lengths, id_to_char, pad_id):
    """
    Compute Character Accuracy Rate (CAR) and Word Accuracy Rate (WAR).
    """
    preds = logits.argmax(dim=-1)  # [B, max_len]
    B = preds.size(0)

    char_correct = 0
    char_total = 0
    word_correct = 0

    for i in range(B):
        length = lengths[i].item()
        pred_seq = preds[i, :length].tolist()
        true_seq = targets[i, :length].tolist()

        # Word accuracy: entire sequence must match
        if pred_seq == true_seq:
            word_correct += 1

        # Character accuracy: per-character match
        for p, t in zip(pred_seq, true_seq):
            if t != pad_id:
                char_total += 1
                if p == t:
                    char_correct += 1

    car = char_correct / char_total if char_total > 0 else 0.0
    war = word_correct / B if B > 0 else 0.0
    return car, war


# ─────────────────────────────────────────────
# Validation
# ─────────────────────────────────────────────
def validate(model, val_loader, criterion, device, id_to_char, pad_id, max_label_len):
    model.eval()
    total_loss = 0.0
    total_car = 0.0
    total_war = 0.0
    num_batches = 0

    with torch.no_grad():
        for images, tokens, lengths in val_loader:
            images  = images.to(device)
            tokens  = tokens.to(device)
            lengths = lengths.to(device)

            # No teacher forcing during validation
            logits = model(images, targets=None,
                           max_len=max_label_len, teacher_forcing=False)

            # Loss: flatten for cross entropy
            B, T, C = logits.shape
            loss = criterion(logits.view(B * T, C), tokens.view(B * T))
            total_loss += loss.item()

            car, war = compute_accuracy(logits, tokens, lengths, id_to_char, pad_id)
            total_car += car
            total_war += war
            num_batches += 1

    avg_loss = total_loss / max(num_batches, 1)
    avg_car  = total_car  / max(num_batches, 1)
    avg_war  = total_war  / max(num_batches, 1)

    model.train()
    return avg_loss, avg_car, avg_war


# ─────────────────────────────────────────────
# Main Training Loop
# ─────────────────────────────────────────────
def train(opt):
    os.makedirs(opt.saved_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n🚀 Training started on: {device}")
    if device.type == "cuda":
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB\n")

    # ── Build vocabulary ──────────────────────────────────────
    print("Building character vocabulary...")
    char_to_id, id_to_char = build_char_vocab(opt.labels_file)
    num_classes = len(char_to_id)
    pad_id = char_to_id["<PAD>"]
    print(f"Vocabulary size: {num_classes} characters")

    # Save vocab for inference
    vocab_path = os.path.join(opt.saved_dir, "vocab.json")
    with open(vocab_path, "w") as f:
        json.dump({"char_to_id": char_to_id, "id_to_char": id_to_char}, f, indent=2)
    print(f"Vocabulary saved to {vocab_path}")

    # ── Dataset & DataLoaders ─────────────────────────────────
    print("\nLoading dataset...")
    full_dataset = GNHKDataset(
        root_dir=opt.data_dir,
        labels_file=opt.labels_file,
        char_to_id=char_to_id,
        max_label_len=opt.max_label_len,
        img_h=opt.img_h,
        img_w=opt.img_w
    )

    val_size   = int(len(full_dataset) * opt.val_split)
    train_size = len(full_dataset) - val_size
    train_set, val_set = random_split(full_dataset, [train_size, val_size])
    print(f"Train samples: {train_size} | Val samples: {val_size}")

    train_loader = DataLoader(train_set, batch_size=opt.batch_size,
                               shuffle=True,  num_workers=opt.workers,
                               pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_set,   batch_size=opt.batch_size,
                               shuffle=False, num_workers=opt.workers,
                               pin_memory=True)

    # ── Model ─────────────────────────────────────────────────
    print("\nBuilding Gated CNN model...")
    model = GatedCNNTextRecognizer(
        num_classes=num_classes,
        img_h=opt.img_h,
        img_w=opt.img_w,
        cnn_out=opt.cnn_out,
        hidden_size=opt.hidden_size,
        num_gated_layers=opt.num_layers
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {total_params:,}")

    # ── Loss, Optimizer, Scheduler ────────────────────────────
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)
    optimizer = optim.Adam(model.parameters(), lr=opt.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=opt.num_iter)

    # ── Training Loop ─────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f" Starting training for {opt.num_iter} iterations")
    print(f"{'='*60}\n")

    best_car  = 0.0
    best_iter = 0
    log_file  = open(os.path.join(opt.saved_dir, "log_train.txt"), "w")
    log_file.write("iter,train_loss,val_loss,CAR,WAR,elapsed_sec\n")

    train_iter = iter(train_loader)
    start_time = time.time()

    model.train()
    for iteration in range(1, opt.num_iter + 1):

        # ── Get batch ──────────────────────────────────────────
        try:
            images, tokens, lengths = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            images, tokens, lengths = next(train_iter)

        images  = images.to(device)
        tokens  = tokens.to(device)
        lengths = lengths.to(device)

        # ── Forward pass ───────────────────────────────────────
        optimizer.zero_grad()
        logits = model(images, targets=tokens,
                        max_len=opt.max_label_len, teacher_forcing=True)

        B, T, C = logits.shape
        loss = criterion(logits.view(B * T, C), tokens.view(B * T))

        # ── Backward pass ──────────────────────────────────────
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        scheduler.step()

        # ── Validation & Logging ───────────────────────────────
        if iteration % opt.val_interval == 0 or iteration == 1:
            elapsed = time.time() - start_time
            val_loss, car, war = validate(
                model, val_loader, criterion, device,
                id_to_char, pad_id, opt.max_label_len
            )

            # Print to console
            eta_sec = (opt.num_iter - iteration) * (elapsed / iteration)
            print(
                f"Iter [{iteration:6d}/{opt.num_iter}] | "
                f"Train Loss: {loss.item():.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"CAR: {car:.4f} | WAR: {war:.4f} | "
                f"ETA: {eta_sec/60:.1f} min"
            )

            # Save to log file
            log_file.write(
                f"{iteration},{loss.item():.4f},{val_loss:.4f},"
                f"{car:.4f},{war:.4f},{elapsed:.1f}\n"
            )
            log_file.flush()

            # Save best model
            if car > best_car:
                best_car  = car
                best_iter = iteration
                torch.save(model.state_dict(),
                           os.path.join(opt.saved_dir, "best_accuracy.pth"))
                print(f"  ✅ New best CAR: {best_car:.4f} — model saved!")

    # ── Training Complete ──────────────────────────────────────
    total_time = (time.time() - start_time) / 60
    print(f"\n{'='*60}")
    print(f" Training Complete!")
    print(f" Total time     : {total_time:.1f} minutes")
    print(f" Best CAR       : {best_car:.4f} at iteration {best_iter}")
    print(f" Best model     : {opt.saved_dir}/best_accuracy.pth")
    print(f"{'='*60}\n")

    log_file.write(f"\nBest CAR: {best_car:.4f} at iter {best_iter}\n")
    log_file.close()

    # Save final model
    torch.save(model.state_dict(), os.path.join(opt.saved_dir, "model_final.pth"))


if __name__ == "__main__":
    opt = get_args()
    train(opt)
