import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import os
import datetime

# CRITICAL: Import the Non-Gated version for this specific run
from model_nongated import HybridTextRecognizer 
from dataset_combined import get_dataloaders, IDX_TO_CHAR, PAD_IDX

# --- CONFIGURATION ---
SAVE_DIR = "/home/mca/anushri_research_paper/project/gated2/hybrid/ablation_results"
os.makedirs(SAVE_DIR, exist_ok=True)
LOG_FILE = os.path.join(SAVE_DIR, "ablation_training.log")

def log_message(message):
    """Logs to both console and file for thesis documentation."""
    print(message)
    with open(LOG_FILE, "a") as f:
        f.write(message + "\n")

def calculate_metrics(model, loader, device):
    model.eval()
    total_correct_chars, total_chars = 0, 0
    total_correct_words, total_words = 0, 0
    
    with torch.no_grad():
        for images, labels, gt_texts in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images, labels) 
            preds = logits.argmax(dim=-1)

            # CAR Calculation
            labels_aligned = labels[:, :logits.size(1)].contiguous()
            mask = (labels_aligned != PAD_IDX)
            total_correct_chars += ((preds == labels_aligned) & mask).sum().item()
            total_chars += mask.sum().item()

            # WAR Calculation
            for j in range(len(images)):
                pred_indices = preds[j].tolist()
                pred_text = "".join([IDX_TO_CHAR[idx] for idx in pred_indices if idx not in [0, 1, 2]])
                if gt_texts[j].strip() == pred_text.strip():
                    total_correct_words += 1
                total_words += 1

    car = total_correct_chars / total_chars if total_chars > 0 else 0
    war = total_correct_words / total_words if total_words > 0 else 0
    return car, war

def train_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    best_car = 0.0
    
    # Paths configured for VJTI research server
    train_loader, val_loader = get_dataloaders(
        root_dir='/home/mca/anushri_research_paper/project/recognition/gnhk_lmdb',
        gnhk_train_dir='/home/mca/anushri_research_paper/project/gnhk_dataset/train_data/train',
        batch_size=32,
        num_workers=4
    )
    
    model = HybridTextRecognizer(num_classes=99).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

    log_message(f"🧪 STARTING ABLATION: Non-Gated ResNet + Swin-RoBERTa")
    log_message(f"📅 Start Time: {datetime.datetime.now()}")
    
    for epoch in range(1, 31):
        model.train()
        epoch_loss = 0
        for images, labels, _ in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images, labels)
            loss = criterion(outputs.view(-1, 99), labels[:, :outputs.size(1)].reshape(-1))
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        # Evaluate at the end of every epoch
        val_car, val_war = calculate_metrics(model, val_loader, device)
        avg_loss = epoch_loss / len(train_loader)
        
        stats = (f"EPOCH {epoch} | Loss: {avg_loss:.4f} | CAR: {val_car*100:.2f}% | WAR: {val_war*100:.2f}%")
        log_message(stats)

        # Save Best Model based on Character Accuracy
        if val_car > best_car:
            best_car = val_car
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, "best_ablation_model.pth"))
            log_message(f"⭐ New Best Ablation Model (CAR: {val_car*100:.2f}%)")

if __name__ == "__main__":
    train_model()