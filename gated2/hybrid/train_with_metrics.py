# import torch
# import torch.nn as nn
# from torch.utils.data import DataLoader
# import os

# # Your specific model and updated dataset_combined.py imports
# from model import HybridTextRecognizer 
# from dataset_combined import get_dataloaders, IDX_TO_CHAR, PAD_IDX

# def calculate_metrics(model, loader, device):
#     """Calculates Character Accuracy (CAR) and Word Accuracy (WAR)."""
#     model.eval()
#     total_correct_chars = 0
#     total_chars = 0
#     total_correct_words = 0
#     total_words = 0
    
#     with torch.no_grad():
#         for images, labels, gt_texts in loader:
#             images, labels = images.to(device), labels.to(device)
            
#             # Forward pass
#             logits = model(images, labels) 
#             preds = logits.argmax(dim=-1)

#             # --- CAR Calculation (Character Level) ---
#             # Standard metric for OCR research
#             labels_aligned = labels[:, :logits.size(1)].contiguous()
#             mask = (labels_aligned != PAD_IDX) # Use your PAD_IDX (2)
#             total_correct_chars += ((preds == labels_aligned) & mask).sum().item()
#             total_chars += mask.sum().item()

#             # --- WAR Calculation (Sentence Level) ---
#             # Fast calculation using the 'texts' list from your collate_fn
#             for j in range(len(images)):
#                 # Convert prediction indices back to characters
#                 # Skipping <GO>, <EOS>, <PAD> during string reconstruction
#                 pred_indices = preds[j].tolist()
#                 pred_text = "".join([IDX_TO_CHAR[idx] for idx in pred_indices if idx not in [0, 1, 2]])
                
#                 # Ground truth comes directly from your dataset list
#                 if gt_texts[j].strip() == pred_text.strip():
#                     total_correct_words += 1
#                 total_words += 1

#     car = total_correct_chars / total_chars if total_chars > 0 else 0
#     war = total_correct_words / total_words if total_words > 0 else 0
#     return car, war

# def train_model():
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
#     # Configure your paths for the VJTI server
#     root_dir = '/home/mca/anushri_research_paper/project/recognition/gnhk_lmdb'
#     gnhk_json_dir = '/home/mca/anushri_research_paper/project/gnhk_dataset/train_data/train'

#     # Using your get_dataloaders factory
#     train_loader, val_loader = get_dataloaders(
#         root_dir=root_dir,
#         gnhk_train_dir=gnhk_json_dir,
#         batch_size=32,
#         num_workers=4
#     )
    
#     # Initialize your HVLT model
#     model = HybridTextRecognizer(num_classes=99).to(device)
#     optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
#     criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX) # Ignore PAD (2)

#     print(f"🚀 Starting Epoch-wise Metrics (Training on JSON + LMDB)")
    
#     for epoch in range(1, 31):
#         model.train()
#         epoch_loss = 0
        
#         for images, labels, _ in train_loader:
#             images, labels = images.to(device), labels.to(device)
            
#             optimizer.zero_grad()
#             outputs = model(images, labels)
            
#             # Loss calculation for transformer head
#             loss = criterion(outputs.view(-1, 99), labels[:, :outputs.size(1)].reshape(-1))
#             loss.backward()
#             optimizer.step()
#             epoch_loss += loss.item()

#         # Evaluate at the end of every epoch
#         val_car, val_war = calculate_metrics(model, val_loader, device)
        
#         print(f"\n✅ EPOCH {epoch} COMPLETE")
#         print(f"Avg Loss: {epoch_loss/len(train_loader):.4f}")
#         print(f"CAR: {val_car:.4f} ({val_car*100:.2f}%)")
#         print(f"WAR: {val_war:.4f} ({val_war*100:.2f}%)")
#         print("-" * 40)

# if __name__ == "__main__":
#     train_model()
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import os
import datetime

# Your specific model and updated dataset_combined.py imports
from model import HybridTextRecognizer 
from dataset_combined import get_dataloaders, IDX_TO_CHAR, PAD_IDX

# --- NEW STORAGE CONFIGURATION ---
SAVE_DIR = "/home/mca/anushri_research_paper/project/gated2/hybrid/final_run_results"
os.makedirs(SAVE_DIR, exist_ok=True)
LOG_FILE = os.path.join(SAVE_DIR, "training_progress_metrics.log")

def log_message(message):
    """Writes results to both console and the log file."""
    print(message)
    with open(LOG_FILE, "a") as f:
        f.write(message + "\n")

def calculate_metrics(model, loader, device):
    model.eval()
    total_correct_chars = 0
    total_chars = 0
    total_correct_words = 0
    total_words = 0
    
    with torch.no_grad():
        for images, labels, gt_texts in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images, labels) 
            preds = logits.argmax(dim=-1)

            labels_aligned = labels[:, :logits.size(1)].contiguous()
            mask = (labels_aligned != PAD_IDX)
            total_correct_chars += ((preds == labels_aligned) & mask).sum().item()
            total_chars += mask.sum().item()

            for j in range(len(images)):
                pred_indices = preds[j].tolist()
                # Filtering <GO>(0), <EOS>(1), <PAD>(2)
                pred_text = "".join([IDX_TO_CHAR[idx] for idx in pred_indices if idx not in [0, 1, 2]])
                
                if gt_texts[j].strip() == pred_text.strip():
                    total_correct_words += 1
                total_words += 1

    car = total_correct_chars / total_chars if total_chars > 0 else 0
    war = total_correct_words / total_words if total_words > 0 else 0
    return car, war

def train_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    best_war = 0.0
    
    root_dir = '/home/mca/anushri_research_paper/project/recognition/gnhk_lmdb'
    gnhk_json_dir = '/home/mca/anushri_research_paper/project/gnhk_dataset/train_data/train'

    train_loader, val_loader = get_dataloaders(
        root_dir=root_dir,
        gnhk_train_dir=gnhk_json_dir,
        batch_size=32,
        num_workers=4
    )
    
    model = HybridTextRecognizer(num_classes=99).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

    log_message(f"🚀 Starting New Run: {datetime.datetime.now()}")
    log_message(f"📂 Saving to: {SAVE_DIR}")
    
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

        val_car, val_war = calculate_metrics(model, val_loader, device)
        
        # --- LOGGING & CHECKPOINTING ---
        avg_loss = epoch_loss / len(train_loader)
        stats = (f"\n✅ EPOCH {epoch} COMPLETE\n"
                 f"Avg Loss: {avg_loss:.4f}\n"
                 f"CAR: {val_car:.4f} ({val_car*100:.2f}%)\n"
                 f"WAR: {val_war:.4f} ({val_war*100:.2f}%)\n"
                 f"{'-' * 40}")
        log_message(stats)

        # Save Latest Checkpoint
        torch.save(model.state_dict(), os.path.join(SAVE_DIR, "latest_checkpoint.pth"))

        # Save Best Model based on Word Accuracy (WAR)
        if val_war > best_war:
            best_war = val_war
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, "best_hvlt_model.pth"))
            log_message(f"⭐ New Best Model Saved (WAR: {val_war:.4f})")

if __name__ == "__main__":
    train_model()