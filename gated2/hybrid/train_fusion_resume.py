# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import DataLoader
# import os
# from model import HybridTextRecognizer 
# from dataset_combined import GNHKJsonDataset

# def main():
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     save_dir = "/home/mca/anushri_research_paper/project/gated2/hybrid/saved_models/research_final_v2"
    
#     # 1. LOAD EXPERT TEACHERS
#     expert_syn = HybridTextRecognizer(num_classes=99, num_gated_layers=6).to(device)
#     expert_syn.load_state_dict(torch.load("/home/mca/anushri_research_paper/project/gated2/hybrid/saved_models/hybrid_combined4/best_accuracy_80p44.pth", map_location=device))
#     expert_syn.eval()

#     expert_hw = HybridTextRecognizer(num_classes=99, num_gated_layers=6).to(device)
#     expert_hw.load_state_dict(torch.load("/home/mca/anushri_research_paper/project/gated2/hybrid/saved_models/hybrid_combined/best_accuracy.pth", map_location=device))
#     expert_hw.eval()

#     # 2. LOAD STUDENT FROM THE LAST SUCCESSFUL EPOCH (19)
#     student = HybridTextRecognizer(num_classes=99, num_gated_layers=6).to(device)
#     student.load_state_dict(torch.load(os.path.join(save_dir, "fusion_stable_epoch_19.pth"), map_location=device))
#     student.train()

#     train_dataset = GNHKJsonDataset(
#         data_dir='/home/mca/anushri_research_paper/project/gnhk_dataset/train_data/train',
#         max_label_len=25, imgH=32, imgW=100, augment=True
#     )
#     train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4)

#     criterion_ce = nn.CrossEntropyLoss(ignore_index=2) 
#     optimizer = optim.Adam(student.parameters(), lr=0.00005) # Reduced LR for stability

#     print("--- Resuming Research Fusion: Epoch 20 to 50 ---")

#     for epoch in range(20, 51):
#         for i, (images, labels, _) in enumerate(train_loader):
#             images, labels = images.to(device), labels.to(device)
#             with torch.no_grad():
#                 logits_syn = expert_syn(images, labels) 
#                 logits_hw = expert_hw(images, labels)

#             logits_student = student(images, labels)
#             labels_aligned = labels[:, :logits_student.size(1)].contiguous()

#             loss_ce = criterion_ce(logits_student.view(-1, 99), labels_aligned.view(-1))
            
#             optimizer.zero_grad()
#             loss_ce.backward()
#             optimizer.step()

#             if i % 100 == 0:
#                 print(f"Epoch [{epoch}], Step [{i}/{len(train_loader)}] | Loss: {loss_ce.item():.4f}")

#         torch.save(student.state_dict(), os.path.join(save_dir, f"fusion_stable_epoch_{epoch}.pth"))
#         print(f"--- Epoch {epoch} Saved ---")

# if __name__ == "__main__":
#     main()
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import six
from PIL import Image

# Ensure these imports match your local file names
from model import HybridTextRecognizer 
from dataset_combined import LmdbDataset 

def validate(model, val_loader, device):
    """Calculates the true CAR on the validation set without labels aid."""
    model.eval() 
    correct_chars = 0
    total_chars = 0
    
    with torch.no_grad():
        for images, labels, _ in val_loader:
            images, labels = images.to(device), labels.to(device)
            
            # Forward pass
            logits = model(images, labels)
            preds = logits.argmax(dim=-1) 
            
            # Align and Mask Padding (PAD_IDX = 2)
            labels_aligned = labels[:, :logits.size(1)].contiguous()
            mask = (labels_aligned != 2)
            
            correct_chars += ((preds == labels_aligned) & mask).sum().item()
            total_chars += mask.sum().item()

    model.train() # Switch back to training mode
    return correct_chars / total_chars if total_chars > 0 else 0

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    save_dir = "/home/mca/anushri_research_paper/project/gated2/hybrid/saved_models/research_final_v2"
    
    # 1. LOAD EXPERT TEACHERS (Fixed Weights)
    expert_syn = HybridTextRecognizer(num_classes=99, num_gated_layers=6).to(device)
    expert_syn.load_state_dict(torch.load("/home/mca/anushri_research_paper/project/gated2/hybrid/saved_models/hybrid_combined4/best_accuracy_80p44.pth", map_location=device))
    expert_syn.eval()

    expert_hw = HybridTextRecognizer(num_classes=99, num_gated_layers=6).to(device)
    expert_hw.load_state_dict(torch.load("/home/mca/anushri_research_paper/project/gated2/hybrid/saved_models/hybrid_combined/best_accuracy.pth", map_location=device))
    expert_hw.eval()

    # 2. LOAD STUDENT (Resuming from Epoch 19)
    student = HybridTextRecognizer(num_classes=99, num_gated_layers=6).to(device)
    student.load_state_dict(torch.load(os.path.join(save_dir, "fusion_stable_epoch_19.pth"), map_location=device))
    student.train()

    # 3. DATA LOADERS
    # Training uses the GNHK JSON dataset as before
    from dataset_combined import GNHKJsonDataset
    train_dataset = GNHKJsonDataset(
        data_dir='/home/mca/anushri_research_paper/project/gnhk_dataset/train_data/train',
        max_label_len=25, imgH=32, imgW=100, augment=True
    )
    
    # NEW: Validation uses the LMDB dataset for speed and accuracy
    val_dataset = LmdbDataset(
        root='/home/mca/anushri_research_paper/project/recognition/gnhk_lmdb/valid',
        max_label_len=25, imgH=32, imgW=100, augment=False
    )

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4)

    criterion_ce = nn.CrossEntropyLoss(ignore_index=2) 
    optimizer = optim.Adam(student.parameters(), lr=0.00005)

    print(f"--- Resuming Fusion Training | Target: Epoch 50 ---")
    
    best_val_car = 0.0

    for epoch in range(20, 51):
        running_loss = 0.0
        for i, (images, labels, _) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            # Student Prediction
            logits_student = student(images, labels)
            labels_aligned = labels[:, :logits_student.size(1)].contiguous()

            loss_ce = criterion_ce(logits_student.view(-1, 99), labels_aligned.view(-1))
            
            optimizer.zero_grad()
            loss_ce.backward()
            optimizer.step()
            
            running_loss += loss_ce.item()

            if i % 100 == 0:
                print(f"Epoch [{epoch}], Step [{i}/{len(train_loader)}] | Loss: {loss_ce.item():.4f}")

        # --- VALIDATION STEP ---
        current_val_car = validate(student, val_loader, device)
        print(f"🏆 EPOCH {epoch} COMPLETED | Avg Loss: {running_loss/len(train_loader):.4f} | VAL CAR: {current_val_car:.4f}")

        # SAVE BEST MODEL BASED ON VALIDATION
        if current_val_car > best_val_car:
            best_val_car = current_val_car
            torch.save(student.state_dict(), os.path.join(save_dir, "best_research_fusion_model.pth"))
            print(f"⭐ New Best Model Saved with CAR: {current_val_car:.4f}")

        # REGULAR CHECKPOINT
        torch.save(student.state_dict(), os.path.join(save_dir, f"fusion_stable_epoch_{epoch}.pth"))

if __name__ == "__main__":
    main()