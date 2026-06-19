import torch
import os
from model import HybridTextRecognizer
from dataset_combined import GNHKJsonDataset
from torch.utils.data import DataLoader

def calculate_car(preds, targets):
    # Masking out padding index (2)
    mask = targets != 2 
    if mask.sum() == 0: return 0
    correct = (preds[mask] == targets[mask]).sum().item()
    total = mask.sum().item()
    return correct / total

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 1. Update to your latest 50-layer model
model = HybridTextRecognizer(num_classes=99, num_gated_layers=6).to(device)
checkpoint_path = '/home/mca/anushri_research_paper/project/gated2/hybrid/saved_models/research_final_v2/fusion_stable_epoch_50.pth'

if os.path.exists(checkpoint_path):
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    print(f"✅ Loaded checkpoint: {checkpoint_path}")
else:
    print(f"❌ Error: Checkpoint not found at {checkpoint_path}")
    exit()

model.eval()

# 2. Dataset Setup - Recommend testing on UNSEEN data if available
# Change path to 'test_data/test' for publication-ready results
dataset = GNHKJsonDataset(
    data_dir='/home/mca/anushri_research_paper/project/gnhk_dataset/train_data/train',
    max_label_len=25,
    imgH=32,
    imgW=100,
    augment=False
)
loader = DataLoader(dataset, batch_size=32, shuffle=False)

total_car = 0
print(f"Evaluating over {len(loader)} batches...")

with torch.no_grad():
    for i, (images, labels, _) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)
        logits = model(images, labels)
        preds = torch.argmax(logits, dim=-1)
        
        # Alignment for HVLT Architecture
        labels_aligned = labels[:, :preds.size(1)]
        total_car += calculate_car(preds, labels_aligned)
        
        if i % 50 == 0:
            print(f"Processed batch {i}/{len(loader)}")

final_car = total_car / len(loader)
print(f"\n🏆 FINAL CAR for Epoch 50: {final_car:.4f}")