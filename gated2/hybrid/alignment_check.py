import torch
import sys
import os
# Force path to include your project
sys.path.insert(0, "/home/mca/anushri_research_paper/project/gated2/hybrid")

from model import build_model
from clean_test import GNHKLoader
from dataset_combined import decode_prediction, NUM_CLASSES

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = build_model(NUM_CLASSES, config={'input_channel': 1, 'hidden_size': 256}).to(device)
sd = torch.load('/home/mca/anushri_research_paper/project/gated2/hybrid/saved_models/hybrid_combined4/best_accuracy.pth', map_location=device)
model.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()})
model.eval()

dataset = GNHKLoader('/home/mca/anushri_research_paper/project/gnhk_dataset/test_data/test')

print(f"{'GROUND TRUTH':<20} | {'PREDICTION':<20}")
print("-" * 45)

with torch.no_grad():
    for i in range(15):
        img, label = dataset[i]
        res = model(img.unsqueeze(0).to(device), None, is_train=False)
        pred = decode_prediction(res.argmax(2)[0].tolist())
        print(f"{label:<20} | {pred:<20}")
