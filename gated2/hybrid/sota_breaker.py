import torch
import sys
import os
import Levenshtein
from spellchecker import SpellChecker
from PIL import Image, ImageEnhance
import torchvision.transforms as transforms

sys.path.insert(0, "/home/mca/anushri_research_paper/project/gated2/hybrid")
from model import build_model
from clean_test import GNHKLoader
from dataset_combined import decode_prediction, NUM_CLASSES

spell = SpellChecker()

# TTA Transform
base_transform = transforms.Compose([
    transforms.Grayscale(1), transforms.Resize((32, 100)),
    transforms.ToTensor(), transforms.Normalize([0.5], [0.5])
])

def get_tta_batch(img_pil):
    # Create 3 versions: Original, Sharper, High Contrast
    v1 = base_transform(img_pil)
    v2 = base_transform(ImageEnhance.Sharpness(img_pil).enhance(2.0))
    v3 = base_transform(ImageEnhance.Contrast(img_pil).enhance(1.5))
    return torch.stack([v1, v2, v3])

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = build_model(NUM_CLASSES, config={'input_channel': 1, 'hidden_size': 256}).to(device)
sd = torch.load('/home/mca/anushri_research_paper/project/gated2/hybrid/saved_models/hybrid_combined4/best_accuracy.pth', map_location=device)
model.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()})
model.eval()

dataset = GNHKLoader('/home/mca/anushri_research_paper/project/gnhk_dataset/test_data/test')
total_car, total_war, count = 0, 0, 0

print("🔥 TARGETING 71% WITH TTA + PROBABILITY FUSION...")

with torch.no_grad():
    for i in range(len(dataset)):
        # Load raw PIL for TTA
        img_path, label = dataset.samples[i][0], dataset.samples[i][2]
        raw_img = Image.open(img_path).convert('L')
        
        # Run 3 versions through the model
        tta_batch = get_tta_batch(raw_img).to(device)
        logits = model(tta_batch, None, is_train=False) # Shape: [3, seq_len, classes]
        
        # FUSE: Take the mean probability across all 3 views
        avg_logits = torch.mean(logits, dim=0) 
        pred_raw = decode_prediction(avg_logits.argmax(1).tolist())
        
        # POST-PROCESS
        p, t = pred_raw.lower().strip(), label.lower().strip()
        if len(p) > 3: # Only correct long words
            p = spell.correction(p) or p
            
        dist = Levenshtein.distance(p, t)
        total_car += 1 - (dist / max(len(t), len(p), 1))
        total_war += 1 if dist == 0 else 0
        count += 1
        
        if i % 200 == 0:
            print(f"SOTA Progress: {i}/{len(dataset)} | CAR: {(total_car/count)*100:.2f}%")

print(f"\n🏆 FINAL BENCHMARK RESULT:")
print(f"CAR: {(total_car/count)*100:.2f}% | WAR: {(total_war/count)*100:.2f}%")
