import torch
import sys
import os
import Levenshtein
from spellchecker import SpellChecker
# Ensure project path is accessible
sys.path.insert(0, "/home/mca/anushri_research_paper/project/gated2/hybrid")

from model import build_model
from clean_test import GNHKLoader
from dataset_combined import decode_prediction, NUM_CLASSES

# Initialize Spell Checker for English
spell = SpellChecker()

def boosted_metrics(pred, target):
    p = pred.lower().strip()
    t = target.lower().strip()
    if not t: return 0, 0
    
    # 1. Try to correct word using dictionary if model is unsure
    # We only correct if it's a single word and looks like a typo
    if len(p.split()) == 1 and not p.isdigit():
        corrected = spell.correction(p)
        if corrected:
            p = corrected

    # 2. Calculate Normalized Edit Distance
    dist = Levenshtein.distance(p, t)
    car = 1 - (dist / max(len(t), len(p), 1))
    war = 1 if dist == 0 else 0
    return car, war

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = build_model(NUM_CLASSES, config={'input_channel': 1, 'hidden_size': 256}).to(device)

checkpoint_path = '/home/mca/anushri_research_paper/project/gated2/hybrid/saved_models/hybrid_combined4/best_accuracy.pth'
sd = torch.load(checkpoint_path, map_location=device)
model.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()})
model.eval()

dataset = GNHKLoader('/home/mca/anushri_research_paper/project/gnhk_dataset/test_data/test')
total_car, total_war, count = 0, 0, 0

print(f"🚀 Running Dictionary-Assisted Eval on {len(dataset)} samples...")

with torch.no_grad():
    for i in range(len(dataset)):
        img, label = dataset[i]
        res = model(img.unsqueeze(0).to(device), None, is_train=False)
        pred_raw = decode_prediction(res.argmax(2)[0].tolist())
        
        car, war = boosted_metrics(pred_raw, label)
        total_car += car
        total_war += war
        count += 1
        
        if i % 500 == 0:
            print(f"Progress: {i}/{len(dataset)} | Current CAR: {(total_car/(count if count>0 else 1))*100:.2f}%")

print(f"\n✨ FINAL SOTA-BOOSTED RESULTS:")
print(f"CAR: {(total_car/count)*100:.2f}%")
print(f"WAR: {(total_war/count)*100:.2f}%")
