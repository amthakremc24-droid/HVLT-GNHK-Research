import os
import sys
import json
import argparse
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import importlib.util

# 1. Direct Imports from your training components
# This ensures we use your 'build_model' and 'decode_prediction'
try:
    from model import build_model
    from dataset_combined import decode_prediction
    print("✅ Successfully linked to local model and dataset components.")
except ImportError as e:
    print(f"❌ Import Error: {e}")
    print("Make sure you run this script from inside the hybrid folder.")
    sys.exit(1)

# 2. Pure Python Levenshtein for accurate CAR
def python_levenshtein(s1, s2):
    if len(s1) < len(s2): return python_levenshtein(s2, s1)
    if not s2: return len(s1)
    prev = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        curr = [i + 1]
        for j, c2 in enumerate(s2):
            curr.append(min(prev[j+1]+1, curr[j]+1, prev[j]+(c1!=c2)))
        prev = curr
    return prev[-1]

# 3. Perspective Crop Logic (Replaces OpenCV)
def get_pil_coeffs(pa, pb):
    matrix = []
    for p1, p2 in zip(pa, pb):
        matrix.append([p1[0], p1[1], 1, 0, 0, 0, -p2[0]*p1[0], -p2[0]*p1[1]])
        matrix.append([0, 0, 0, p1[0], p1[1], 1, -p2[1]*p1[0], -p2[1]*p1[1]])
    res = np.linalg.solve(np.matrix(matrix, dtype=float), np.array(pb).reshape(8))
    return np.array(res).reshape(8)

def crop_polygon(image, poly):
    w = int(max(np.linalg.norm(np.array([poly['x0'], poly['y0']]) - np.array([poly['x1'], poly['y1']])),
                np.linalg.norm(np.array([poly['x3'], poly['y3']]) - np.array([poly['x2'], poly['y2']]))))
    h = int(max(np.linalg.norm(np.array([poly['x0'], poly['y0']]) - np.array([poly['x3'], poly['y3']])),
                np.linalg.norm(np.array([poly['x1'], poly['y1']]) - np.array([poly['x2'], poly['y2']]))))
    if w < 5 or h < 5: return None
    pb = [(poly['x0'], poly['y0']), (poly['x1'], poly['y1']), (poly['x2'], poly['y2']), (poly['x3'], poly['y3'])]
    pa = [(0, 0), (w, 0), (w, h), (0, h)]
    return image.transform((w, h), Image.PERSPECTIVE, get_pil_coeffs(pa, pb), Image.BICUBIC)

# 4. Dataset Loader for GNHK Test Set
class GNHKTestLoader(Dataset):
    def __init__(self, data_dir, imgH=32, imgW=100):
        self.samples = []
        self.imgH, self.imgW = imgH, imgW
        for jf in [f for f in os.listdir(data_dir) if f.endswith('.json')]:
            img_p = os.path.join(data_dir, jf.replace('.json', '.jpg'))
            if not os.path.exists(img_p): img_p = os.path.join(data_dir, jf.replace('.json', '.png'))
            if not os.path.exists(img_p): continue
            with open(os.path.join(data_dir, jf), 'r') as f:
                for w in json.load(f):
                    if w.get('text') and w.get('type') == 'H':
                        self.samples.append((img_p, w.get('polygon'), w['text'].strip()))
        self.transform = transforms.Compose([
            transforms.Grayscale(1), transforms.Resize((imgH, imgW)),
            transforms.ToTensor(), transforms.Normalize([0.5], [0.5])
        ])
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        img_p, poly, txt = self.samples[i]
        img = Image.open(img_p).convert('RGB')
        crop = crop_polygon(img, poly)
        if crop is None: crop = Image.new('L', (self.imgW, self.imgH), 128)
        return self.transform(crop), txt

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--test_dir', default='/home/mca/anushri_research_paper/project/gnhk_dataset/test_data/test')
    parser.add_argument('--saved_model', default='/home/mca/anushri_research_paper/project/gated2/hybrid/saved_models/hybrid_combined4/best_accuracy.pth')
    parser.add_argument('--hidden_size', type=int, default=256)
    parser.add_argument('--batch_max_length', type=int, default=25)
    args = parser.parse_args()

    # The character count needs to match your 'dataset_combined' NUM_CLASSES
    # Importing it directly from your file to avoid "num_class" errors
    from dataset_combined import NUM_CLASSES

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Build model using your exact training config
    model = build_model(NUM_CLASSES, config={
        'input_channel': 1,
        'imgH': 32,
        'imgW': 100,
        'hidden_size': args.hidden_size,
        'batch_max_length': args.batch_max_length,
        'num_fiducial': 20,
        'dropout': 0.0
    }).to(device)

    # Load weights
    state_dict = torch.load(args.saved_model, map_location=device)
    model.load_state_dict({k.replace('module.', ''): v for k, v in state_dict.items()})
    model.eval()

    loader = DataLoader(GNHKTestLoader(args.test_dir), batch_size=64, shuffle=False)
    all_p, all_g = [], []

    print(f"📊 Starting evaluation on {len(loader.dataset)} GNHK samples...")
    with torch.no_grad():
        for imgs, lbls in loader:
            imgs = imgs.to(device)
            # Match the training forward pass (labels=None for inference)
            preds = model(imgs, None, is_train=False)
            pred_ids = preds.argmax(dim=-1)
            for i in range(imgs.size(0)):
                all_p.append(decode_prediction(pred_ids[i].tolist()))
                all_g.append(lbls[i])

    car_acc, war_acc = 0, 0
    for p, g in zip(all_p, all_g):
        dist = python_levenshtein(p, g)
        car_acc += 1 - (dist / max(len(g), 1))
        if dist == 0: war_acc += 1
    
    total = len(all_p)
    print(f"\n--- GNHK Test Results ---")
    print(f"Character Accuracy (CAR): {(car_acc/total)*100:.2f}%")
    print(f"Word Accuracy (WAR): {(war_acc/total)*100:.2f}%")

if __name__ == '__main__':
    main()
