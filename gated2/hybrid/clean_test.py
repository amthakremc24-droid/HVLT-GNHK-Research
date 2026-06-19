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

# --- HYBRID-SPECIFIC LOADING ---
local_path = "/home/mca/anushri_research_paper/project/gated2/hybrid/model.py"
spec = importlib.util.spec_from_file_location("custom_model", local_path)
custom_model = importlib.util.module_from_spec(spec)
sys.modules["model"] = custom_model
spec.loader.exec_module(custom_model)

# Now import the correct names from your model.py
from model import build_model 
from dataset_combined import decode_prediction, NUM_CLASSES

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

class GNHKLoader(Dataset):
    def __init__(self, data_dir):
        self.samples = []
        if not os.path.exists(data_dir): return
        for jf in [f for f in os.listdir(data_dir) if f.endswith('.json')]:
            img_p = os.path.join(data_dir, jf.replace('.json', '.jpg'))
            if not os.path.exists(img_p): img_p = os.path.join(data_dir, jf.replace('.json', '.png'))
            if not os.path.exists(img_p): continue
            with open(os.path.join(data_dir, jf), 'r') as f:
                for w in json.load(f):
                    if w.get('text') and w.get('type') == 'H':
                        self.samples.append((img_p, w.get('polygon'), w['text'].strip()))
        self.transform = transforms.Compose([
            transforms.Grayscale(1), transforms.Resize((32, 100)),
            transforms.ToTensor(), transforms.Normalize([0.5], [0.5])
        ])
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        img_p, poly, txt = self.samples[i]
        img = Image.open(img_p).convert('RGB')
        crop = crop_polygon(img, poly)
        if crop is None: crop = Image.new('L', (100, 32), 128)
        return self.transform(crop), txt

def main():
    saved_model_path = '/home/mca/anushri_research_paper/project/gated2/hybrid/saved_models/hybrid_combined4/best_accuracy.pth'
    test_dir = '/home/mca/anushri_research_paper/project/gnhk_dataset/test_data/test'
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Using your build_model function instead of 'Model()'
    model = build_model(NUM_CLASSES, config={
        'input_channel': 1,
        'hidden_size': 256,
        'num_gated_layers': 6  # Change to 8 if you trained with 8
    }).to(device)

    sd = torch.load(saved_model_path, map_location=device)
    new_sd = {k.replace('module.', ''): v for k, v in sd.items()}
    model.load_state_dict(new_sd)
    model.eval()

    dataset = GNHKLoader(test_dir)
    loader = DataLoader(dataset, batch_size=32, shuffle=False)
    all_p, all_g = [], []

    print(f"📊 Testing {len(dataset)} samples on {device}...")
    with torch.no_grad():
        for imgs, lbls in loader:
            # Note: passing None for 'text' as it is inference
            res = model(imgs.to(device), None, is_train=False)
            _, idxs = res.max(2)
            for i in range(imgs.size(0)):
                all_p.append(decode_prediction(idxs[i].tolist()))
                all_g.append(lbls[i])

    car, war = 0, 0
    for p_txt, g_txt in zip(all_p, all_g):
        d = python_levenshtein(p_txt, g_txt)
        car += 1 - (d / max(len(g_txt), 1))
        if d == 0: war += 1
    
    total = len(all_p) if len(all_p) > 0 else 1
    print(f"\nFinal Result: CAR {(car/total)*100:.2f}% | WAR {(war/total)*100:.2f}%")

if __name__ == '__main__':
    main()
