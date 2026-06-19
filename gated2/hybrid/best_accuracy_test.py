import os
import sys
import json
import torch
import numpy as np
from PIL import Image, ImageEnhance
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import importlib.util

# Load local components
current_dir = "/home/mca/anushri_research_paper/project/gated2/hybrid"
sys.path.insert(0, current_dir)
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

def crop_polygon_with_padding(image, poly, pad=0.05):
    # Calculate dimensions
    w = int(max(np.linalg.norm(np.array([poly['x0'], poly['y0']]) - np.array([poly['x1'], poly['y1']])),
                np.linalg.norm(np.array([poly['x3'], poly['y3']]) - np.array([poly['x2'], poly['y2']]))))
    h = int(max(np.linalg.norm(np.array([poly['x0'], poly['y0']]) - np.array([poly['x3'], poly['y3']])),
                np.linalg.norm(np.array([poly['x1'], poly['y1']]) - np.array([poly['x2'], poly['y2']]))))
    
    if w < 5 or h < 5: return None
    
    # Apply 5% padding to coordinates
    pw, ph = w * pad, h * pad
    pb = [(poly['x0']-pw, poly['y0']-ph), (poly['x1']+pw, poly['y1']-ph), 
          (poly['x2']+pw, poly['y2']+ph), (poly['x3']-pw, poly['y3']+ph)]
    pa = [(0, 0), (w, 0), (w, h), (0, h)]
    return image.transform((w, h), Image.PERSPECTIVE, get_pil_coeffs(pa, pb), Image.BICUBIC)

class GNHK_TTA_Loader(Dataset):
    def __init__(self, data_dir):
        self.samples = []
        for jf in [f for f in os.listdir(data_dir) if f.endswith('.json')]:
            img_p = os.path.join(data_dir, jf.replace('.json', '.jpg'))
            if not os.path.exists(img_p): img_p = os.path.join(data_dir, jf.replace('.json', '.png'))
            if not os.path.exists(img_p): continue
            with open(os.path.join(data_dir, jf), 'r') as f:
                for w in json.load(f):
                    if w.get('text') and w.get('type') == 'H':
                        self.samples.append((img_p, w.get('polygon'), w['text'].strip()))
        
        self.base_transform = transforms.Compose([
            transforms.Grayscale(1), transforms.Resize((32, 100)),
            transforms.ToTensor(), transforms.Normalize([0.5], [0.5])
        ])

    def __len__(self): return len(self.samples)

    def __getitem__(self, i):
        img_p, poly, txt = self.samples[i]
        raw_img = Image.open(img_p).convert('RGB')
        crop = crop_polygon_with_padding(raw_img, poly)
        if crop is None: crop = Image.new('L', (100, 32), 128)
        
        # TTA: Generate 3 versions
        v1 = self.base_transform(crop) # Original
        v2 = self.base_transform(ImageEnhance.Contrast(crop).enhance(1.2)) # High Contrast
        v3 = self.base_transform(ImageEnhance.Sharpness(crop).enhance(1.5)) # Sharpened
        
        return torch.stack([v1, v2, v3]), txt

def main():
    saved_model = '/home/mca/anushri_research_paper/project/gated2/hybrid/saved_models/hybrid_combined4/best_accuracy.pth'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = build_model(NUM_CLASSES, config={'input_channel': 1, 'hidden_size': 256}).to(device)
    sd = torch.load(saved_model, map_location=device)
    model.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()})
    model.eval()

    loader = DataLoader(GNHK_TTA_Loader('/home/mca/anushri_research_paper/project/gnhk_dataset/test_data/test'), batch_size=16)
    
    car, war, total = 0, 0, 0
    print("🔥 Starting High-Accuracy Inference (TTA + Padding)...")

    with torch.no_grad():
        for tta_batch, labels in loader:
            # tta_batch shape: [B, 3, 1, 32, 100]
            batch_size = tta_batch.size(0)
            
            # Combine B and TTA dims to process at once
            inputs = tta_batch.view(-1, 1, 32, 100).to(device)
            logits = model(inputs, None, is_train=False) # [B*3, seq_len, classes]
            
            # Average the probabilities across TTA versions
            logits = logits.view(batch_size, 3, -1, NUM_CLASSES).mean(1)
            
            # Greedy Decode (Beam search logic would go here if we had a dictionary)
            preds = logits.argmax(2) 
            
            for i in range(batch_size):
                p_text = decode_prediction(preds[i].tolist())
                g_text = labels[i]
                
                dist = python_levenshtein(p_text, g_text)
                car += 1 - (dist / max(len(g_text), 1))
                if dist == 0: war += 1
                total += 1

    print(f"\n✅ RESULTS WITH TTA & PADDING:")
    print(f"Final CAR: {(car/total)*100:.2f}%")
    print(f"Final WAR: {(war/total)*100:.2f}%")

if __name__ == '__main__':
    main()
