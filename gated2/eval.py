import os
import json
import argparse
import cv2
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader

from dataset import NUM_CLASSES, decode_prediction, CHAR_TO_IDX, GO_IDX, EOS_IDX, PAD_IDX
from model import build_model
print("THIS IS MY NEW FILE ✅")
EXCLUDE_TOKENS = {'%math%', '%SC%', '%NA%', '%sp%', '%ignore%'}

def encode_label(text, max_len):
    tokens = [GO_IDX]
    for c in text[:max_len]:
        tokens.append(CHAR_TO_IDX.get(c, 3))
    tokens.append(EOS_IDX)
    while len(tokens) < max_len + 2:
        tokens.append(PAD_IDX)
    return torch.tensor(tokens[:max_len + 2], dtype=torch.long)

class GNHKTestDataset(Dataset):
    def __init__(self, data_dir, imgH=32, imgW=100, max_label_len=25):
        self.samples = []
        json_files = sorted([f for f in os.listdir(data_dir) if f.endswith('.json')])
        for jf in json_files:
            json_path = os.path.join(data_dir, jf)
            img_path  = os.path.join(data_dir, jf.replace('.json', '.jpg'))
            if not os.path.exists(img_path):
                img_path = os.path.join(data_dir, jf.replace('.json', '.png'))
            if not os.path.exists(img_path):
                continue
            with open(json_path, 'r') as f:
                words = json.load(f)
            for word in words:
                text = word.get('text', '').strip()
                if text and len(text) <= max_label_len:
                    self.samples.append((img_path, word.get('polygon', {}), text))

        self.transform = transforms.Compose([
            transforms.Grayscale(1),
            transforms.Resize((imgH, imgW)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, polygon, text = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        return self.transform(image), encode_label(text, 25), text

def collate_fn(batch):
    images, labels, texts = zip(*batch)
    return torch.stack(images), torch.stack(labels), list(texts)

def compute_car_war(preds, targets):
    correct_words = sum(p == g for p, g in zip(preds, targets))
    total_chars = sum(max(len(p), len(g)) for p, g in zip(preds, targets))
    correct_chars = sum(sum(pc == gc for pc, gc in zip(p, g)) for p, g in zip(preds, targets))
    return correct_chars / total_chars, correct_words / len(preds)

def evaluate(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Running evaluation...")

    test_dir = os.path.join(args.data_dir, 'test_data', 'test')
    dataset = GNHKTestDataset(test_dir)
    loader = DataLoader(dataset, batch_size=64, shuffle=False, collate_fn=collate_fn)

    model = build_model(NUM_CLASSES, config={
    'input_channel': 1,
    'imgH': 32,
    'imgW': 100,
    'hidden_size': 256,        # ⭐ CRITICAL FIX
    'batch_max_length': 25,
    'num_fiducial': 20
    }).to(device)

    model.load_state_dict(torch.load(args.saved_model, map_location=device))
    model.eval()

    preds, gts = [], []
    for images, labels, texts in loader:
        images = images.to(device)
        labels = labels.to(device)
        output = model(images, labels, is_train=False)
        pred_ids = output.argmax(dim=-1)

        for i in range(pred_ids.size(0)):
            preds.append(decode_prediction(pred_ids[i].tolist()))
            gts.append(texts[i])

    car, war = compute_car_war(preds, gts)
    print(f"CAR: {car:.4f}, WAR: {war:.4f}")

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', default='/home/mca/anushri_research_paper/project/gnhk_dataset')
    p.add_argument('--saved_model', default='saved_models/hybrid_gnhk/best_accuracy.pth')
    return p.parse_args()

if __name__ == '__main__':
    evaluate(get_args())
