
import os
import json
import six
import lmdb
import cv2
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader, ConcatDataset
import torchvision.transforms as transforms

# ── OCR Configuration ────────────────────────────────────────────────────────
EXCLUDE_TOKENS = {'%math%', '%SC%', '%NA%', '%sp%', '%ignore%'}
CHARS = ' !"#$%&\'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~'

GO_IDX  = 0
EOS_IDX = 1
PAD_IDX = 2
UNK_IDX = 3

CHAR_TO_IDX = {c: i + 4 for i, c in enumerate(CHARS)}
IDX_TO_CHAR = {v: k for k, v in CHAR_TO_IDX.items()}
IDX_TO_CHAR.update({GO_IDX: '<GO>', EOS_IDX: '<EOS>', PAD_IDX: '<PAD>', UNK_IDX: '<UNK>'})

NUM_CLASSES = len(CHARS) + 4 

# ── Processing Utilities ─────────────────────────────────────────────────────
def encode_label(text, max_len):
    """Converts string to tensor of indices with GO, EOS, and PAD."""
    tokens = [GO_IDX]
    for c in text[:max_len]:
        tokens.append(CHAR_TO_IDX.get(c, UNK_IDX))
    tokens.append(EOS_IDX)
    while len(tokens) < max_len + 2:
        tokens.append(PAD_IDX)
    return torch.tensor(tokens[:max_len + 2], dtype=torch.long)

def crop_word_polygon(image, polygon):
    """Performs perspective transformation to straighten handwritten words."""
    img_cv = np.array(image)
    pts = np.array([[polygon['x0'], polygon['y0']], [polygon['x1'], polygon['y1']],
                    [polygon['x2'], polygon['y2']], [polygon['x3'], polygon['y3']]], dtype=np.float32)
    
    width = int(max(np.linalg.norm(pts[0]-pts[1]), np.linalg.norm(pts[3]-pts[2])))
    height = int(max(np.linalg.norm(pts[0]-pts[3]), np.linalg.norm(pts[1]-pts[2])))
    
    if width < 2 or height < 2: return None
    
    dst = np.array([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(pts, dst)
    warp = cv2.warpPerspective(img_cv, M, (width, height))
    return Image.fromarray(warp)

def get_transforms(imgH, imgW, augment=False):
    """Standardized transforms for Grayscale OCR."""
    ops = [transforms.Grayscale(num_output_channels=1), transforms.Resize((imgH, imgW))]
    if augment:
        ops += [
            transforms.RandomAffine(degrees=5, translate=(0.03, 0.03), scale=(0.9, 1.1), shear=5),
            transforms.ColorJitter(brightness=0.4, contrast=0.4),
        ]
    ops += [transforms.ToTensor(), transforms.Normalize(mean=[0.5], std=[0.5])]
    return transforms.Compose(ops)

# ── Dataset Classes ──────────────────────────────────────────────────────────
class LmdbDataset(Dataset):
    def __init__(self, root, max_label_len=25, imgH=32, imgW=100, augment=False):
        self.max_label_len = max_label_len
        if not os.path.exists(os.path.join(root, 'data.mdb')):
            raise FileNotFoundError(f"Missing data.mdb at {root}")
            
        self.env = lmdb.open(root, max_readers=32, readonly=True, lock=False, readahead=False, meminit=False)
        with self.env.begin(write=False) as txn:
            self.num_samples = int(txn.get(b'num-samples').decode())

        self.filtered_indices = []
        with self.env.begin(write=False) as txn:
            for idx in range(1, self.num_samples + 1):
                label = txn.get(f'label-{idx:09d}'.encode())
                if label:
                    l_str = label.decode('utf-8').strip()
                    if l_str not in EXCLUDE_TOKENS and 0 < len(l_str) <= max_label_len:
                        self.filtered_indices.append(idx)
        
        self.transform = get_transforms(imgH, imgW, augment)

    def __len__(self): return len(self.filtered_indices)

    def __getitem__(self, idx):
        real_idx = self.filtered_indices[idx]
        with self.env.begin(write=False) as txn:
            label = txn.get(f'label-{real_idx:09d}'.encode()).decode('utf-8')
            imgbuf = txn.get(f'image-{real_idx:09d}'.encode())
        image = Image.open(six.BytesIO(imgbuf)).convert('RGB')
        return self.transform(image), encode_label(label, self.max_label_len), label

class GNHKJsonDataset(Dataset):
    def __init__(self, data_dir, max_label_len=25, imgH=32, imgW=100, augment=False):
        self.max_label_len = max_label_len
        self.samples = []
        files = sorted([f for f in os.listdir(data_dir) if f.endswith('.json')])
        
        for jf in files:
            img_p = os.path.join(data_dir, jf.replace('.json', '.jpg'))
            if not os.path.exists(img_p): continue
            
            with open(os.path.join(data_dir, jf), 'r') as f:
                data = json.load(f)
                words = data if isinstance(data, list) else [data]
                for w in words:
                    txt = w.get('text', '').strip()
                    if txt and txt not in EXCLUDE_TOKENS and len(txt) <= max_label_len:
                        if w.get('type', 'H') == 'H':
                            self.samples.append((img_p, w.get('polygon'), txt))
        
        self.transform = get_transforms(imgH, imgW, augment)

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        path, poly, text = self.samples[idx]
        image = Image.open(path).convert('RGB')
        crop = crop_word_polygon(image, poly)
        if crop is None: crop = Image.new('RGB', (100, 32), (255, 255, 255))
        return self.transform(crop), encode_label(text, self.max_label_len), text

# ── Dataloader Factory ───────────────────────────────────────────────────────
def collate_fn(batch):
    imgs, labels, texts = zip(*batch)
    return torch.stack(imgs), torch.stack(labels), list(texts)

def get_dataloaders(root_dir, batch_size=32, imgH=32, imgW=100, max_label_len=25, num_workers=4, gnhk_train_dir=None):
    train_sets = []
    
    # Try LMDB
    lmdb_train = os.path.join(root_dir, 'train')
    if os.path.exists(os.path.join(lmdb_train, 'data.mdb')):
        train_sets.append(LmdbDataset(lmdb_train, max_label_len, imgH, imgW, augment=True))
    
    # Try Raw GNHK
    if gnhk_train_dir and os.path.exists(gnhk_train_dir):
        train_sets.append(GNHKJsonDataset(gnhk_train_dir, max_label_len, imgH, imgW, augment=True))

    if not train_sets:
        raise RuntimeError("No valid training sources found.")

    train_ds = ConcatDataset(train_sets) if len(train_sets) > 1 else train_sets[0]
    
    # Validation Logic
    val_path = os.path.join(root_dir, 'valid')
    if os.path.exists(os.path.join(val_path, 'data.mdb')):
        val_ds = LmdbDataset(val_path, max_label_len, imgH, imgW, augment=False)
    else:
        print("⚠️ Warning: Validation LMDB missing. Model will validate on training subset.")
        val_ds = train_sets[0] # Fallback

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, collate_fn=collate_fn, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_fn, pin_memory=True)
    
    return train_loader, val_loader