# # import os
# # import six
# # import lmdb
# # import torch
# # import numpy as np
# # from PIL import Image
# # from torch.utils.data import Dataset, DataLoader
# # import torchvision.transforms as transforms

# # EXCLUDE_TOKENS = {'%math%', '%SC%', '%NA%', '%sp%', '%ignore%'}

# # CHARS = ' !"#$%&\'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~'

# # GO_IDX  = 0
# # EOS_IDX = 1
# # PAD_IDX = 2
# # UNK_IDX = 3

# # CHAR_TO_IDX = {c: i + 4 for i, c in enumerate(CHARS)}
# # IDX_TO_CHAR = {v: k for k, v in CHAR_TO_IDX.items()}
# # IDX_TO_CHAR.update({GO_IDX: '<GO>', EOS_IDX: '<EOS>', PAD_IDX: '<PAD>', UNK_IDX: '<UNK>'})

# # NUM_CLASSES = len(CHARS) + 4

# # def encode_label(text, max_len):
# #     tokens = [GO_IDX]
# #     for c in text[:max_len]:
# #         tokens.append(CHAR_TO_IDX.get(c, UNK_IDX))
# #     tokens.append(EOS_IDX)
# #     while len(tokens) < max_len + 2:
# #         tokens.append(PAD_IDX)
# #     return torch.tensor(tokens[:max_len + 2], dtype=torch.long)

# # def decode_prediction(indices):
# #     chars = []
# #     for idx in indices:
# #         if idx == EOS_IDX:
# #             break
# #         if idx in IDX_TO_CHAR and idx not in (GO_IDX, PAD_IDX):
# #             chars.append(IDX_TO_CHAR[idx])
# #     return ''.join(chars)

# # class LmdbDataset(Dataset):
# #     def __init__(self, root, max_label_len=25, imgH=32, imgW=100, augment=False):
# #         self.root = root
# #         self.max_label_len = max_label_len
# #         self.env = lmdb.open(root, max_readers=32, readonly=True, lock=False, readahead=False, meminit=False)
# #         if not self.env:
# #             raise RuntimeError(f'Cannot open LMDB at {root}')
# #         with self.env.begin(write=False) as txn:
# #             self.num_samples = int(txn.get(b'num-samples').decode())
# #         self.filtered_index_list = []
# #         with self.env.begin(write=False) as txn:
# #             for idx in range(1, self.num_samples + 1):
# #                 label_key = f'label-{idx:09d}'.encode()
# #                 label = txn.get(label_key)
# #                 if label is None:
# #                     continue
# #                 label = label.decode('utf-8')
# #                 if label.strip() in EXCLUDE_TOKENS or not label.strip() or len(label) > max_label_len:
# #                     continue
# #                 self.filtered_index_list.append(idx)
# #         print(f'[LmdbDataset] {root}: {len(self.filtered_index_list)} valid samples')
# #         ops = []
# #         if augment:
# #             ops += [transforms.RandomAffine(degrees=3, translate=(0.02, 0.02), scale=(0.95, 1.05)),
# #                     transforms.ColorJitter(brightness=0.3, contrast=0.3)]
# #         ops += [transforms.Grayscale(num_output_channels=1), transforms.Resize((imgH, imgW)),
# #                 transforms.ToTensor(), transforms.Normalize(mean=[0.5], std=[0.5])]
# #         self.transform = transforms.Compose(ops)

# #     def __len__(self):
# #         return len(self.filtered_index_list)

# #     def __getitem__(self, idx):
# #         real_idx = self.filtered_index_list[idx]
# #         with self.env.begin(write=False) as txn:
# #             label = txn.get(f'label-{real_idx:09d}'.encode()).decode('utf-8')
# #             imgbuf = txn.get(f'image-{real_idx:09d}'.encode())
# #         buf = six.BytesIO()
# #         buf.write(imgbuf)
# #         buf.seek(0)
# #         image = Image.open(buf).convert('RGB')
# #         image = self.transform(image)
# #         return image, encode_label(label, self.max_label_len), label

# # def collate_fn(batch):
# #     images, labels, raw_texts = zip(*batch)
# #     return torch.stack(images, 0), torch.stack(labels, 0), list(raw_texts)

# # def get_dataloaders(root_dir, batch_size=32, imgH=32, imgW=100, max_label_len=25, num_workers=4):
# #     train_ds = LmdbDataset(os.path.join(root_dir, 'train'), max_label_len=max_label_len, imgH=imgH, imgW=imgW, augment=True)
# #     val_ds   = LmdbDataset(os.path.join(root_dir, 'valid'), max_label_len=max_label_len, imgH=imgH, imgW=imgW, augment=False)
# #     train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, collate_fn=collate_fn, pin_memory=True, drop_last=True)
# #     val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_fn, pin_memory=True)
# #     return train_loader, val_loader
# import os
# import json
# import torch
# import lmdb
# import six
# from PIL import Image
# from torch.utils.data import Dataset, DataLoader
# import torchvision.transforms as transforms

# # 1. UPDATED ALPHABET: Synchronized with standard GNHK and SOTA experiments
# # Note: Ensure this matches the string used during your 80% validation run!
# # CHARS = '0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~ '
# # CHARS = ' !"#$%&\'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~'
# # Special tokens
# CHARS = '0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~ '

# # 2. REDUCED SPECIAL TOKENS (Many 80% models use only 2 tokens: Blank and EOS)
# # This shift of -2 positions is likely what will fix the $f$f pattern
# GO_IDX  = 0
# EOS_IDX = 1
# PAD_IDX = 1  # Often PAD and EOS are the same index in these architectures
# UNK_IDX = 0  # Often UNK and GO/Blank are the same

# # 3. UPDATED MAPPING (Starting at 2 instead of 4)
# CHAR_TO_IDX = {c: i + 2 for i, c in enumerate(CHARS)}
# IDX_TO_CHAR = {v: k for k, v in CHAR_TO_IDX.items()}
# IDX_TO_CHAR.update({0: '<BLK>', 1: '<EOS>'}) # BLK stands for Blank/GO

# NUM_CLASSES = len(CHARS) + 2
# def encode_label(text, max_len):
#     tokens = [GO_IDX]
#     for c in text[:max_len]:
#         tokens.append(CHAR_TO_IDX.get(c, UNK_IDX))
#     tokens.append(EOS_IDX)
#     while len(tokens) < max_len + 2:
#         tokens.append(PAD_IDX)
#     return torch.tensor(tokens[:max_len + 2], dtype=torch.long)

# def decode_prediction(indices):
#     chars = []
#     for idx in indices:
#         if isinstance(idx, torch.Tensor):
#             idx = idx.item()
#         if idx == EOS_IDX:
#             break
#         if idx in IDX_TO_CHAR and idx not in (GO_IDX, PAD_IDX):
#             chars.append(IDX_TO_CHAR[idx])
#     return ''.join(chars)

# # 2. ADDED: Raw JSON/JPG Dataset Loader (To bypass LMDB errors)
# class RawDataset(Dataset):
#     def __init__(self, root_dir, max_label_len=25, imgH=32, imgW=100, augment=False):
#         self.root_dir = root_dir
#         self.max_label_len = max_label_len
#         self.samples = []
        
#         # Look for JSON labels in the directory
#         for file in os.listdir(root_dir):
#             if file.endswith('.json'):
#                 with open(os.path.join(root_dir, file), 'r') as f:
#                     data = json.load(f)
#                     # Support GNHK format
#                     text = data.get('text', '') or data.get('gt_text', '')
#                     img_path = os.path.join(root_dir, file.replace('.json', '.jpg'))
                    
#                     if text and os.path.exists(img_path):
#                         self.samples.append((img_path, text))
        
#         print(f'[RawDataset] Found {len(self.samples)} valid JSON/JPG pairs.')

#         ops = []
#         if augment:
#             ops += [transforms.RandomAffine(degrees=3, translate=(0.02, 0.02), scale=(0.95, 1.05)),
#                     transforms.ColorJitter(brightness=0.3, contrast=0.3)]
#         ops += [transforms.Grayscale(num_output_channels=1), transforms.Resize((imgH, imgW)),
#                 transforms.ToTensor(), transforms.Normalize(mean=[0.5], std=[0.5])]
#         self.transform = transforms.Compose(ops)

#     def __len__(self):
#         return len(self.samples)

#     def __getitem__(self, idx):
#         img_path, label = self.samples[idx]
#         image = Image.open(img_path).convert('RGB')
#         image = self.transform(image)
#         return image, encode_label(label, self.max_label_len), label

# # Keep your original LmdbDataset for large-scale training
# class LmdbDataset(Dataset):
#     def __init__(self, root, max_label_len=25, imgH=32, imgW=100, augment=False):
#         self.root = root
#         self.max_label_len = max_label_len
#         self.env = lmdb.open(root, max_readers=32, readonly=True, lock=False, readahead=False, meminit=False)
#         with self.env.begin(write=False) as txn:
#             self.num_samples = int(txn.get(b'num-samples').decode())
        
#         self.filtered_index_list = []
#         with self.env.begin(write=False) as txn:
#             for idx in range(1, self.num_samples + 1):
#                 label = txn.get(f'label-{idx:09d}'.encode())
#                 if label:
#                     self.filtered_index_list.append(idx)
        
#         print(f'[LmdbDataset] Loaded {len(self.filtered_index_list)} samples.')
        
#         ops = [transforms.Grayscale(num_output_channels=1), transforms.Resize((imgH, imgW)),
#                 transforms.ToTensor(), transforms.Normalize(mean=[0.5], std=[0.5])]
#         self.transform = transforms.Compose(ops)

#     def __len__(self):
#         return len(self.filtered_index_list)

#     def __getitem__(self, idx):
#         real_idx = self.filtered_index_list[idx]
#         with self.env.begin(write=False) as txn:
#             label = txn.get(f'label-{real_idx:09d}'.encode()).decode('utf-8')
#             imgbuf = txn.get(f'image-{real_idx:09d}'.encode())
#         buf = six.BytesIO(imgbuf)
#         image = Image.open(buf).convert('RGB')
#         return self.transform(image), encode_label(label, self.max_label_len), label

# def collate_fn(batch):
#     images, labels, raw_texts = zip(*batch)
#     return torch.stack(images, 0), torch.stack(labels, 0), list(raw_texts)

# # 3. UPDATED: Logic to choose between LMDB or Raw files automatically
# def get_dataloaders(root_dir, batch_size=32, imgH=32, imgW=100, max_label_len=25, num_workers=4):
#     # Check if 'train' folder exists and contains LMDB or raw files
#     train_path = os.path.join(root_dir, 'train')
    
#     if os.path.exists(os.path.join(train_path, 'data.mdb')):
#         print("--- Using LMDB Backend ---")
#         train_ds = LmdbDataset(train_path, max_label_len=max_label_len, imgH=imgH, imgW=imgW, augment=True)
#         val_ds   = LmdbDataset(os.path.join(root_dir, 'valid'), max_label_len=max_label_len, imgH=imgH, imgW=imgW)
#     else:
#         print("--- Using Raw File Backend ---")
#         train_ds = RawDataset(train_path, max_label_len=max_label_len, imgH=imgH, imgW=imgW, augment=True)
#         val_ds   = RawDataset(os.path.join(root_dir, 'test'), max_label_len=max_label_len, imgH=imgH, imgW=imgW)
    
#     train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, collate_fn=collate_fn)
#     val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_fn)
#     return train_loader, val_loader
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

# ── Excluded tokens for OCR cleaning ──────────────────────────────────────────
EXCLUDE_TOKENS = {'%math%', '%SC%', '%NA%', '%sp%', '%ignore%'}

# ── Vocabulary and Index Mapping ─────────────────────────────────────────────
# Synchronized with CrossEntropy(ignore_index=2)
CHARS = ' !"#$%&\'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~'
GO_IDX  = 0
EOS_IDX = 1
PAD_IDX = 2
UNK_IDX = 3

CHAR_TO_IDX = {c: i + 4 for i, c in enumerate(CHARS)}
IDX_TO_CHAR = {v: k for k, v in CHAR_TO_IDX.items()}
IDX_TO_CHAR.update({GO_IDX: '<GO>', EOS_IDX: '<EOS>', PAD_IDX: '<PAD>', UNK_IDX: '<UNK>'})

NUM_CLASSES = len(CHARS) + 4 

# ── Utility Functions ────────────────────────────────────────────────────────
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
    """Corrects perspective using GNHK polygon coordinates."""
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

# ── Augmentation Pipelines ───────────────────────────────────────────────────
def get_transforms(imgH, imgW, augment=False):
    if augment:
        return transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((imgH, imgW)),
            transforms.RandomAffine(degrees=5, translate=(0.03, 0.03), scale=(0.9, 1.1), shear=5),
            transforms.ColorJitter(brightness=0.4, contrast=0.4),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((imgH, imgW)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

# ── Dataset Classes ──────────────────────────────────────────────────────────
class LmdbDataset(Dataset):
    def __init__(self, root_dir, max_label_len=25, imgH=32, imgW=100, augment=False):
        self.root = root_dir
        self.max_label_len = max_label_len
        
        if not os.path.exists(os.path.join(root_dir, 'data.mdb')):
            raise FileNotFoundError(f"LMDB database not found at {root_dir}")
            
        self.env = lmdb.open(root_dir, max_readers=32, readonly=True, lock=False, readahead=False, meminit=False)
        with self.env.begin(write=False) as txn:
            self.num_samples = int(txn.get(b'num-samples').decode())

        self.filtered_index_list = []
        with self.env.begin(write=False) as txn:
            for idx in range(1, self.num_samples + 1):
                label = txn.get(f'label-{idx:09d}'.encode())
                if label:
                    label_str = label.decode('utf-8')
                    if label_str.strip() not in EXCLUDE_TOKENS and len(label_str) <= max_label_len:
                        self.filtered_index_list.append(idx)

        self.transform = get_transforms(imgH, imgW, augment)

    def __len__(self):
        return len(self.filtered_index_list)

    def __getitem__(self, idx):
        real_idx = self.filtered_index_list[idx]
        with self.env.begin(write=False) as txn:
            label = txn.get(f'label-{real_idx:09d}'.encode()).decode('utf-8')
            imgbuf = txn.get(f'image-{real_idx:09d}'.encode())
        
        buf = six.BytesIO(imgbuf)
        image = Image.open(buf).convert('RGB')
        return self.transform(image), encode_label(label, self.max_label_len), label

class GNHKJsonDataset(Dataset):
    def __init__(self, root_dir, max_label_len=25, imgH=32, imgW=100, augment=False):
        self.max_label_len = max_label_len
        self.samples = []
        
        if not os.path.exists(root_dir):
            raise FileNotFoundError(f"GNHK directory not found: {root_dir}")

        json_files = sorted([f for f in os.listdir(root_dir) if f.endswith('.json')])
        
        for jf in json_files:
            json_path = os.path.join(root_dir, jf)
            img_path = os.path.join(root_dir, jf.replace('.json', '.jpg'))
            if not os.path.exists(img_path): continue
            
            with open(json_path, 'r') as f:
                data = json.load(f)
            
            # GNHK can be a single dict or a list of word dicts
            words = data if isinstance(data, list) else [data]
            for word in words:
                text = word.get('text', '').strip()
                if text and text not in EXCLUDE_TOKENS and len(text) <= max_label_len:
                    self.samples.append((img_path, word.get('polygon'), text))
                        
        self.transform = get_transforms(imgH, imgW, augment)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, polygon, text = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        crop = crop_word_polygon(image, polygon)
        if crop is None: 
            crop = Image.new('RGB', (100, 32), (255, 255, 255))
        return self.transform(crop), encode_label(text, self.max_label_len), text

# ── Data Loading Logic ───────────────────────────────────────────────────────
def collate_fn(batch):
    images, labels, texts = zip(*batch)
    return torch.stack(images), torch.stack(labels), list(texts)

def get_dataloaders(root_dir, batch_size=32, imgH=32, imgW=100, max_label_len=25, num_workers=4):
    """
    Assumes root_dir contains 'train' and 'valid' subfolders for LMDB.
    """
    train_path = os.path.join(root_dir, 'train')
    val_path = os.path.join(root_dir, 'valid')
    
    train_ds = LmdbDataset(train_path, max_label_len, imgH, imgW, augment=True)
    val_ds = LmdbDataset(val_path, max_label_len, imgH, imgW, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, 
                              num_workers=num_workers, collate_fn=collate_fn, pin_memory=True)
    
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, 
                            num_workers=num_workers, collate_fn=collate_fn, pin_memory=True)
    
    return train_loader, val_loader