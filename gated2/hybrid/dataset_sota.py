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

# ── Excluded tokens ───────────────────────────────────────────────────────────
EXCLUDE_TOKENS = {'%math%', '%SC%', '%NA%', '%sp%', '%ignore%'}

# ── Character vocabulary (lowercase only for better generalization) ────────────
# Using lowercase reduces vocabulary from 95 → 69 chars
# This means fewer parameters and faster convergence on small datasets
CHARS = ' !"#$%&\'()*+,-./0123456789:;<=>?@abcdefghijklmnopqrstuvwxyz[\\]^_`{|}~'

GO_IDX  = 0
EOS_IDX = 1
PAD_IDX = 2
UNK_IDX = 3

CHAR_TO_IDX = {c: i + 4 for i, c in enumerate(CHARS)}
IDX_TO_CHAR = {v: k for k, v in CHAR_TO_IDX.items()}
IDX_TO_CHAR.update({GO_IDX: '<GO>', EOS_IDX: '<EOS>',
                    PAD_IDX: '<PAD>', UNK_IDX: '<UNK>'})

NUM_CLASSES = len(CHARS) + 4


def normalize_text(text):
    """Lowercase normalize — reduces vocab, improves generalization."""
    return text.lower().strip()


def encode_label(text, max_len):
    text = normalize_text(text)
    tokens = [GO_IDX]
    for c in text[:max_len]:
        tokens.append(CHAR_TO_IDX.get(c, UNK_IDX))
    tokens.append(EOS_IDX)
    while len(tokens) < max_len + 2:
        tokens.append(PAD_IDX)
    return torch.tensor(tokens[:max_len + 2], dtype=torch.long)


def decode_prediction(indices):
    chars = []
    for idx in indices:
        if idx == EOS_IDX:
            break
        if idx in IDX_TO_CHAR and idx not in (GO_IDX, PAD_IDX):
            chars.append(IDX_TO_CHAR[idx])
    return ''.join(chars)


# ─────────────────────────────────────────────────────────────────────────────
# AUGMENTATION
# ─────────────────────────────────────────────────────────────────────────────
def get_train_transforms(imgH, imgW):
    """Strong augmentation for handwriting — proven to improve accuracy."""
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((imgH, imgW)),
        # Geometric augmentations
        transforms.RandomAffine(
            degrees=5,
            translate=(0.03, 0.03),
            scale=(0.9, 1.1),
            shear=5,
        ),
        transforms.RandomPerspective(distortion_scale=0.1, p=0.3),
        # Photometric augmentations
        transforms.ColorJitter(brightness=0.4, contrast=0.4),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
        # Normalize
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
        # Random erasing simulates ink gaps in handwriting
        transforms.RandomErasing(p=0.1, scale=(0.01, 0.05)),
    ])


def get_val_transforms(imgH, imgW):
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((imgH, imgW)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])


# ─────────────────────────────────────────────────────────────────────────────
# DATASET 1: LMDB
# ─────────────────────────────────────────────────────────────────────────────
class LmdbDataset(Dataset):
    def __init__(self, root, max_label_len=25, imgH=32, imgW=100, augment=False):
        self.root          = root
        self.max_label_len = max_label_len
        self.env = lmdb.open(root, max_readers=32, readonly=True,
                              lock=False, readahead=False, meminit=False)
        if not self.env:
            raise RuntimeError(f'Cannot open LMDB at {root}')

        with self.env.begin(write=False) as txn:
            self.num_samples = int(txn.get(b'num-samples').decode())

        self.filtered_index_list = []
        with self.env.begin(write=False) as txn:
            for idx in range(1, self.num_samples + 1):
                label_key = f'label-{idx:09d}'.encode()
                label = txn.get(label_key)
                if label is None:
                    continue
                label = label.decode('utf-8')
                if label.strip() in EXCLUDE_TOKENS:
                    continue
                if not label.strip():
                    continue
                if len(label) > max_label_len:
                    continue
                self.filtered_index_list.append(idx)

        print(f'[LmdbDataset] {root}: {len(self.filtered_index_list)} samples')
        self.transform = get_train_transforms(imgH, imgW) if augment \
                         else get_val_transforms(imgH, imgW)

    def __len__(self):
        return len(self.filtered_index_list)

    def __getitem__(self, idx):
        real_idx = self.filtered_index_list[idx]
        with self.env.begin(write=False) as txn:
            label  = txn.get(f'label-{real_idx:09d}'.encode()).decode('utf-8')
            imgbuf = txn.get(f'image-{real_idx:09d}'.encode())
        buf = six.BytesIO()
        buf.write(imgbuf)
        buf.seek(0)
        image   = Image.open(buf).convert('RGB')
        image   = self.transform(image)
        encoded = encode_label(label, self.max_label_len)
        return image, encoded, normalize_text(label)


# ─────────────────────────────────────────────────────────────────────────────
# DATASET 2: GNHK JSON + Images (real handwriting)
# ─────────────────────────────────────────────────────────────────────────────
def crop_word_polygon(image, polygon):
    """Perspective crop — properly straightens skewed handwritten words."""
    img_cv = np.array(image)
    pts = np.array([
        [polygon['x0'], polygon['y0']],
        [polygon['x1'], polygon['y1']],
        [polygon['x2'], polygon['y2']],
        [polygon['x3'], polygon['y3']],
    ], dtype=np.float32)
    pts[:, 0] = np.clip(pts[:, 0], 0, image.width - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, image.height - 1)
    width  = int(max(np.linalg.norm(pts[0]-pts[1]), np.linalg.norm(pts[3]-pts[2])))
    height = int(max(np.linalg.norm(pts[0]-pts[3]), np.linalg.norm(pts[1]-pts[2])))
    if width < 2 or height < 2:
        return None
    dst  = np.array([[0,0],[width-1,0],[width-1,height-1],[0,height-1]], dtype=np.float32)
    M    = cv2.getPerspectiveTransform(pts, dst)
    warp = cv2.warpPerspective(img_cv, M, (width, height), flags=cv2.INTER_LINEAR)
    return Image.fromarray(warp)


class GNHKJsonDataset(Dataset):
    """
    Reads full GNHK page images + JSON annotations.
    Crops word regions using perspective transform.
    Only uses type='H' (handwritten) words.
    """
    def __init__(self, data_dir, max_label_len=25, imgH=32, imgW=100, augment=False):
        self.max_label_len = max_label_len
        self.samples       = []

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
                text    = word.get('text', '').strip()
                polygon = word.get('polygon', {})
                wtype   = word.get('type', 'H')
                if text in EXCLUDE_TOKENS or not text:
                    continue
                if len(text) > max_label_len:
                    continue
                if wtype != 'H':
                    continue
                self.samples.append((img_path, polygon, text))

        print(f'[GNHKJsonDataset] {data_dir}: {len(self.samples)} samples')
        self.transform = get_train_transforms(imgH, imgW) if augment \
                         else get_val_transforms(imgH, imgW)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, polygon, text = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        crop  = crop_word_polygon(image, polygon)
        if crop is None or crop.width < 2 or crop.height < 2:
            crop = Image.new('RGB', (32, 100), (255, 255, 255))
        image   = self.transform(crop)
        encoded = encode_label(text, self.max_label_len)
        return image, encoded, normalize_text(text)


# ─────────────────────────────────────────────────────────────────────────────
def collate_fn(batch):
    images, labels, texts = zip(*batch)
    return torch.stack(images), torch.stack(labels), list(texts)


def get_dataloaders(root_dir, batch_size=32, imgH=32, imgW=100,
                    max_label_len=25, num_workers=4,
                    gnhk_train_dir=None):
    """
    Combines LMDB + GNHK JSON training data for maximum coverage.
    gnhk_train_dir: path to gnhk_dataset/train_data/train (optional)
    """
    train_ds = LmdbDataset(os.path.join(root_dir, 'train'),
                            max_label_len=max_label_len,
                            imgH=imgH, imgW=imgW, augment=True)

    # ✨ Combine with real GNHK handwriting if available
    if gnhk_train_dir and os.path.exists(gnhk_train_dir):
        json_ds = GNHKJsonDataset(gnhk_train_dir,
                                   max_label_len=max_label_len,
                                   imgH=imgH, imgW=imgW, augment=True)
        train_ds = ConcatDataset([train_ds, json_ds])
        print(f'[Combined] Total training samples: {len(train_ds)}')

    val_ds = LmdbDataset(os.path.join(root_dir, 'valid'),
                          max_label_len=max_label_len,
                          imgH=imgH, imgW=imgW, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers, collate_fn=collate_fn,
                               pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                               num_workers=num_workers, collate_fn=collate_fn,
                               pin_memory=True)
    return train_loader, val_loader
