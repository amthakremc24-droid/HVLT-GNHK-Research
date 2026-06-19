# # import lmdb
# # import io
# # import torch
# # import numpy as np
# # from torch.utils.data import Dataset
# # from PIL import Image, ImageFilter
# # import torchvision.transforms as transforms
# # import torchvision.transforms.functional as TF
# # import random
# # import math


# # # ─────────────────────────────────────────────
# # # Augmentation Pipeline (camera-captured aware)
# # # ─────────────────────────────────────────────

# # class ElasticDistortion:
# #     """
# #     Simulates pen-stroke elastic deformation in handwriting.
# #     Uses a random displacement grid.
# #     """
# #     def __init__(self, alpha=30, sigma=4, p=0.4):
# #         self.alpha = alpha
# #         self.sigma = sigma
# #         self.p = p

# #     def __call__(self, img):
# #         if random.random() > self.p:
# #             return img

# #         img_np = np.array(img, dtype=np.float32)
# #         h, w = img_np.shape[:2]

# #         # Random displacement fields
# #         dx = np.random.randn(h, w) * self.alpha
# #         dy = np.random.randn(h, w) * self.alpha

# #         # Smooth them
# #         from scipy.ndimage import gaussian_filter
# #         dx = gaussian_filter(dx, sigma=self.sigma)
# #         dy = gaussian_filter(dy, sigma=self.sigma)

# #         # Create meshgrid and displace
# #         x, y = np.meshgrid(np.arange(w), np.arange(h))
# #         map_x = np.clip(x + dx, 0, w - 1).astype(np.float32)
# #         map_y = np.clip(y + dy, 0, h - 1).astype(np.float32)

# #         import cv2
# #         distorted = cv2.remap(img_np, map_x, map_y,
# #                                interpolation=cv2.INTER_LINEAR,
# #                                borderMode=cv2.BORDER_REFLECT)
# #         return Image.fromarray(distorted.astype(np.uint8))


# # class RandomInkNoise:
# #     """
# #     Simulates ink bleed, smudge, and camera noise common in GNHK images.
# #     """
# #     def __init__(self, p=0.3):
# #         self.p = p

# #     def __call__(self, img):
# #         if random.random() > self.p:
# #             return img

# #         noise_type = random.choice(['gaussian', 'blur', 'sharpen'])
# #         if noise_type == 'gaussian':
# #             img_np = np.array(img, dtype=np.float32)
# #             noise = np.random.normal(0, random.uniform(3, 10), img_np.shape)
# #             img_np = np.clip(img_np + noise, 0, 255).astype(np.uint8)
# #             return Image.fromarray(img_np)
# #         elif noise_type == 'blur':
# #             radius = random.uniform(0.3, 1.2)
# #             return img.filter(ImageFilter.GaussianBlur(radius=radius))
# #         else:
# #             return img.filter(ImageFilter.SHARPEN)


# # class HandwritingAugment:
# #     """
# #     Full augmentation pipeline tailored for camera-captured handwriting.
# #     Covers: geometry, lighting, ink effects, perspective.
# #     """
# #     def __init__(self, is_train=True):
# #         self.is_train = is_train

# #     def __call__(self, img):
# #         if not self.is_train:
# #             return img

# #         # 1. Random perspective (simulates camera angle)
# #         if random.random() < 0.3:
# #             img = TF.perspective(
# #                 img,
# #                 startpoints=self._random_quad(img.size),
# #                 endpoints=self._rect_quad(img.size),
# #                 interpolation=TF.InterpolationMode.BILINEAR
# #             )

# #         # 2. Random affine (tilt, stretch)
# #         if random.random() < 0.5:
# #             angle = random.uniform(-8, 8)
# #             shear = random.uniform(-5, 5)
# #             scale = random.uniform(0.85, 1.15)
# #             img = TF.affine(img, angle=angle, translate=(0, 0),
# #                             scale=scale, shear=shear,
# #                             interpolation=TF.InterpolationMode.BILINEAR)

# #         # 3. Random brightness / contrast (lighting variation)
# #         if random.random() < 0.5:
# #             img = TF.adjust_brightness(img, random.uniform(0.6, 1.4))
# #         if random.random() < 0.4:
# #             img = TF.adjust_contrast(img, random.uniform(0.7, 1.3))

# #         # 4. Random horizontal dilation (simulate stretched writing)
# #         if random.random() < 0.2:
# #             w, h = img.size
# #             new_w = int(w * random.uniform(0.8, 1.2))
# #             img = img.resize((new_w, h), Image.BILINEAR)

# #         # 5. Ink noise
# #         img = RandomInkNoise(p=0.3)(img)

# #         return img

# #     def _random_quad(self, size):
# #         w, h = size
# #         jitter = int(min(w, h) * 0.07)
# #         return [
# #             [random.randint(0, jitter),       random.randint(0, jitter)],
# #             [random.randint(w-jitter, w),      random.randint(0, jitter)],
# #             [random.randint(w-jitter, w),      random.randint(h-jitter, h)],
# #             [random.randint(0, jitter),        random.randint(h-jitter, h)],
# #         ]

# #     def _rect_quad(self, size):
# #         w, h = size
# #         return [[0, 0], [w, 0], [w, h], [0, h]]


# # # ─────────────────────────────────────────────
# # # Dataset
# # # ─────────────────────────────────────────────

# # class GNHKDataset(Dataset):
# #     """
# #     LMDB-backed GNHK dataset with full augmentation pipeline.
# #     Supports both training (with augmentation) and validation modes.
# #     """

# #     def __init__(self, root_dir, labels_file, char_to_id,
# #                  max_label_len=32, img_h=32, img_w=128, is_train=True):

# #         self.root_dir   = root_dir
# #         self.char_to_id = char_to_id
# #         self.max_label_len = max_label_len
# #         self.is_train   = is_train

# #         self.env = lmdb.open(
# #             root_dir,
# #             readonly=True,
# #             lock=False,
# #             readahead=False,
# #             meminit=False
# #         )

# #         with self.env.begin(write=False) as txn:
# #             self.n_samples = int(txn.get('num-samples'.encode()).decode())

# #         # Base transforms (applied to all splits)
# #         base_transforms = [
# #             transforms.Grayscale(num_output_channels=1),
# #             transforms.Resize((img_h, img_w)),
# #             transforms.ToTensor(),
# #             transforms.Normalize(mean=[0.5], std=[0.5])
# #         ]

# #         if is_train:
# #             self.augment = HandwritingAugment(is_train=True)
# #         else:
# #             self.augment = HandwritingAugment(is_train=False)

# #         self.to_tensor = transforms.Compose(base_transforms)

# #         print(f"[Dataset] {'Train' if is_train else 'Val'} | "
# #               f"{self.n_samples} LMDB samples from {root_dir}")

# #     def __len__(self):
# #         return self.n_samples

# #     def __getitem__(self, idx):
# #         idx += 1  # LMDB is 1-indexed

# #         with self.env.begin(write=False) as txn:
# #             label_key = f'label-{idx:09d}'.encode()
# #             img_key   = f'image-{idx:09d}'.encode()
# #             label     = txn.get(label_key).decode()
# #             img_buf   = txn.get(img_key)

# #         # Load image
# #         image = Image.open(io.BytesIO(img_buf)).convert("RGB")

# #         # Apply augmentation BEFORE resize (works on PIL)
# #         image = self.augment(image)

# #         # Convert to tensor
# #         image = self.to_tensor(image)

# #         # Encode label
# #         tokens = [self.char_to_id.get(c, 0) for c in label]
# #         length = min(len(tokens), self.max_label_len)
# #         tokens = tokens[:length]

# #         pad_id = self.char_to_id["<PAD>"]
# #         tokens += [pad_id] * (self.max_label_len - length)

# #         return image, torch.tensor(tokens, dtype=torch.long), \
# #                torch.tensor(length, dtype=torch.long)


# # # ─────────────────────────────────────────────
# # # Curriculum Sampler
# # # ─────────────────────────────────────────────

# # class CurriculumSampler(torch.utils.data.Sampler):
# #     """
# #     Curriculum learning sampler.
# #     Phase 1 (0-40% of training): short words first (len <= 5)
# #     Phase 2 (40-70%): medium words (len <= 10)
# #     Phase 3 (70-100%): all words randomly

# #     Pass current_iter and total_iter to update() each iteration.
# #     """
# #     def __init__(self, dataset, total_iter):
# #         self.dataset    = dataset
# #         self.total_iter = total_iter
# #         self.current_iter = 0
# #         self._build_length_index()

# #     def _build_length_index(self):
# #         self.short_idx  = []
# #         self.medium_idx = []
# #         self.all_idx    = list(range(len(self.dataset)))

# #         with self.dataset.env.begin(write=False) as txn:
# #             for i in range(1, self.dataset.n_samples + 1):
# #                 label_key = f'label-{i:09d}'.encode()
# #                 label     = txn.get(label_key).decode()
# #                 length    = len(label)
# #                 if length <= 5:
# #                     self.short_idx.append(i - 1)
# #                 if length <= 10:
# #                     self.medium_idx.append(i - 1)

# #         print(f"[Curriculum] Short (≤5): {len(self.short_idx)} | "
# #               f"Medium (≤10): {len(self.medium_idx)} | "
# #               f"All: {len(self.all_idx)}")

# #     def update(self, current_iter):
# #         self.current_iter = current_iter

# #     def __iter__(self):
# #         ratio = self.current_iter / max(self.total_iter, 1)

# #         if ratio < 0.4:
# #             pool = self.short_idx if self.short_idx else self.all_idx
# #         elif ratio < 0.7:
# #             pool = self.medium_idx if self.medium_idx else self.all_idx
# #         else:
# #             pool = self.all_idx

# #         indices = pool.copy()
# #         random.shuffle(indices)
# #         return iter(indices)

# #     def __len__(self):
# #         return len(self.all_idx)


# # # ─────────────────────────────────────────────
# # # Vocabulary Builder
# # # ─────────────────────────────────────────────

# # def build_char_vocab(lmdb_path):
# #     """
# #     Build character vocabulary directly from LMDB labels.
# #     Always includes <PAD>, <SOS>, <EOS> special tokens.
# #     """
# #     env = lmdb.open(
# #         lmdb_path,
# #         readonly=True,
# #         lock=False,
# #         readahead=False,
# #         meminit=False
# #     )

# #     chars = set()
# #     with env.begin(write=False) as txn:
# #         n_samples = int(txn.get('num-samples'.encode()).decode())
# #         for i in range(1, n_samples + 1):
# #             label_key = f'label-{i:09d}'.encode()
# #             label = txn.get(label_key).decode()
# #             chars.update(label)

# #     env.close()

# #     special_tokens = ["<PAD>", "<SOS>", "<EOS>"]
# #     all_tokens     = special_tokens + sorted(list(chars))

# #     char_to_id = {ch: idx for idx, ch in enumerate(all_tokens)}
# #     id_to_char = {idx: ch  for ch, idx in char_to_id.items()}

# #     print(f"[Vocab] {len(char_to_id)} tokens "
# #           f"({len(chars)} chars + 3 special)")
# #     return char_to_id, id_to_char
# import lmdb
# import io
# import torch
# import numpy as np
# from torch.utils.data import Dataset
# from PIL import Image, ImageFilter
# import torchvision.transforms as transforms
# import torchvision.transforms.functional as TF
# import random
# import math


# # ─────────────────────────────────────────────
# # Augmentation Pipeline (camera-captured aware)
# # ─────────────────────────────────────────────

# class ElasticDistortion:
#     """
#     Simulates pen-stroke elastic deformation in handwriting.
#     Uses a random displacement grid.
#     """
#     def __init__(self, alpha=30, sigma=4, p=0.4):
#         self.alpha = alpha
#         self.sigma = sigma
#         self.p = p

#     def __call__(self, img):
#         if random.random() > self.p:
#             return img

#         img_np = np.array(img, dtype=np.float32)
#         h, w = img_np.shape[:2]

#         dx = np.random.randn(h, w) * self.alpha
#         dy = np.random.randn(h, w) * self.alpha

#         from scipy.ndimage import gaussian_filter
#         dx = gaussian_filter(dx, sigma=self.sigma)
#         dy = gaussian_filter(dy, sigma=self.sigma)

#         x, y = np.meshgrid(np.arange(w), np.arange(h))
#         map_x = np.clip(x + dx, 0, w - 1).astype(np.float32)
#         map_y = np.clip(y + dy, 0, h - 1).astype(np.float32)

#         import cv2
#         distorted = cv2.remap(img_np, map_x, map_y,
#                                interpolation=cv2.INTER_LINEAR,
#                                borderMode=cv2.BORDER_REFLECT)
#         return Image.fromarray(distorted.astype(np.uint8))


# class RandomInkNoise:
#     """
#     Simulates ink bleed, smudge, and camera noise common in GNHK images.
#     """
#     def __init__(self, p=0.3):
#         self.p = p

#     def __call__(self, img):
#         if random.random() > self.p:
#             return img

#         noise_type = random.choice(['gaussian', 'blur', 'sharpen'])
#         if noise_type == 'gaussian':
#             img_np = np.array(img, dtype=np.float32)
#             noise = np.random.normal(0, random.uniform(3, 10), img_np.shape)
#             img_np = np.clip(img_np + noise, 0, 255).astype(np.uint8)
#             return Image.fromarray(img_np)
#         elif noise_type == 'blur':
#             radius = random.uniform(0.3, 1.2)
#             return img.filter(ImageFilter.GaussianBlur(radius=radius))
#         else:
#             return img.filter(ImageFilter.SHARPEN)


# class HandwritingAugment:
#     """
#     Full augmentation pipeline tailored for camera-captured handwriting.
#     Covers: geometry, lighting, ink effects, perspective.
#     """
#     def __init__(self, is_train=True):
#         self.is_train = is_train

#     def __call__(self, img):
#         if not self.is_train:
#             return img

#         # 1. Random perspective (simulates camera angle)
#         if random.random() < 0.3:
#             img = TF.perspective(
#                 img,
#                 startpoints=self._random_quad(img.size),
#                 endpoints=self._rect_quad(img.size),
#                 interpolation=TF.InterpolationMode.BILINEAR
#             )

#         # 2. Random affine (tilt, stretch)
#         if random.random() < 0.5:
#             angle = random.uniform(-8, 8)
#             shear = random.uniform(-5, 5)
#             scale = random.uniform(0.85, 1.15)
#             img = TF.affine(img, angle=angle, translate=(0, 0),
#                             scale=scale, shear=shear,
#                             interpolation=TF.InterpolationMode.BILINEAR)

#         # 3. Random brightness / contrast
#         if random.random() < 0.5:
#             img = TF.adjust_brightness(img, random.uniform(0.6, 1.4))
#         if random.random() < 0.4:
#             img = TF.adjust_contrast(img, random.uniform(0.7, 1.3))

#         # 4. Random horizontal dilation
#         if random.random() < 0.2:
#             w, h = img.size
#             new_w = int(w * random.uniform(0.8, 1.2))
#             img = img.resize((new_w, h), Image.BILINEAR)

#         # 5. Ink noise
#         img = RandomInkNoise(p=0.3)(img)

#         return img

#     def _random_quad(self, size):
#         w, h = size
#         jitter = int(min(w, h) * 0.07)
#         return [
#             [random.randint(0, jitter),       random.randint(0, jitter)],
#             [random.randint(w-jitter, w),      random.randint(0, jitter)],
#             [random.randint(w-jitter, w),      random.randint(h-jitter, h)],
#             [random.randint(0, jitter),        random.randint(h-jitter, h)],
#         ]

#     def _rect_quad(self, size):
#         w, h = size
#         return [[0, 0], [w, 0], [w, h], [0, h]]


# # ─────────────────────────────────────────────
# # Dataset
# # ─────────────────────────────────────────────

# class GNHKDataset(Dataset):
#     """
#     LMDB-backed GNHK dataset with full augmentation pipeline.
#     """

#     def __init__(self, root_dir, labels_file, char_to_id,
#                  max_label_len=32, img_h=32, img_w=128, is_train=True):

#         self.root_dir      = root_dir
#         self.char_to_id    = char_to_id
#         self.max_label_len = max_label_len
#         self.is_train      = is_train

#         self.env = lmdb.open(
#             root_dir,
#             readonly=True,
#             lock=False,
#             readahead=False,
#             meminit=False
#         )

#         with self.env.begin(write=False) as txn:
#             self.n_samples = int(txn.get('num-samples'.encode()).decode())

#         base_transforms = [
#             transforms.Grayscale(num_output_channels=1),
#             transforms.Resize((img_h, img_w)),
#             transforms.ToTensor(),
#             transforms.Normalize(mean=[0.5], std=[0.5])
#         ]

#         self.augment   = HandwritingAugment(is_train=is_train)
#         self.to_tensor = transforms.Compose(base_transforms)

#         print(f"[Dataset] {'Train' if is_train else 'Val'} | "
#               f"{self.n_samples} LMDB samples from {root_dir}")

#     def __len__(self):
#         return self.n_samples

#     def __getitem__(self, idx):
#         idx += 1  # LMDB is 1-indexed

#         with self.env.begin(write=False) as txn:
#             label_key = f'label-{idx:09d}'.encode()
#             img_key   = f'image-{idx:09d}'.encode()
#             label     = txn.get(label_key).decode()
#             img_buf   = txn.get(img_key)

#         image = Image.open(io.BytesIO(img_buf)).convert("RGB")
#         image = self.augment(image)
#         image = self.to_tensor(image)

#         tokens = [self.char_to_id.get(c, 0) for c in label]
#         length = min(len(tokens), self.max_label_len)
#         tokens = tokens[:length]

#         pad_id = self.char_to_id["<PAD>"]
#         tokens += [pad_id] * (self.max_label_len - length)

#         return (image,
#                 torch.tensor(tokens, dtype=torch.long),
#                 torch.tensor(length, dtype=torch.long))


# # ─────────────────────────────────────────────
# # Curriculum Sampler
# # ─────────────────────────────────────────────

# class CurriculumSampler(torch.utils.data.Sampler):
#     """
#     Phase 1 (0-40%): short words (len <= 5)
#     Phase 2 (40-70%): medium words (len <= 10)
#     Phase 3 (70-100%): all words
#     """
#     def __init__(self, dataset, total_iter):
#         self.dataset      = dataset
#         self.total_iter   = total_iter
#         self.current_iter = 0
#         self._build_length_index()

#     def _build_length_index(self):
#         self.short_idx  = []
#         self.medium_idx = []
#         self.all_idx    = list(range(len(self.dataset)))

#         with self.dataset.env.begin(write=False) as txn:
#             for i in range(1, self.dataset.n_samples + 1):
#                 label_key = f'label-{i:09d}'.encode()
#                 label     = txn.get(label_key).decode()
#                 length    = len(label)
#                 if length <= 5:
#                     self.short_idx.append(i - 1)
#                 if length <= 10:
#                     self.medium_idx.append(i - 1)

#         print(f"[Curriculum] Short (≤5): {len(self.short_idx)} | "
#               f"Medium (≤10): {len(self.medium_idx)} | "
#               f"All: {len(self.all_idx)}")

#     def update(self, current_iter):
#         self.current_iter = current_iter

#     def __iter__(self):
#         ratio = self.current_iter / max(self.total_iter, 1)

#         if ratio < 0.4:
#             pool = self.short_idx if self.short_idx else self.all_idx
#         elif ratio < 0.7:
#             pool = self.medium_idx if self.medium_idx else self.all_idx
#         else:
#             pool = self.all_idx

#         indices = pool.copy()
#         random.shuffle(indices)
#         return iter(indices)

#     def __len__(self):
#         return len(self.all_idx)


# # ─────────────────────────────────────────────
# # Vocabulary Builder
# # ─────────────────────────────────────────────

# def build_char_vocab(lmdb_path):
#     """
#     Build character vocabulary directly from LMDB labels.
#     Always includes <PAD>, <SOS>, <EOS> special tokens.
#     """
#     env = lmdb.open(
#         lmdb_path,
#         readonly=True,
#         lock=False,
#         readahead=False,
#         meminit=False
#     )

#     chars = set()
#     with env.begin(write=False) as txn:
#         n_samples = int(txn.get('num-samples'.encode()).decode())
#         for i in range(1, n_samples + 1):
#             label_key = f'label-{i:09d}'.encode()
#             label     = txn.get(label_key).decode()
#             chars.update(label)

#     env.close()

#     special_tokens = ["<PAD>", "<SOS>", "<EOS>"]
#     all_tokens     = special_tokens + sorted(list(chars))

#     char_to_id = {ch: idx for idx, ch in enumerate(all_tokens)}
#     id_to_char = {idx: ch  for ch, idx in char_to_id.items()}

#     print(f"[Vocab] {len(char_to_id)} tokens "
#           f"({len(chars)} chars + 3 special)")
#     return char_to_id, id_to_char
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

# ── Full case vocabulary (99 classes — matches your best 82.61% checkpoint) ───
CHARS = ' !"#$%&\'()*+,-./0123456789:;<=>?@' \
        'ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`' \
        'abcdefghijklmnopqrstuvwxyz{|}~'

GO_IDX  = 0
EOS_IDX = 1
PAD_IDX = 2
UNK_IDX = 3

CHAR_TO_IDX = {c: i + 4 for i, c in enumerate(CHARS)}
IDX_TO_CHAR = {v: k for k, v in CHAR_TO_IDX.items()}
IDX_TO_CHAR.update({GO_IDX: '<GO>', EOS_IDX: '<EOS>',
                    PAD_IDX: '<PAD>', UNK_IDX: '<UNK>'})

NUM_CLASSES = len(CHARS) + 4
print(f"[Vocab] CHARS: {len(CHARS)}  NUM_CLASSES: {NUM_CLASSES}")


def encode_label(text, max_len):
    """Encode text to integer sequence. Keeps original case."""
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
# TRANSFORMS
# ─────────────────────────────────────────────────────────────────────────────
def get_train_transforms(imgH, imgW):
    """Strong augmentation proven to help handwriting recognition."""
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((imgH, imgW)),
        transforms.RandomAffine(
            degrees=5,
            translate=(0.03, 0.03),
            scale=(0.9, 1.1),
            shear=5,
        ),
        transforms.RandomPerspective(distortion_scale=0.1, p=0.3),
        transforms.ColorJitter(brightness=0.4, contrast=0.4),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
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
                label = label.decode('utf-8').strip()
                if label in EXCLUDE_TOKENS or not label:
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
            label  = txn.get(f'label-{real_idx:09d}'.encode()).decode('utf-8').strip()
            imgbuf = txn.get(f'image-{real_idx:09d}'.encode())
        buf = six.BytesIO()
        buf.write(imgbuf)
        buf.seek(0)
        image   = Image.open(buf).convert('RGB')
        image   = self.transform(image)
        encoded = encode_label(label, self.max_label_len)
        return image, encoded, label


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
    pts[:, 0] = np.clip(pts[:, 0], 0, image.width  - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, image.height - 1)
    width  = int(max(np.linalg.norm(pts[0]-pts[1]),
                     np.linalg.norm(pts[3]-pts[2])))
    height = int(max(np.linalg.norm(pts[0]-pts[3]),
                     np.linalg.norm(pts[1]-pts[2])))
    if width < 2 or height < 2:
        return None
    dst  = np.array([[0,0],[width-1,0],[width-1,height-1],[0,height-1]],
                     dtype=np.float32)
    M    = cv2.getPerspectiveTransform(pts, dst)
    warp = cv2.warpPerspective(img_cv, M, (width, height),
                                flags=cv2.INTER_LINEAR)
    return Image.fromarray(warp)


class GNHKJsonDataset(Dataset):
    """
    Real GNHK handwriting images + JSON annotations.
    Uses perspective transform to crop words properly.
    Only type='H' (handwritten) words.
    """
    def __init__(self, data_dir, max_label_len=25, imgH=32, imgW=100,
                 augment=False):
        self.max_label_len = max_label_len
        self.samples       = []

        json_files = sorted([f for f in os.listdir(data_dir)
                              if f.endswith('.json')])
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
            crop = Image.new('RGB', (100, 32), (255, 255, 255))
        image   = self.transform(crop)
        encoded = encode_label(text, self.max_label_len)
        return image, encoded, text


# ─────────────────────────────────────────────────────────────────────────────
def collate_fn(batch):
    images, labels, texts = zip(*batch)
    return torch.stack(images), torch.stack(labels), list(texts)


def get_dataloaders(root_dir, batch_size=32, imgH=32, imgW=100,
                    max_label_len=25, num_workers=4,
                    gnhk_train_dir=None):
    """
    Combines LMDB + real GNHK JSON data for maximum coverage.
    """
    train_lmdb = LmdbDataset(os.path.join(root_dir, 'train'),
                              max_label_len=max_label_len,
                              imgH=imgH, imgW=imgW, augment=True)

    # Combine with real GNHK handwriting if available
    if gnhk_train_dir and os.path.exists(gnhk_train_dir):
        json_ds  = GNHKJsonDataset(gnhk_train_dir,
                                    max_label_len=max_label_len,
                                    imgH=imgH, imgW=imgW, augment=True)
        train_ds = ConcatDataset([train_lmdb, json_ds])
        print(f'[Combined] Total training samples: {len(train_ds)}')
    else:
        train_ds = train_lmdb
        print(f'[LMDB only] Training samples: {len(train_ds)}')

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