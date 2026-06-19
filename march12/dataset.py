# # # # import lmdb
# # # # import io
# # # # from PIL import Image
# # # # import torch
# # # # from torch.utils.data import Dataset
# # # # import torchvision.transforms as transforms


# # # # class GNHKDataset(Dataset):
# # # #     def __init__(self, root, augment=False):
# # # #         self.env = lmdb.open(
# # # #             root, max_readers=32, readonly=True,
# # # #             lock=False, readahead=False, meminit=False
# # # #         )
# # # #         with self.env.begin(write=False) as txn:
# # # #             self.nSamples = int(txn.get('num-samples'.encode()))

# # # #         aug_transforms = [
# # # #             transforms.RandomRotation(degrees=5, fill=255),
# # # #             transforms.RandomAffine(degrees=0, translate=(0.02, 0.02), fill=255),
# # # #             transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.1),
# # # #             transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
# # # #         ]

# # # #         base_transforms = [
# # # #             transforms.Grayscale(num_output_channels=3),
# # # #             transforms.Resize((128, 512)),
# # # #             transforms.ToTensor(),
# # # #             transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
# # # #         ]

# # # #         if augment:
# # # #             self.transform = transforms.Compose(aug_transforms + base_transforms)
# # # #         else:
# # # #             self.transform = transforms.Compose(base_transforms)

# # # #     def __len__(self):
# # # #         return self.nSamples

# # # #     def __getitem__(self, index):
# # # #         index += 1
# # # #         with self.env.begin(write=False) as txn:
# # # #             img_key = 'image-%09d' % index
# # # #             imgbuf = txn.get(img_key.encode())
# # # #             buf = io.BytesIO(imgbuf)
# # # #             img = Image.open(buf).convert('RGB')

# # # #             label_key = 'label-%09d' % index
# # # #             label = txn.get(label_key.encode()).decode('utf-8')

# # # #         img = self.transform(img)
# # # #         return img, label

# # # import os
# # # import lmdb
# # # import io
# # # from PIL import Image, ImageOps
# # # import torch
# # # from torch.utils.data import Dataset
# # # import torchvision.transforms as T

# # # class GNHKDataset(Dataset):
# # #     def __init__(self, root, is_training=True):
# # #         self.env = lmdb.open(root, max_readers=32, readonly=True, lock=False, readahead=False, meminit=False)
# # #         with self.env.begin(write=False) as txn:
# # #             self.nSamples = int(txn.get('num-samples'.encode()))

# # #         self.is_training = is_training
        
# # #         # --- CAMERA CAPTURE AUGMENTATION PIPELINE ---
# # #         if self.is_training:
# # #             self.transform = T.Compose([
# # #                 T.Grayscale(num_output_channels=3),
# # #                 # 1. Perspective/Tilt (Crucial for camera shots)
# # #                 T.RandomPerspective(distortion_scale=0.2, p=0.4),
# # #                 # 2. Rotation (Handling slanted paper)
# # #                 T.RandomRotation(degrees=3),
# # #                 # 3. Lighting/Shadows
# # #                 T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
# # #                 T.Resize((128, 512)),
# # #                 # 4. Motion Blur/Smoothing (Simulating shaky hands)
# # #                 T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.3),
# # #                 T.ToTensor(),
# # #                 # 5. Normalization
# # #                 T.Normalize((0.5,), (0.5,))
# # #             ])
# # #         else:
# # #             # Validation: Keep it standard
# # #             self.transform = T.Compose([
# # #                 T.Grayscale(num_output_channels=3),
# # #                 T.Resize((128, 512)),
# # #                 T.ToTensor(),
# # #                 T.Normalize((0.5,), (0.5,))
# # #             ])

# # #     def __len__(self):
# # #         return self.nSamples

# # #     def __getitem__(self, index):
# # #         index += 1 
# # #         with self.env.begin(write=False) as txn:
# # #             img_key = 'image-%09d' % index
# # #             imgbuf = txn.get(img_key.encode())
# # #             buf = io.BytesIO(imgbuf)
# # #             img = Image.open(buf).convert('RGB')
            
# # #             label_key = 'label-%09d' % index
# # #             label = txn.get(label_key.encode()).decode('utf-8')

# # #         if self.transform:
# # #             img = self.transform(img)
# # #         return img, label
# # """
# # dataset.py — Combined LMDB + JSON/image dataset for HVLT training.
# # Supports LMDB format (existing gnhk_lmdb) + raw JSON+image (gnhk_dataset).
# # Both are combined into a single ConcatDataset to feed the data-hungry Transformer.
# # """

# # import os, io, six, json, lmdb, random
# # import numpy as np
# # import torch
# # from torch.utils.data import Dataset, DataLoader, ConcatDataset, random_split
# # from PIL import Image, ImageFilter
# # import torchvision.transforms as T
# # import torchvision.transforms.functional as TF

# # # ─────────────────────────────────────────────
# # # Vocabulary
# # # ─────────────────────────────────────────────
# # EXCLUDE_TOKENS = {'%math%', '%SC%', '%NA%', '%sp%', '%ignore%'}
# # CHARS = (' !"#$%&\'()*+,-./0123456789:;<=>?@'
# #          'ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`'
# #          'abcdefghijklmnopqrstuvwxyz{|}~')

# # GO_IDX  = 0
# # EOS_IDX = 1
# # PAD_IDX = 2
# # UNK_IDX = 3
# # CHAR_TO_IDX = {c: i + 4 for i, c in enumerate(CHARS)}
# # IDX_TO_CHAR = {v: k for k, v in CHAR_TO_IDX.items()}
# # IDX_TO_CHAR.update({GO_IDX:'<GO>', EOS_IDX:'<EOS>',
# #                     PAD_IDX:'<PAD>', UNK_IDX:'<UNK>'})
# # NUM_CLASSES = len(CHARS) + 4   # 99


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
# #         if idx not in (GO_IDX, PAD_IDX, UNK_IDX) and idx in IDX_TO_CHAR:
# #             chars.append(IDX_TO_CHAR[idx])
# #     return ''.join(chars)


# # # ─────────────────────────────────────────────
# # # Augmentation (camera-capture aware)
# # # ─────────────────────────────────────────────
# # class GNHKAugment:
# #     def __init__(self, enabled=True):
# #         self.enabled = enabled

# #     def __call__(self, img):
# #         if not self.enabled:
# #             return img
# #         # Perspective (camera angle)
# #         if random.random() < 0.35:
# #             img = TF.perspective(img,
# #                 startpoints=self._jitter(img.size, 0.06),
# #                 endpoints=self._rect(img.size),
# #                 interpolation=TF.InterpolationMode.BILINEAR, fill=255)
# #         # Affine (tilt/slant)
# #         if random.random() < 0.5:
# #             img = TF.affine(img,
# #                 angle=random.uniform(-10,10), translate=(0,0),
# #                 scale=random.uniform(0.85,1.15), shear=random.uniform(-8,8),
# #                 interpolation=TF.InterpolationMode.BILINEAR, fill=255)
# #         # Lighting
# #         if random.random() < 0.5:
# #             img = TF.adjust_brightness(img, random.uniform(0.55, 1.45))
# #         if random.random() < 0.4:
# #             img = TF.adjust_contrast(img, random.uniform(0.6, 1.4))
# #         if random.random() < 0.3:
# #             img = TF.adjust_gamma(img, random.uniform(0.7, 1.3))
# #         # Blur/sharpen
# #         if random.random() < 0.25:
# #             img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.3,1.2)))
# #         if random.random() < 0.15:
# #             img = img.filter(ImageFilter.SHARPEN)
# #         return img

# #     def _rect(self, size):
# #         w, h = size
# #         return [[0,0],[w,0],[w,h],[0,h]]

# #     def _jitter(self, size, frac):
# #         w, h = size
# #         j = int(min(w, h) * frac)
# #         return [[random.randint(0,j),     random.randint(0,j)],
# #                 [random.randint(w-j,w),   random.randint(0,j)],
# #                 [random.randint(w-j,w),   random.randint(h-j,h)],
# #                 [random.randint(0,j),     random.randint(h-j,h)]]


# # def make_transform(imgH, imgW):
# #     return T.Compose([
# #         T.Grayscale(num_output_channels=3),
# #         T.Resize((imgH, imgW)),
# #         T.ToTensor(),
# #         T.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])
# #     ])


# # # ─────────────────────────────────────────────
# # # LMDB Dataset
# # # ─────────────────────────────────────────────
# # class LmdbDataset(Dataset):
# #     def __init__(self, root, max_label_len=25, imgH=128, imgW=512, augment=False):
# #         self.max_label_len = max_label_len
# #         self.augment_fn    = GNHKAugment(enabled=augment)
# #         self.transform     = make_transform(imgH, imgW)

# #         self.env = lmdb.open(root, max_readers=32, readonly=True,
# #                              lock=False, readahead=False, meminit=False)
# #         with self.env.begin(write=False) as txn:
# #             self.num_samples = int(txn.get(b'num-samples').decode())

# #         self.index_list = []
# #         with self.env.begin(write=False) as txn:
# #             for idx in range(1, self.num_samples + 1):
# #                 label = txn.get(f'label-{idx:09d}'.encode())
# #                 if label is None:
# #                     continue
# #                 label = label.decode('utf-8').strip()
# #                 if label in EXCLUDE_TOKENS or not label or len(label) > max_label_len:
# #                     continue
# #                 self.index_list.append(idx)
# #         print(f'[LMDB] {root}: {len(self.index_list)} samples')

# #     def __len__(self):
# #         return len(self.index_list)

# #     def __getitem__(self, idx):
# #         real = self.index_list[idx]
# #         with self.env.begin(write=False) as txn:
# #             label  = txn.get(f'label-{real:09d}'.encode()).decode('utf-8').strip()
# #             imgbuf = txn.get(f'image-{real:09d}'.encode())
# #         buf = six.BytesIO(); buf.write(imgbuf); buf.seek(0)
# #         image = Image.open(buf).convert('RGB')
# #         image = self.augment_fn(image)
# #         image = self.transform(image)
# #         return image, encode_label(label, self.max_label_len), label


# # # ─────────────────────────────────────────────
# # # JSON + Image Dataset
# # # ─────────────────────────────────────────────
# # class GNHKJsonDataset(Dataset):
# #     """
# #     Reads raw GNHK JSON annotations + crops words using polygon coords.
# #     Structure: data_dir/ contains .jpg and matching .json files.
# #     """
# #     def __init__(self, data_dir, max_label_len=25,
# #                  imgH=128, imgW=512, augment=False):
# #         self.max_label_len = max_label_len
# #         self.augment_fn    = GNHKAugment(enabled=augment)
# #         self.transform     = make_transform(imgH, imgW)
# #         self.samples       = []
# #         self._load(data_dir)
# #         print(f'[JSON] {data_dir}: {len(self.samples)} samples')

# #     def _load(self, data_dir):
# #         IMG_EXTS = {'.jpg','.jpeg','.png','.bmp','.tiff'}
# #         for fname in sorted(os.listdir(data_dir)):
# #             if os.path.splitext(fname)[1].lower() not in IMG_EXTS:
# #                 continue
# #             img_path  = os.path.join(data_dir, fname)
# #             json_path = os.path.splitext(img_path)[0] + '.json'
# #             if not os.path.exists(json_path):
# #                 continue
# #             try:
# #                 with open(json_path) as f:
# #                     anns = json.load(f)
# #             except Exception:
# #                 continue
# #             if not isinstance(anns, list):
# #                 anns = [anns]
# #             for ann in anns:
# #                 label = ann.get('text','').strip()
# #                 poly  = ann.get('polygon', {})
# #                 if ann.get('type','H') != 'H':
# #                     continue
# #                 if (not label or label in EXCLUDE_TOKENS
# #                         or len(label) > self.max_label_len):
# #                     continue
# #                 if not all(k in poly for k in
# #                            ['x0','y0','x1','y1','x2','y2','x3','y3']):
# #                     continue
# #                 self.samples.append((img_path, label, poly))

# #     def _crop(self, image, poly):
# #         import cv2
# #         img_np  = np.array(image)
# #         pts_src = np.float32([[poly['x0'],poly['y0']],[poly['x1'],poly['y1']],
# #                                [poly['x2'],poly['y2']],[poly['x3'],poly['y3']]])
# #         W = max(int(max(np.linalg.norm(pts_src[1]-pts_src[0]),
# #                         np.linalg.norm(pts_src[2]-pts_src[3]))), 1)
# #         H = max(int(max(np.linalg.norm(pts_src[3]-pts_src[0]),
# #                         np.linalg.norm(pts_src[2]-pts_src[1]))), 1)
# #         pts_dst = np.float32([[0,0],[W,0],[W,H],[0,H]])
# #         M = cv2.getPerspectiveTransform(pts_src, pts_dst)
# #         return Image.fromarray(
# #             cv2.warpPerspective(img_np, M, (W,H),
# #                                 flags=cv2.INTER_LINEAR,
# #                                 borderMode=cv2.BORDER_REPLICATE))

# #     def __len__(self):
# #         return len(self.samples)

# #     def __getitem__(self, idx):
# #         img_path, label, poly = self.samples[idx]
# #         try:
# #             image = Image.open(img_path).convert('RGB')
# #             image = self._crop(image, poly)
# #         except Exception:
# #             image = Image.new('RGB', (512,128), color=255)
# #         image = self.augment_fn(image)
# #         image = self.transform(image)
# #         return image, encode_label(label, self.max_label_len), label


# # # ─────────────────────────────────────────────
# # # Collate
# # # ─────────────────────────────────────────────
# # def collate_fn(batch):
# #     images, labels, texts = zip(*batch)
# #     return torch.stack(images,0), torch.stack(labels,0), list(texts)


# # # ─────────────────────────────────────────────
# # # Combined DataLoader builder
# # # ─────────────────────────────────────────────
# # def get_dataloaders(lmdb_dir=None, json_dir=None,
# #                     batch_size=32, imgH=128, imgW=512,
# #                     max_label_len=25, num_workers=4, val_split=0.1):
# #     """
# #     lmdb_dir : root folder with 'train' and 'valid' LMDB subfolders
# #     json_dir : folder of raw GNHK JSON+image files
# #     Both can be provided simultaneously — datasets are concatenated.
# #     """
# #     train_sets, val_sets = [], []

# #     if lmdb_dir and os.path.exists(lmdb_dir):
# #         for sub in ['train']:
# #             p = os.path.join(lmdb_dir, sub)
# #             if os.path.exists(p):
# #                 train_sets.append(LmdbDataset(p, max_label_len, imgH, imgW, augment=True))
# #         for sub in ['valid', 'val']:
# #             p = os.path.join(lmdb_dir, sub)
# #             if os.path.exists(p):
# #                 val_sets.append(LmdbDataset(p, max_label_len, imgH, imgW, augment=False))
# #                 break

# #     if json_dir and os.path.exists(json_dir):
# #         full = GNHKJsonDataset(json_dir, max_label_len, imgH, imgW, augment=True)
# #         n_v  = int(len(full) * val_split)
# #         n_t  = len(full) - n_v
# #         jt, jv = random_split(full, [n_t, n_v],
# #                               generator=torch.Generator().manual_seed(42))
# #         train_sets.append(jt)
# #         val_sets.append(jv)

# #     if not train_sets:
# #         raise ValueError('Provide --lmdb_dir and/or --json_dir')

# #     train_ds = ConcatDataset(train_sets) if len(train_sets) > 1 else train_sets[0]
# #     val_ds   = ConcatDataset(val_sets)   if len(val_sets)   > 1 else val_sets[0]

# #     print(f'[Data] Train: {len(train_ds):,}  Val: {len(val_ds):,}')

# #     train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
# #                               num_workers=num_workers, collate_fn=collate_fn,
# #                               pin_memory=True, drop_last=True)
# #     val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
# #                               num_workers=num_workers, collate_fn=collate_fn,
# #                               pin_memory=True)
# #     return train_loader, val_loader
# import os, io, six, json, lmdb, random
# import numpy as np
# import torch
# from torch.utils.data import Dataset, DataLoader, ConcatDataset, random_split
# from PIL import Image, ImageFilter
# import torchvision.transforms as T
# import torchvision.transforms.functional as TF

# # ─────────────────────────────────────────────
# # Vocabulary (Unchanged)
# # ─────────────────────────────────────────────
# EXCLUDE_TOKENS = {'%math%', '%SC%', '%NA%', '%sp%', '%ignore%'}
# CHARS = (' !"#$%&\'()*+,-./0123456789:;<=>?@'
#          'ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`'
#          'abcdefghijklmnopqrstuvwxyz{|}~')

# GO_IDX  = 0
# EOS_IDX = 1
# PAD_IDX = 2
# UNK_IDX = 3
# CHAR_TO_IDX = {c: i + 4 for i, c in enumerate(CHARS)}
# IDX_TO_CHAR = {v: k for k, v in CHAR_TO_IDX.items()}
# IDX_TO_CHAR.update({GO_IDX:'<GO>', EOS_IDX:'<EOS>',
#                     PAD_IDX:'<PAD>', UNK_IDX:'<UNK>'})
# NUM_CLASSES = len(CHARS) + 4   # 99

# # ─────────────────────────────────────────────
# # Encoding / Decoding (Unchanged)
# # ─────────────────────────────────────────────
# def encode_label(text, max_len):
#     tokens = [GO_IDX]
#     for c in text[:max_len]:
#         tokens.append(CHAR_TO_IDX.get(c, UNK_IDX))
#     tokens.append(EOS_IDX)
#     while len(tokens) < max_len + 2:
#         tokens.append(PAD_IDX)
#     return torch.tensor(tokens[:max_len + 2], dtype=torch.long)

# # ─────────────────────────────────────────────
# # NEW: Enhanced Augmentation (Accuracy Booster)
# # ─────────────────────────────────────────────
# class GNHKAugment:
#     def __init__(self, enabled=True):
#         self.enabled = enabled

#     def __call__(self, img):
#         if not self.enabled:
#             return img
        
#         # 1. Perspective (Handling camera angles - Increased frequency)
#         if random.random() < 0.45:
#             img = TF.perspective(img,
#                 startpoints=self._jitter(img.size, 0.08), # Slightly more jitter for messy shots
#                 endpoints=self._rect(img.size),
#                 interpolation=TF.InterpolationMode.BILINEAR, fill=255)
        
#         # 2. Affine (Handling slanted paper/handwriting)
#         if random.random() < 0.5:
#             img = TF.affine(img,
#                 angle=random.uniform(-8, 8), 
#                 translate=(0.02, 0.02),
#                 scale=random.uniform(0.9, 1.1), 
#                 shear=random.uniform(-6, 6),
#                 interpolation=TF.InterpolationMode.BILINEAR, fill=255)
        
#         # 3. Camera Lighting & Shadows (CRITICAL for camera shots)
#         if random.random() < 0.6:
#             # Randomly adjust brightness, contrast, AND saturation
#             img = TF.adjust_brightness(img, random.uniform(0.7, 1.3))
#             img = TF.adjust_contrast(img, random.uniform(0.8, 1.2))
#             if random.random() < 0.3:
#                 img = TF.adjust_saturation(img, random.uniform(0.5, 1.5))
        
#         # 4. Focus/Sharpness (Helps with shaky-hand camera blur)
#         if random.random() < 0.3:
#             # Alternates between mild blur and extra sharpening
#             if random.random() > 0.5:
#                 img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.1, 0.8)))
#             else:
#                 img = img.filter(ImageFilter.SHARPEN)
                
#         return img

#     def _rect(self, size):
#         w, h = size
#         return [[0,0],[w,0],[w,h],[0,h]]

#     def _jitter(self, size, frac):
#         w, h = size
#         j = int(min(w, h) * frac)
#         return [[random.randint(0,j),     random.randint(0,j)],
#                 [random.randint(w-j,w),   random.randint(0,j)],
#                 [random.randint(w-j,w),   random.randint(h-j,h)],
#                 [random.randint(0,j),     random.randint(h-j,h)]]

# # UPDATED: Higher resolution default for 86% CAR target
# def make_transform(imgH=160, imgW=640):
#     return T.Compose([
#         T.Grayscale(num_output_channels=3),
#         T.Resize((imgH, imgW)),
#         T.ToTensor(),
#         T.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])
#     ])

# # ─────────────────────────────────────────────
# # LMDB & JSON Classes (Updated with 160x640 defaults)
# # ─────────────────────────────────────────────
# class LmdbDataset(Dataset):
#     def __init__(self, root, max_label_len=25, imgH=160, imgW=640, augment=False):
#         self.max_label_len = max_label_len
#         self.augment_fn    = GNHKAugment(enabled=augment)
#         self.transform     = make_transform(imgH, imgW)

#         self.env = lmdb.open(root, max_readers=32, readonly=True,
#                              lock=False, readahead=False, meminit=False)
#         with self.env.begin(write=False) as txn:
#             self.num_samples = int(txn.get(b'num-samples').decode())

#         # Filtering logic (Unchanged)
#         self.index_list = []
#         with self.env.begin(write=False) as txn:
#             for idx in range(1, self.num_samples + 1):
#                 label = txn.get(f'label-{idx:09d}'.encode())
#                 if label is None: continue
#                 label = label.decode('utf-8').strip()
#                 if label in EXCLUDE_TOKENS or not label or len(label) > max_label_len:
#                     continue
#                 self.index_list.append(idx)

#     def __len__(self):
#         return len(self.index_list)

#     def __getitem__(self, idx):
#         real = self.index_list[idx]
#         with self.env.begin(write=False) as txn:
#             label  = txn.get(f'label-{real:09d}'.encode()).decode('utf-8').strip()
#             imgbuf = txn.get(f'image-{real:09d}'.encode())
#         buf = six.BytesIO(); buf.write(imgbuf); buf.seek(0)
#         image = Image.open(buf).convert('RGB')
#         image = self.augment_fn(image) # Applies camera-aware logic
#         image = self.transform(image) # Resizes to 160x640
#         return image, encode_label(label, self.max_label_len), label

# # ... (GNHKJsonDataset remains similar, just update default imgH/imgW to 160/640)

# # ─────────────────────────────────────────────
# # Final Loader Builder
# # ─────────────────────────────────────────────
# def get_dataloaders(lmdb_dir=None, json_dir=None,
#                     batch_size=32, imgH=160, imgW=640,
#                     max_label_len=25, num_workers=4, val_split=0.1):
    
#     train_sets, val_sets = [], []

#     if lmdb_dir and os.path.exists(lmdb_dir):
#         # Training set gets augmentation
#         p_train = os.path.join(lmdb_dir, 'train')
#         if os.path.exists(p_train):
#             train_sets.append(LmdbDataset(p_train, max_label_len, imgH, imgW, augment=True))
        
#         # Validation set stays clean
#         p_val = os.path.join(lmdb_dir, 'valid')
#         if os.path.exists(p_val):
#             val_sets.append(LmdbDataset(p_val, max_label_len, imgH, imgW, augment=False))

#     # Concat logic (Unchanged)
#     train_ds = ConcatDataset(train_sets) if len(train_sets) > 1 else train_sets[0]
#     val_ds   = ConcatDataset(val_sets)   if len(val_sets)   > 1 else val_sets[0]

#     train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
#                               num_workers=num_workers, collate_fn=collate_fn,
#                               pin_memory=True, drop_last=True)
#     val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
#                               num_workers=num_workers, collate_fn=collate_fn,
#                               pin_memory=True)
#     return train_loader, val_loader
import os, io, six, json, lmdb, random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset, random_split
from PIL import Image, ImageFilter
import torchvision.transforms as T
import torchvision.transforms.functional as TF

# ─────────────────────────────────────────────
# 1. Vocabulary & Tokenization
# ─────────────────────────────────────────────
EXCLUDE_TOKENS = {'%math%', '%SC%', '%NA%', '%sp%', '%ignore%'}
CHARS = (' !"#$%&\'()*+,-./0123456789:;<=>?@'
         'ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`'
         'abcdefghijklmnopqrstuvwxyz{|}~')

# Special tokens for Transformer Architecture
GO_IDX  = 0
EOS_IDX = 1
PAD_IDX = 2
UNK_IDX = 3
CHAR_TO_IDX = {c: i + 4 for i, c in enumerate(CHARS)}
IDX_TO_CHAR = {v: k for k, v in CHAR_TO_IDX.items()}
IDX_TO_CHAR.update({GO_IDX:'<GO>', EOS_IDX:'<EOS>', 
                    PAD_IDX:'<PAD>', UNK_IDX:'<UNK>'})
NUM_CLASSES = len(CHARS) + 4  # Total: 98

def encode_label(text, max_len):
    tokens = [GO_IDX]
    for c in text[:max_len]:
        tokens.append(CHAR_TO_IDX.get(c, UNK_IDX))
    tokens.append(EOS_IDX)
    # Pad to maintain consistent tensor shapes for batching
    while len(tokens) < max_len + 2:
        tokens.append(PAD_IDX)
    return torch.tensor(tokens[:max_len + 2], dtype=torch.long)

def decode_prediction(indices):
    chars = []
    for idx in indices:
        if idx == EOS_IDX: break
        if idx not in (GO_IDX, PAD_IDX, UNK_IDX) and idx in IDX_TO_CHAR:
            chars.append(IDX_TO_CHAR[idx])
    return ''.join(chars)

# ─────────────────────────────────────────────
# 2. Advanced Camera-Capture Augmentation
# ─────────────────────────────────────────────
class GNHKAugment:
    def __init__(self, enabled=True):
        self.enabled = enabled

    def __call__(self, img):
        if not self.enabled: return img
        
        # Simulates camera tilt/perspective
        if random.random() < 0.4:
            img = TF.perspective(img, 
                startpoints=self._jitter(img.size, 0.07), 
                endpoints=self._rect(img.size), 
                interpolation=TF.InterpolationMode.BILINEAR, fill=255)
        
        # Simulates slanted paper/handwriting
        if random.random() < 0.5:
            img = TF.affine(img, angle=random.uniform(-7, 7), 
                            translate=(0.02, 0.02), scale=random.uniform(0.9, 1.1), 
                            shear=random.uniform(-5, 5), fill=255)

        # Simulates inconsistent lighting and shadows
        if random.random() < 0.6:
            img = TF.adjust_brightness(img, random.uniform(0.7, 1.3))
            img = TF.adjust_contrast(img, random.uniform(0.8, 1.2))

        # Simulates shaky-hand blur or lens focus
        if random.random() < 0.25:
            img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.2, 0.8)))
        
        return img

    def _rect(self, size):
        w, h = size
        return [[0,0],[w,0],[w,h],[0,h]]

    def _jitter(self, size, frac):
        w, h = size
        j = int(min(w, h) * frac)
        return [[random.randint(0,j), random.randint(0,j)],
                [random.randint(w-j,w), random.randint(0,j)],
                [random.randint(w-j,w), random.randint(h-j,h)],
                [random.randint(0,j), random.randint(h-j,h)]]

def make_transform(imgH, imgW):
    return T.Compose([
        T.Grayscale(num_output_channels=3),
        T.Resize((imgH, imgW)),
        T.ToTensor(),
        T.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])
    ])

# ─────────────────────────────────────────────
# 3. LMDB Dataset Loader
# ─────────────────────────────────────────────
class LmdbDataset(Dataset):
    def __init__(self, root, max_label_len=25, imgH=160, imgW=640, augment=False):
        self.max_label_len = max_label_len
        self.augment_fn = GNHKAugment(enabled=augment)
        self.transform = make_transform(imgH, imgW)

        self.env = lmdb.open(root, max_readers=32, readonly=True, 
                             lock=False, readahead=False, meminit=False)
        with self.env.begin(write=False) as txn:
            self.num_samples = int(txn.get(b'num-samples').decode())

        self.index_list = []
        with self.env.begin(write=False) as txn:
            for idx in range(1, self.num_samples + 1):
                label = txn.get(f'label-{idx:09d}'.encode())
                if label is None: continue
                label = label.decode('utf-8').strip()
                if label in EXCLUDE_TOKENS or not label or len(label) > max_label_len:
                    continue
                self.index_list.append(idx)

    def __len__(self):
        return len(self.index_list)

    def __getitem__(self, idx):
        real = self.index_list[idx]
        with self.env.begin(write=False) as txn:
            label = txn.get(f'label-{real:09d}'.encode()).decode('utf-8').strip()
            imgbuf = txn.get(f'image-{real:09d}'.encode())
        
        image = Image.open(io.BytesIO(imgbuf)).convert('RGB')
        image = self.augment_fn(image)
        image = self.transform(image)
        return image, encode_label(label, self.max_label_len), label

# ─────────────────────────────────────────────
# 4. JSON Dataset Loader (Crops words using polygon)
# ─────────────────────────────────────────────
class GNHKJsonDataset(Dataset):
    def __init__(self, data_dir, max_label_len=25, imgH=160, imgW=640, augment=False):
        self.max_label_len = max_label_len
        self.augment_fn = GNHKAugment(enabled=augment)
        self.transform = make_transform(imgH, imgW)
        self.samples = []
        self._load(data_dir)

    def _load(self, data_dir):
        for fname in sorted(os.listdir(data_dir)):
            if not fname.lower().endswith(('.jpg', '.jpeg', '.png')): continue
            img_path = os.path.join(data_dir, fname)
            json_path = os.path.splitext(img_path)[0] + '.json'
            if not os.path.exists(json_path): continue
            
            with open(json_path) as f:
                anns = json.load(f)
                if not isinstance(anns, list): anns = [anns]
                for ann in anns:
                    label = ann.get('text','').strip()
                    poly = ann.get('polygon', {})
                    if ann.get('type','H') == 'H' and label and label not in EXCLUDE_TOKENS:
                        self.samples.append((img_path, label, poly))

    def _crop(self, image, poly):
        import cv2
        img_np = np.array(image)
        pts_src = np.float32([[poly['x0'],poly['y0']],[poly['x1'],poly['y1']],
                              [poly['x2'],poly['y2']],[poly['x3'],poly['y3']]])
        W, H = 640, 160 # Target crop size
        pts_dst = np.float32([[0,0],[W,0],[W,H],[0,H]])
        M = cv2.getPerspectiveTransform(pts_src, pts_dst)
        return Image.fromarray(cv2.warpPerspective(img_np, M, (W,H)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label, poly = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        image = self._crop(image, poly)
        image = self.augment_fn(image)
        image = self.transform(image)
        return image, encode_label(label, self.max_label_len), label

# ─────────────────────────────────────────────
# 5. Global Data Builder
# ─────────────────────────────────────────────
def collate_fn(batch):
    images, labels, texts = zip(*batch)
    return torch.stack(images, 0), torch.stack(labels, 0), list(texts)

def get_dataloaders(lmdb_dir, batch_size=32, num_workers=4):
    train_ds = LmdbDataset(os.path.join(lmdb_dir, 'train'), augment=True)
    val_ds = LmdbDataset(os.path.join(lmdb_dir, 'valid'), augment=False)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, 
                              num_workers=num_workers, collate_fn=collate_fn, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, 
                            num_workers=num_workers, collate_fn=collate_fn, pin_memory=True)
    
    return train_loader, val_loader