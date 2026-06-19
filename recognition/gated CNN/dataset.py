# # # # import torch
# # # # import lmdb
# # # # import io
# # # # import cv2
# # # # import numpy as np
# # # # from PIL import Image
# # # # from torch.utils.data import Dataset
# # # # import torchvision.transforms.functional as F_t
# # # # import torchvision.transforms as T


# # # # class GNHK_Dataset(Dataset):
# # # #     def __init__(self, root, transform=None, target_size=(64, 256)):
# # # #         self.env = lmdb.open(root, readonly=True, lock=False)

# # # #         with self.env.begin() as txn:
# # # #             self.nSamples = int(txn.get('num-samples'.encode()).decode())

# # # #         # If no transform is provided, we create a default one to avoid the PIL error
# # # #         if transform is None:
# # # #             self.transform = T.Compose([
# # # #                 T.ToTensor(),
# # # #                 T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
# # # #             ])
# # # #         else:
# # # #             self.transform = transform

# # # #         self.target_size = target_size

# # # #     def __len__(self):
# # # #         return self.nSamples

# # # #     def apply_adaptive_preprocessing(self, img):
# # # #         """
# # # #         Removes background noise and pads without stretching characters.
# # # #         """
# # # #         # 1. Binarization (Otsu's method)
# # # #         img_np = np.array(img.convert('L'))
# # # #         _, binary = cv2.threshold(img_np, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
# # # #         img = Image.fromarray(binary).convert('RGB')

# # # #         # 2. Aspect Ratio Padding
# # # #         w, h = img.size
# # # #         t_h, t_w = self.target_size

# # # #         scale = min(t_w / w, t_h / h)
# # # #         new_w, new_h = int(w * scale), int(h * scale)

# # # #         img = F_t.resize(img, (new_h, new_w))

# # # #         # Pad right and bottom with white (255)
# # # #         pad_right = t_w - new_w
# # # #         pad_bottom = t_h - new_h
# # # #         img = F_t.pad(img, (0, 0, pad_right, pad_bottom), fill=255)

# # # #         return img

# # # #     def __getitem__(self, index):
# # # #         with self.env.begin() as txn:
# # # #             img_key = f'image-{index+1:09d}'.encode()
# # # #             imgbuf = txn.get(img_key)

# # # #             if imgbuf is None:
# # # #                 return self.__getitem__((index + 1) % self.nSamples)

# # # #             img = Image.open(io.BytesIO(imgbuf)).convert('RGB')

# # # #             label_key = f'label-{index+1:09d}'.encode()
# # # #             label = txn.get(label_key).decode()

# # # #         # Step A: Preprocess (Returns PIL)
# # # #         img = self.apply_adaptive_preprocessing(img)

# # # #         # Step B: Transform (Returns Tensor) - THIS FIXES THE ERROR
# # # #         img = self.transform(img)

# # # #         return img, label
# # # import torch
# # # import torch.nn as nn
# # # import torch.optim as optim
# # # from torch.utils.data import DataLoader
# # # import torchvision.transforms as T
# # # from dataset import GNHK_Dataset
# # # from model import OCRTransformer
# # # from tqdm import tqdm
# # # import os

# # # # 🔥 GPU optimization
# # # torch.backends.cudnn.benchmark = True

# # # # --- 1. Setup ---
# # # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# # # print("Using device:", device)

# # # # --- 2. Vocabulary ---
# # # characters = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!@#$%^&*()_+-=[]{};:'\",.<>?/ "

# # # char_to_id = {char: i + 3 for i, char in enumerate(characters)}
# # # char_to_id['<PAD>'], char_to_id['<SOS>'], char_to_id['<EOS>'] = 0, 1, 2

# # # vocab_size = len(char_to_id)

# # # def encode_labels(labels, max_len=32):  # reduced length = faster
# # #     batch_targets = []
# # #     for label in labels:
# # #         encoded = [1] + [char_to_id.get(c, 0) for c in label[:max_len - 2]] + [2]
# # #         encoded += [0] * (max_len - len(encoded))
# # #         batch_targets.append(encoded)
# # #     return torch.tensor(batch_targets)

# # # # --- 3. Transform (light & fast) ---
# # # train_transform = T.Compose([
# # #     T.ToTensor(),
# # #     T.Normalize(mean=[0.485, 0.456, 0.406],
# # #                 std=[0.229, 0.224, 0.225])
# # # ])

# # # # --- 4. Dataset ---
# # # train_dataset = GNHK_Dataset("../gnhk_lmdb/train", transform=train_transform)

# # # train_loader = DataLoader(
# # #     train_dataset,
# # #     batch_size=64,          # 🔥 increase if GPU allows
# # #     shuffle=True,
# # #     num_workers=4,          # 🔥 parallel loading
# # #     pin_memory=True,
# # #     persistent_workers=True
# # # )

# # # # --- 5. Model ---
# # # model = OCRTransformer(vocab_size=vocab_size).to(device)

# # # # --- 6. Checkpoint (SAFE LOAD) ---
# # # checkpoint_path = "checkpoints/best_ocr_model.pth"
# # # start_epoch = 0
# # # best_loss = float('inf')

# # # if os.path.exists(checkpoint_path):
# # #     print(f"--- Attempting to resume from {checkpoint_path} ---")
# # #     try:
# # #         checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

# # #         if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
# # #             model.load_state_dict(checkpoint['model_state_dict'], strict=False)
# # #             start_epoch = checkpoint.get('epoch', 0)
# # #             best_loss = checkpoint.get('loss', float('inf'))
# # #             print("✅ Partial checkpoint loaded")
# # #     except Exception as e:
# # #         print("⚠️ Incompatible checkpoint, starting fresh")
# # #         print(e)

# # # # --- 7. Optimization ---
# # # criterion = nn.CrossEntropyLoss(label_smoothing=0.05, ignore_index=0)
# # # optimizer = optim.AdamW(model.parameters(), lr=2e-5)

# # # # 🔥 NEW AMP API (no warnings)
# # # scaler = torch.amp.GradScaler("cuda")

# # # # --- 8. Training ---
# # # def train():
# # #     global best_loss
# # #     num_epochs = 10

# # #     for epoch in range(start_epoch, num_epochs):
# # #         model.train()
# # #         total_loss = 0

# # #         loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")

# # #         for imgs, labels in loop:
# # #             imgs = imgs.to(device, non_blocking=True)
# # #             targets = encode_labels(labels).to(device, non_blocking=True)

# # #             optimizer.zero_grad()

# # #             # 🔥 Mixed Precision (FAST)
# # #             with torch.amp.autocast("cuda"):
# # #                 outputs = model(imgs, targets[:, :-1])
# # #                 loss = criterion(
# # #                     outputs.view(-1, vocab_size),
# # #                     targets[:, 1:].reshape(-1)
# # #                 )

# # #             scaler.scale(loss).backward()
# # #             scaler.step(optimizer)
# # #             scaler.update()

# # #             total_loss += loss.item()
# # #             loop.set_postfix(loss=loss.item())

# # #         avg_loss = total_loss / len(train_loader)

# # #         # --- Save checkpoint ---
# # #         checkpoint_data = {
# # #             'epoch': epoch + 1,
# # #             'model_state_dict': model.state_dict(),
# # #             'optimizer_state_dict': optimizer.state_dict(),
# # #             'loss': avg_loss,
# # #         }

# # #         os.makedirs("checkpoints", exist_ok=True)

# # #         if avg_loss < best_loss:
# # #             best_loss = avg_loss
# # #             torch.save(checkpoint_data, checkpoint_path)
# # #             print(f"🔥 Best Loss: {avg_loss:.4f} (Saved)")
# # #         else:
# # #             torch.save(checkpoint_data, "checkpoints/latest_model.pth")

# # # # --- 9. Run ---
# # # if __name__ == "__main__":
# # #     torch.cuda.empty_cache()
# # #     train()
# # """
# # dataset.py  —  GNHK LMDB Dataset
# # Paper spec: images resized to 128 × 512 (H × W)
# # """

# # import io, random, torch, lmdb
# # from PIL import Image, ImageFilter, ImageEnhance
# # from torch.utils.data import Dataset
# # import torchvision.transforms as T
# # import torchvision.transforms.functional as TF

# # # ── Vocabulary ────────────────────────────────────────────────
# # CHARACTERS = (
# #     "0123456789"
# #     "abcdefghijklmnopqrstuvwxyz"
# #     "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
# #     "!@#$%^&*()_+-=[]{};:'\",.<>?/ "
# # )
# # PAD_TOKEN  = 0
# # SOS_TOKEN  = 1
# # EOS_TOKEN  = 2
# # CHAR2IDX   = {c: i + 3 for i, c in enumerate(CHARACTERS)}
# # IDX2CHAR   = {i: c for c, i in CHAR2IDX.items()}
# # VOCAB_SIZE = len(CHARACTERS) + 3
# # MAX_LEN    = 32


# # # ── Augmentation ──────────────────────────────────────────────
# # class HandwritingAugment:
# #     def __call__(self, img):
# #         if random.random() < 0.4:
# #             img = TF.rotate(img, random.uniform(-5, 5), fill=255)
# #         if random.random() < 0.25:
# #             img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.2)))
# #         if random.random() < 0.4:
# #             img = ImageEnhance.Brightness(img).enhance(random.uniform(0.6, 1.4))
# #         if random.random() < 0.4:
# #             img = ImageEnhance.Contrast(img).enhance(random.uniform(0.7, 1.4))
# #         return img


# # # ── Dataset ───────────────────────────────────────────────────
# # class GNHK_Dataset(Dataset):
# #     def __init__(self, root, augment=False, target_size=(128, 512)):
# #         self.env = lmdb.open(root, readonly=True, lock=False,
# #                              readahead=False, meminit=False)
# #         with self.env.begin() as txn:
# #             self.nSamples = int(txn.get(b"num-samples").decode())
# #         self.augment     = augment
# #         self.target_size = target_size   # (H, W)
# #         self.aug         = HandwritingAugment()
# #         self.normalize   = T.Compose([
# #             T.ToTensor(),
# #             T.Normalize([0.485, 0.456, 0.406],
# #                         [0.229, 0.224, 0.225]),
# #         ])

# #     def _resize_pad(self, img):
# #         t_h, t_w = self.target_size
# #         w, h     = img.size
# #         scale    = min(t_w / w, t_h / h)
# #         nw, nh   = max(1, int(w * scale)), max(1, int(h * scale))
# #         img      = TF.resize(img, (nh, nw),
# #                              interpolation=TF.InterpolationMode.BICUBIC)
# #         img      = TF.pad(img, (0, 0, t_w - nw, t_h - nh), fill=255)
# #         return img

# #     def _encode(self, text):
# #         ids = [SOS_TOKEN]
# #         ids += [CHAR2IDX[c] for c in text if c in CHAR2IDX][:MAX_LEN]
# #         ids += [EOS_TOKEN]
# #         return ids

# #     def __getitem__(self, index):
# #         with self.env.begin() as txn:
# #             imgbuf  = txn.get(f"image-{index+1:09d}".encode())
# #             lbl_raw = txn.get(f"label-{index+1:09d}".encode())
# #         if imgbuf is None or lbl_raw is None:
# #             return self.__getitem__((index + 1) % self.nSamples)
# #         img   = Image.open(io.BytesIO(imgbuf)).convert("RGB")
# #         label = lbl_raw.decode()
# #         if self.augment:
# #             img = self.aug(img)
# #         img = self._resize_pad(img)
# #         img = self.normalize(img)
# #         return img, self._encode(label), label

# #     def __len__(self):
# #         return self.nSamples


# # # ── Collate ───────────────────────────────────────────────────
# # def collate_fn(batch):
# #     images, ids_list, texts = zip(*batch)
# #     images  = torch.stack(images, 0)
# #     max_len = max(len(ids) for ids in ids_list)
# #     tgt_in  = torch.full((len(batch), max_len - 1), PAD_TOKEN, dtype=torch.long)
# #     tgt_out = torch.full((len(batch), max_len - 1), PAD_TOKEN, dtype=torch.long)
# #     for i, ids in enumerate(ids_list):
# #         L = len(ids) - 1
# #         tgt_in[i,  :L] = torch.tensor(ids[:-1], dtype=torch.long)
# #         tgt_out[i, :L] = torch.tensor(ids[1:],  dtype=torch.long)
# #     return images, tgt_in, tgt_out, list(texts)
# import lmdb
# import cv2
# import numpy as np
# import torch
# from torch.utils.data import Dataset

# class GNHKDataset(Dataset):
#     def __init__(self, lmdb_path, transform=None):
#         self.env = lmdb.open(lmdb_path, readonly=True, lock=False)
#         with self.env.begin() as txn:
#             self.length = int(txn.get(b'num-samples'))
#         self.transform = transform

#     def __len__(self):
#         return self.length

#     def __getitem__(self, index):
#         with self.env.begin() as txn:
#             img_key = f'image-{index+1:09d}'.encode()
#             imgbuf = txn.get(img_key)
#             # Decode image and normalize
#             img = cv2.imdecode(np.frombuffer(imgbuf, np.uint8), cv2.IMREAD_COLOR)
#             img = cv2.resize(img, (512, 128))
#             img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
            
#             label_key = f'label-{index+1:09d}'.encode()
#             label = txn.get(label_key).decode('utf-8')
            
#         return img, label
import os
import lmdb
import six
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms

class GNHKDataset(Dataset):
    def __init__(self, root):
        self.env = lmdb.open(root, max_readers=32, readonly=True, lock=False, readahead=False, meminit=False)
        if not self.env:
            print(f'cannot create lmdb from {root}')
            sys.exit(0)

        with self.env.begin(write=False) as txn:
            nSamples = int(txn.get('num-samples'.encode()))
            self.nSamples = nSamples

        # Standard transformation for 84% accuracy model
        # Grayscale + Resize to (32, 128) + Tensor conversion
        self.transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=3), # Model expects 3 channels
            transforms.Resize((128, 512)), # Standard GNHK size
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

    def __len__(self):
        return self.nSamples

    def __getitem__(self, index):
        index += 1  # LMDB is 1-indexed
        with self.env.begin(write=False) as txn:
            img_key = 'image-%09d' % index
            imgbuf = txn.get(img_key.encode())

            buf = six.BytesIO()
            buf.write(imgbuf)
            buf.seek(0)
            try:
                img = Image.open(buf).convert('RGB')
            except IOError:
                print(f'Corrupted image for {index}')
                return self[index + 1]

            if self.transform is not None:
                img = self.transform(img)

            label_key = 'label-%09d' % index
            label = txn.get(label_key.encode()).decode('utf-8')

        return img, label