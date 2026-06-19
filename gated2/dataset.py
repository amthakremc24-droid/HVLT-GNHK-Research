# # import os
# # import json
# # import torch
# # from torch.utils.data import Dataset
# # from PIL import Image
# # import torchvision.transforms as transforms


# # class GNHKDataset(Dataset):
# #     """
# #     GNHK Dataset for Gated CNN text recognition.
# #     Loads word-level cropped images and their text labels.
# #     """

# #     def __init__(self, root_dir, labels_file, char_to_id, max_label_len=32, img_h=32, img_w=128):
# #         """
# #         Args:
# #             root_dir    : Path to folder containing cropped word images
# #             labels_file : Path to JSON file with {"image_name": "label"} entries
# #             char_to_id  : Dictionary mapping characters to integer IDs
# #             max_label_len: Maximum label length (longer labels are skipped)
# #             img_h       : Height to resize images to
# #             img_w       : Width to resize images to
# #         """
# #         self.root_dir = root_dir
# #         self.char_to_id = char_to_id
# #         self.max_label_len = max_label_len

# #         self.transform = transforms.Compose([
# #             transforms.Grayscale(num_output_channels=1),
# #             transforms.Resize((img_h, img_w)),
# #             transforms.ToTensor(),
# #             transforms.Normalize(mean=[0.5], std=[0.5])
# #         ])

# #         self.samples = self._load_samples(labels_file)
# #         print(f"[Dataset] Loaded {len(self.samples)} samples from {labels_file}")

# #     def _load_samples(self, labels_file):
# #         """
# #         Load and filter samples from JSON labels file.
# #         Expected format: [{"image": "word_001.png", "label": "hello"}, ...]
# #         OR: {"word_001.png": "hello", ...}
# #         """
# #         samples = []

# #         with open(labels_file, 'r') as f:
# #             data = json.load(f)

# #         # Handle both list and dict formats
# #         if isinstance(data, dict):
# #             items = [{"image": k, "label": v} for k, v in data.items()]
# #         else:
# #             items = data

# #         skipped = 0
# #         for item in items:
# #             image_name = item["image"]
# #             label = item["label"]

# #             # Skip special tokens from GNHK paper
# #             if label in ["%math%", "%SC%", "%NA%"]:
# #                 skipped += 1
# #                 continue

# #             # Skip labels that are too long
# #             if len(label) > self.max_label_len:
# #                 skipped += 1
# #                 continue

# #             # Skip labels with unknown characters
# #             if not all(c in self.char_to_id for c in label):
# #                 skipped += 1
# #                 continue

# #             # Skip if image file doesn't exist
# #             img_path = os.path.join(self.root_dir, image_name)
# #             if not os.path.exists(img_path):
# #                 skipped += 1
# #                 continue

# #             samples.append((img_path, label))

# #         print(f"[Dataset] Skipped {skipped} invalid samples")
# #         return samples

# #     def __len__(self):
# #         """Required by PyTorch DataLoader"""
# #         return len(self.samples)

# #     def __getitem__(self, idx):
# #         """
# #         Returns:
# #             image  : Tensor of shape [1, H, W]
# #             tokens : Tensor of label token IDs, padded to max_label_len
# #             length : Actual label length (before padding)
# #         """
# #         img_path, label = self.samples[idx]

# #         # Load and transform image
# #         image = Image.open(img_path).convert("RGB")
# #         image = self.transform(image)

# #         # Encode label to token IDs
# #         tokens = [self.char_to_id[c] for c in label]
# #         length = len(tokens)

# #         # Pad tokens to max_label_len
# #         pad_id = self.char_to_id.get("<PAD>", 0)
# #         tokens = tokens + [pad_id] * (self.max_label_len - length)
# #         tokens = torch.tensor(tokens, dtype=torch.long)

# #         return image, tokens, torch.tensor(length, dtype=torch.long)


# # def build_char_vocab(labels_file):
# #     """
# #     Build character-to-ID vocabulary from a labels JSON file.
# #     Always includes special tokens: <PAD>, <SOS>, <EOS>
# #     """
# #     with open(labels_file, 'r') as f:
# #         data = json.load(f)

# #     if isinstance(data, dict):
# #         labels = list(data.values())
# #     else:
# #         labels = [item["label"] for item in data]

# #     # Collect all unique characters
# #     chars = set()
# #     for label in labels:
# #         if label not in ["%math%", "%SC%", "%NA%"]:
# #             chars.update(label)

# #     special_tokens = ["<PAD>", "<SOS>", "<EOS>"]
# #     all_tokens = special_tokens + sorted(list(chars))

# #     char_to_id = {ch: idx for idx, ch in enumerate(all_tokens)}
# #     id_to_char = {idx: ch for ch, idx in char_to_id.items()}

# #     return char_to_id, id_to_char
# import lmdb
# import io
# import torch
# from torch.utils.data import Dataset
# from PIL import Image
# import torchvision.transforms as transforms


# class GNHKDataset(Dataset):
#     """
#     LMDB Dataset for Hindi OCR Recognition
#     Reads directly from LMDB folders
#     """

#     def __init__(self, root_dir, labels_file, char_to_id,
#                  max_label_len=32, img_h=32, img_w=128):

#         self.root_dir = root_dir
#         self.char_to_id = char_to_id
#         self.max_label_len = max_label_len

#         self.env = lmdb.open(
#             root_dir,
#             readonly=True,
#             lock=False,
#             readahead=False,
#             meminit=False
#         )

#         with self.env.begin(write=False) as txn:
#             self.n_samples = int(txn.get('num-samples'.encode()).decode())

#         self.transform = transforms.Compose([
#             transforms.Grayscale(num_output_channels=1),
#             transforms.Resize((img_h, img_w)),
#             transforms.ToTensor(),
#             transforms.Normalize(mean=[0.5], std=[0.5])
#         ])

#         print(f"[Dataset] Loaded {self.n_samples} LMDB samples from {root_dir}")

#     def __len__(self):
#         return self.n_samples

#     def __getitem__(self, idx):
#         idx += 1

#         with self.env.begin(write=False) as txn:
#             label_key = f'label-{idx:09d}'.encode()
#             img_key = f'image-{idx:09d}'.encode()

#             label = txn.get(label_key).decode()
#             img_buf = txn.get(img_key)

#         image = Image.open(io.BytesIO(img_buf)).convert("RGB")
#         image = self.transform(image)

#         tokens = [self.char_to_id.get(c, 0) for c in label]
#         length = len(tokens)

#         if length > self.max_label_len:
#             tokens = tokens[:self.max_label_len]
#             length = self.max_label_len

#         pad_id = self.char_to_id["<PAD>"]
#         tokens += [pad_id] * (self.max_label_len - length)

#         return image, torch.tensor(tokens), torch.tensor(length)


# def build_char_vocab(lmdb_path):
#     """
#     Build vocabulary directly from LMDB labels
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
#             label = txn.get(label_key).decode()

#             chars.update(label)

#     special_tokens = ["<PAD>", "<SOS>", "<EOS>"]
#     all_tokens = special_tokens + sorted(list(chars))

#     char_to_id = {ch: idx for idx, ch in enumerate(all_tokens)}
#     id_to_char = {idx: ch for ch, idx in char_to_id.items()}

#     print(f"[Vocab] Built vocabulary with {len(char_to_id)} characters")

#     return char_to_id, id_to_char
import lmdb
import io
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms


class GNHKDataset(Dataset):
    """
    LMDB Dataset for text recognition (train/val compatible)

    Expected LMDB format:
        image-000000001
        label-000000001
        num-samples
    """

    def __init__(self,
                 root_dir,
                 char_to_id,
                 max_label_len=32,
                 img_h=32,
                 img_w=128):

        self.root_dir = root_dir
        self.char_to_id = char_to_id
        self.max_label_len = max_label_len

        # ─────────────────────────────
        # Open LMDB (IMPORTANT: KEEP OPEN)
        # ─────────────────────────────
        self.env = lmdb.open(
            root_dir,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
            max_readers=32
        )

        # safer num-samples read
        with self.env.begin(write=False) as txn:
            n_samples = txn.get(b'num-samples') or txn.get(b'nSamples')

            if n_samples is None:
                raise ValueError("LMDB missing 'num-samples' key")

            self.n_samples = int(n_samples.decode())

        # ─────────────────────────────
        # transaction reused (FAST FIX)
        # ─────────────────────────────
        self.txn = self.env.begin(write=False)

        # ─────────────────────────────
        # Image transform
        # ─────────────────────────────
        self.transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((img_h, img_w)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

        print(f"[Dataset] Loaded {self.n_samples} samples from {root_dir}")

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        # LMDB index starts from 1
        idx = idx + 1
        idx_key = f"{idx:09d}".encode()

        # keys
        label_key = b"label-" + idx_key
        image_key = b"image-" + idx_key

        # ─────────────────────────────
        # read from LMDB
        # ─────────────────────────────
        label = self.txn.get(label_key)
        img_buf = self.txn.get(image_key)

        if label is None or img_buf is None:
            # fallback safe guard
            return self.__getitem__((idx + 1) % self.n_samples)

        label = label.decode()

        # ─────────────────────────────
        # image decode
        # ─────────────────────────────
        image = Image.open(io.BytesIO(img_buf)).convert("RGB")
        image = self.transform(image)

        # ─────────────────────────────
        # encode label
        # ─────────────────────────────
        tokens = []
        for c in label:
            tokens.append(self.char_to_id.get(c, 0))  # 0 = PAD fallback

        length = len(tokens)

        # truncate if too long
        if length > self.max_label_len:
            tokens = tokens[:self.max_label_len]
            length = self.max_label_len

        # pad
        pad_id = self.char_to_id["<PAD>"]
        tokens = tokens + [pad_id] * (self.max_label_len - length)

        return (
            image,
            torch.tensor(tokens, dtype=torch.long),
            torch.tensor(length, dtype=torch.long)
        )


# ─────────────────────────────────────────────
# Vocabulary Builder
# ─────────────────────────────────────────────

def build_char_vocab(lmdb_path):
    """
    Build character vocabulary directly from LMDB
    """

    env = lmdb.open(
        lmdb_path,
        readonly=True,
        lock=False,
        readahead=False,
        meminit=False
    )

    chars = set()

    with env.begin(write=False) as txn:
        n_samples = txn.get(b'num-samples') or txn.get(b'nSamples')

        if n_samples is None:
            raise ValueError("LMDB missing num-samples key")

        n_samples = int(n_samples.decode())

        for i in range(1, n_samples + 1):
            label_key = f"label-{i:09d}".encode()
            label = txn.get(label_key)

            if label is None:
                continue

            label = label.decode()
            chars.update(label)

    special_tokens = ["<PAD>", "<SOS>", "<EOS>"]
    all_tokens = special_tokens + sorted(list(chars))

    char_to_id = {ch: i for i, ch in enumerate(all_tokens)}
    id_to_char = {i: ch for ch, i in char_to_id.items()}

    print(f"[Vocab] size = {len(char_to_id)}")

    return char_to_id, id_to_char