import torch
import lmdb
import six
import io
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

# Load processor
processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")

# Load model
model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")

# Fix config (same as training)
model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
model.config.pad_token_id = processor.tokenizer.pad_token_id
model.config.vocab_size = model.config.decoder.vocab_size

# Load trained weights
model.load_state_dict(torch.load("trocr_gnhk_best.pth"))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()


class LMDBDataset(Dataset):

    def __init__(self, root):

        self.env = lmdb.open(
            root,
            max_readers=32,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False
        )

        with self.env.begin(write=False) as txn:
            self.nSamples = int(txn.get('num-samples'.encode()))

    def __len__(self):
        return self.nSamples

    def __getitem__(self, index):

        index += 1

        with self.env.begin(write=False) as txn:

            img_key = f'image-{index:09d}'.encode()
            imgbuf = txn.get(img_key)

            buf = six.BytesIO()
            buf.write(imgbuf)
            buf.seek(0)

            image = Image.open(buf).convert("RGB")

            label_key = f'label-{index:09d}'.encode()
            label = txn.get(label_key).decode("utf-8")

        return image, label


# Load validation dataset
dataset = LMDBDataset("../gnhk_lmdb/valid")

# Important: custom collate to avoid PIL batching error
loader = DataLoader(dataset, batch_size=1, collate_fn=lambda x: x)


correct = 0
total = 0

print("Starting evaluation...")

for batch in loader:

    image, label = batch[0]

    pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)

    generated_ids = model.generate(pixel_values)

    pred = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

    if pred.lower().strip() == label.lower().strip():
        correct += 1

    total += 1

    if total % 500 == 0:
        print("Processed:", total)


accuracy = correct / total

print("\nTotal samples:", total)
print("Correct predictions:", correct)
print("Final Accuracy:", accuracy)

