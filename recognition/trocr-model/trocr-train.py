
import torch
import lmdb
import six
import sys
import io
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

print("Loading processor...")
processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")

print("Loading model...")
model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")

# REQUIRED CONFIGURATION
model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
model.config.pad_token_id = processor.tokenizer.pad_token_id
model.config.vocab_size = model.config.decoder.vocab_size

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# reduce overfitting
model.config.dropout = 0.2
model.config.attention_dropout = 0.2

print("Model ready")


class LMDBDataset(Dataset):

    def __init__(self, root, processor):

        self.env = lmdb.open(
            root,
            max_readers=32,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False
        )

        if not self.env:
            print("cannot open lmdb dataset")
            sys.exit(0)

        with self.env.begin(write=False) as txn:
            self.nSamples = int(txn.get('num-samples'.encode()))

        self.processor = processor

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

        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.squeeze()

        labels = processor.tokenizer(
            label,
            padding="max_length",
            max_length=32
        ).input_ids

        labels = torch.tensor(labels)
        labels[labels == processor.tokenizer.pad_token_id] = -100

        return {
            "pixel_values": pixel_values,
            "labels": labels
        }


print("Loading datasets...")

train_dataset = LMDBDataset(
    root="../gnhk_lmdb/train",
    processor=processor
)

valid_dataset = LMDBDataset(
    root="../gnhk_lmdb/valid",
    processor=processor
)

print("Train samples:", len(train_dataset))
print("Valid samples:", len(valid_dataset))


train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=8
)


optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=5e-5,
    weight_decay=0.01
)


best_loss = 999
patience = 5
trigger = 0

epochs = 50


for epoch in range(epochs):

    print("\nEpoch:", epoch + 1)

    model.train()

    total_loss = 0

    for i, batch in enumerate(train_loader):

        pixel_values = batch["pixel_values"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(pixel_values=pixel_values, labels=labels)

        loss = outputs.loss

        loss.backward()

        optimizer.step()
        optimizer.zero_grad()

        total_loss += loss.item()

        # progress print
        if i % 50 == 0:
            print("Batch", i, "Loss:", loss.item())

    train_loss = total_loss / len(train_loader)

    print("Train Loss:", train_loss)


    model.eval()

    val_loss_total = 0

    with torch.no_grad():

        for batch in valid_loader:

            pixel_values = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(pixel_values=pixel_values, labels=labels)

            loss = outputs.loss

            val_loss_total += loss.item()

    val_loss = val_loss_total / len(valid_loader)

    print("Validation Loss:", val_loss)


    if val_loss < best_loss:

        best_loss = val_loss
        trigger = 0

        print("Saving best model...")

        torch.save(
            model.state_dict(),
            "trocr_gnhk_best.pth"
        )

    else:

        trigger += 1

        if trigger >= patience:
            print("Early stopping triggered")
            break


print("Training complete")