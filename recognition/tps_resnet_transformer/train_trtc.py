import torch
import torch.nn as nn
import lmdb
import six
import sys
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW

from trtc_model import TRTC_OCR


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==========================================================
# DATASET
# ==========================================================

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

        if not self.env:
            print("Cannot open LMDB dataset")
            sys.exit(0)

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


        # resize to OCR input
        image = image.resize((100,32))


        image = torch.tensor(
            (torch.ByteTensor(torch.ByteStorage.from_buffer(image.tobytes()))
            .float()/255).view(32,100,3).permute(2,0,1)
        )


        # CTC encoding (+1 because 0 = blank)
        label = torch.tensor([ord(c)+1 for c in label], dtype=torch.long)

        target_length = torch.tensor([len(label)], dtype=torch.long)

        return image, label, target_length



# ==========================================================
# COLLATE FUNCTION
# ==========================================================

def collate_fn(batch):

    images = []
    labels = []
    target_lengths = []

    for img, lab, tar_len in batch:

        images.append(img)
        labels.append(lab)
        target_lengths.append(tar_len)

    images = torch.stack(images)

    labels = torch.cat(labels)

    target_lengths = torch.cat(target_lengths)

    return images, labels, target_lengths



# ==========================================================
# LOAD DATA
# ==========================================================

print("Loading datasets...")

train_dataset = LMDBDataset("../gnhk_lmdb/train")
valid_dataset = LMDBDataset("../gnhk_lmdb/valid")

print("Train samples:", len(train_dataset))
print("Valid samples:", len(valid_dataset))


train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True,
    collate_fn=collate_fn
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=16,
    collate_fn=collate_fn
)



# ==========================================================
# MODEL
# ==========================================================

num_classes = 129

model = TRTC_OCR(num_classes)

model = model.to(device)

criterion = nn.CTCLoss(blank=0)

optimizer = AdamW(
    model.parameters(),
    lr=1e-4
)



# ==========================================================
# TRAIN SETTINGS
# ==========================================================

epochs = 50

best_loss = 999
patience = 6
trigger = 0



# ==========================================================
# TRAIN LOOP
# ==========================================================

for epoch in range(epochs):

    print("\nEpoch:", epoch+1)

    model.train()

    total_loss = 0


    for i, (images, targets, target_lengths) in enumerate(train_loader):

        images = images.to(device)

        outputs = model(images)

        log_probs = outputs.log_softmax(2)

        log_probs = torch.clamp(log_probs, -10, 10)


        T = log_probs.size(1)

        input_lengths = torch.full(
            size=(images.size(0),),
            fill_value=T,
            dtype=torch.long
        )


        loss = criterion(
            log_probs.permute(1,0,2),
            targets,
            input_lengths,
            target_lengths
        )


        optimizer.zero_grad()

        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)

        optimizer.step()


        total_loss += loss.item()

        if i % 50 == 0:
            print("Batch", i, "Loss:", loss.item())


    train_loss = total_loss / len(train_loader)

    print("Train Loss:", train_loss)



# ==========================================================
# VALIDATION
# ==========================================================

    model.eval()

    val_loss_total = 0

    with torch.no_grad():

        for images, targets, target_lengths in valid_loader:

            images = images.to(device)

            outputs = model(images)

            log_probs = outputs.log_softmax(2)

            log_probs = torch.clamp(log_probs, -10, 10)

            T = log_probs.size(1)

            input_lengths = torch.full(
                size=(images.size(0),),
                fill_value=T,
                dtype=torch.long
            )

            loss = criterion(
                log_probs.permute(1,0,2),
                targets,
                input_lengths,
                target_lengths
            )

            val_loss_total += loss.item()


    val_loss = val_loss_total / len(valid_loader)

    print("Validation Loss:", val_loss)



# ==========================================================
# EARLY STOPPING
# ==========================================================

    if val_loss < best_loss:

        best_loss = val_loss
        trigger = 0

        print("Saving best model")

        torch.save(
            model.state_dict(),
            "trtc_best_model.pth"
        )

    else:

        trigger += 1

        if trigger >= patience:

            print("Early stopping triggered")

            break



print("Training complete")