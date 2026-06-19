import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np

# --- 1. THE TOKENIZER (95 Characters) ---
class Tokenizer:
    def __init__(self):
        self.chars = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ "
        self.char_to_id = {c: i + 3 for i, c in enumerate(self.chars)}
        self.id_to_char = {i + 3: c for i, c in enumerate(self.chars)}
        self.char_to_id.update({'<PAD>': 0, '<SOS>': 1, '<EOS>': 2})

    def encode(self, text, max_len=32):
        tokens = [1] + [self.char_to_id.get(c, 3) for c in text] + [2]
        tokens += [0] * (max_len - len(tokens))
        return torch.tensor(tokens[:max_len])

    def decode(self, tokens):
        return "".join([self.id_to_char.get(t.item(), "") for t in tokens if t.item() > 2])

# --- 2. THE MODEL (84% Accuracy Architecture) ---
class GatedBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, kernel_size=3, padding=1)
        self.gate = nn.Conv2d(in_c, out_c, kernel_size=3, padding=1)
    def forward(self, x):
        return self.conv(x) * torch.sigmoid(self.gate(x))

class March12_OCR(nn.Module):
    def __init__(self, vocab_size=95):
        super().__init__()
        self.encoder = nn.Sequential(
            GatedBlock(3, 64), nn.MaxPool2d(2),
            GatedBlock(64, 128), nn.MaxPool2d(2),
            GatedBlock(128, 256), nn.MaxPool2d(2),
            GatedBlock(256, 512), nn.MaxPool2d((2, 1)) 
        )
        self.bridge = nn.Linear(8 * 512, 512)
        self.embed = nn.Embedding(vocab_size, 512)
        self.pos_enc = nn.Parameter(torch.randn(1, 100, 512))
        dec_layer = nn.TransformerDecoderLayer(d_model=512, nhead=8)
        self.transformer = nn.TransformerDecoder(dec_layer, num_layers=4)
        self.fc_out = nn.Linear(512, vocab_size)

    def forward(self, img, tgt):
        x = self.encoder(img)
        b, c, h, w = x.size()
        x = x.permute(0, 3, 1, 2).contiguous().view(b, w, -1)
        memory = self.bridge(x).permute(1, 0, 2)
        tgt_emb = self.embed(tgt) + self.pos_enc[:, :tgt.size(0), :]
        return self.fc_out(self.transformer(tgt_emb, memory))

# --- 3. TRAINING LOGIC ---
def train_one_epoch(model, dataloader, optimizer, criterion, device, tokenizer):
    model.train()
    total_loss = 0
    for imgs, labels in dataloader:
        imgs = imgs.to(device)
        tgt_tokens = torch.stack([tokenizer.encode(l) for l in labels]).T.to(device)
        
        optimizer.zero_grad()
        output = model(imgs, tgt_tokens[:-1, :]) 
        loss = criterion(output.view(-1, 95), tgt_tokens[1:, :].view(-1))
        
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)

# --- 4. MAIN RUN ---
if __name__ == "__main__":
    # Import your specific dataset class
    try:
        from dataset import GNHKDataset 
    except ImportError:
        print("Error: dataset.py not found in this folder.")
        exit()

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Copy and paste this exact line to replace your current LMDB_PATH
    LMDB_PATH = "/home/mca/anushri_research_paper/project/recognition/gnhk_lmdb"
    
    tokenizer = Tokenizer()
    model = March12_OCR(vocab_size=95).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    
    try:
        train_dataset = GNHKDataset(LMDB_PATH)
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        print("March 12 Training Script Ready.")
        
        print("Starting Epoch 1...")
        for epoch in range(20):
            loss = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE, tokenizer)
            print(f"Epoch {epoch+1} | Loss: {loss:.4f}")
            torch.save(model.state_dict(), f"march12_best_epoch_{epoch+1}.pth")
            
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print(f"Tried looking at: {LMDB_PATH}")