import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os

# --- 1. THE TOKENIZER ---
class Tokenizer:
    def __init__(self):
        self.chars = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ "
        self.char_to_id = {c: i + 3 for i, c in enumerate(self.chars)}
        self.id_to_char = {i + 3: c for i, c in enumerate(self.chars)}
        self.char_to_id.update({'<PAD>': 0, '<SOS>': 1, '<EOS>': 2})

    def encode(self, text, max_len=32):
        tokens = [1] + [self.char_to_id.get(c, 3) for c in str(text)] + [2]
        if len(tokens) < max_len:
            tokens += [0] * (max_len - len(tokens))
        return torch.tensor(tokens[:max_len])

# --- 2. THE ARCHITECTURE (Gated CNN + Linear Bridge) ---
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
        # Encoder: Preserves spatial features 
        self.encoder = nn.Sequential(
            GatedBlock(3, 64), nn.MaxPool2d(2),
            GatedBlock(64, 128), nn.MaxPool2d(2),
            GatedBlock(128, 256), nn.MaxPool2d(2),
            GatedBlock(256, 512), nn.MaxPool2d((2, 1)) # Height stays at 8
        )
        # THE BRIDGE: 8 pixels * 512 filters = 4096 flattened
        self.bridge = nn.Linear(8 * 512, 512)
        
        self.embed = nn.Embedding(vocab_size, 512)
        self.pos_enc = nn.Parameter(torch.randn(1, 100, 512))
        
        dec_layer = nn.TransformerDecoderLayer(d_model=512, nhead=8, dim_feedforward=2048)
        self.transformer = nn.TransformerDecoder(dec_layer, num_layers=4)
        self.fc_out = nn.Linear(512, vocab_size)

    def forward(self, img, tgt):
        # 1. Image Feature Extraction
        x = self.encoder(img) # [B, 512, 8, W]
        b, c, h, w = x.size()
        
        # 2. Reshape for Bridge: [Batch, Width, Channels*Height]
        x = x.permute(0, 3, 1, 2).contiguous().view(b, w, -1) 
        memory = self.bridge(x).permute(1, 0, 2) # [W, B, 512]
        
        # 3. Transformer Decoding
        # tgt shape is [Seq_Len, Batch]
        seq_len = tgt.size(0)
        
        # FIX: Dynamically slice pos_enc to match seq_len (31)
        tgt_emb = self.embed(tgt) + self.pos_enc[:, :seq_len, :].permute(1, 0, 2)
        
        output = self.transformer(tgt_emb, memory)
        return self.fc_out(output)

# --- 3. THE TRAINING LOOP (Fixed Dimension Mismatch) ---
def train_one_epoch(model, dataloader, optimizer, criterion, device, tokenizer):
    model.train()
    total_loss = 0
    for imgs, labels in dataloader:
        imgs = imgs.to(device)
        # Batching tokens: [Seq_Len, Batch_Size]
        tgt_tokens = torch.stack([tokenizer.encode(l) for l in labels]).T.to(device)
        
        optimizer.zero_grad()
        
        # Shift tokens for Teacher Forcing
        input_tokens = tgt_tokens[:-1, :]   # Length 31
        target_tokens = tgt_tokens[1:, :]  # Length 31
        
        output = model(imgs, input_tokens) 
        
        # Loss calculation: [31*Batch, 95] vs [31*Batch]
        loss = criterion(output.view(-1, 95), target_tokens.reshape(-1))
        
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)

# --- 4. MAIN EXECUTION ---
if __name__ == "__main__":
    from dataset import GNHKDataset # Ensure dataset.py is in the same folder
    
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Path verified via your sidebar
    LMDB_PATH = "/home/mca/anushri_research_paper/project/recognition/gnhk_lmdb/train"
    
    if not os.path.exists(LMDB_PATH):
        print(f"CRITICAL ERROR: Path {LMDB_PATH} not found. Check folder names!")
    else:
        tokenizer = Tokenizer()
        model = March12_OCR(vocab_size=95).to(DEVICE)
        optimizer = optim.AdamW(model.parameters(), lr=1e-4)
        criterion = nn.CrossEntropyLoss(ignore_index=0) # Ignore <PAD>
        
        print("March 12 Architecture Loaded. Starting Training...")
        
        try:
            train_dataset = GNHKDataset(LMDB_PATH)
            train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
            
            for epoch in range(20):
                loss = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE, tokenizer)
                print(f"Epoch {epoch+1}/20 | Loss: {loss:.4f}")
                
                # Save weights after every epoch
                torch.save(model.state_dict(), f"march12_best_epoch_{epoch+1}.pth")
                
        except Exception as e:
            print(f"Runtime Error: {e}")