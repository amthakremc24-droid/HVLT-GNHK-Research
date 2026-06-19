import torch
import lmdb
import io
import os
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from model import GatedTransformer 

# --- Minimal Dataset Load ---
class GNHK_LMDB_Dataset(Dataset):
    def __init__(self, root, transform=None):
        self.env = lmdb.open(root, readonly=True, lock=False)
        self.transform = transform
        with self.env.begin(write=False) as txn:
            self.nSamples = int(txn.get('num-samples'.encode()).decode('utf-8'))
    def __len__(self): return self.nSamples
    def __getitem__(self, index):
        index += 1
        with self.env.begin(write=False) as txn:
            img = Image.open(io.BytesIO(txn.get(f'image-{index:09d}'.encode()))).convert('RGB')
            lbl = txn.get(f'label-{index:09d}'.encode()).decode('utf-8')
        if self.transform: img = self.transform(img)
        return img, lbl

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT_PATH = "checkpoints/best_gnhk_model.pth"

# Exact vocab length from your training (72)
vocab_len = 72 
transform = transforms.Compose([
    transforms.Resize((64, 256)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Load Model
model = GatedTransformer(vocab_len, num_enc_layers=6, num_dec_layers=6).to(device)
model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))

# ⚠️ Intentionally leaving model.eval() commented out to test for BatchNorm corruption
# model.eval() 

dataset = GNHK_LMDB_Dataset("../gnhk_lmdb/valid", transform)
loader = DataLoader(dataset, batch_size=1, shuffle=False)

# Get exactly ONE image to analyze
img, label = next(iter(loader))
img = img.to(device)

print("\n" + "="*50)
print(f"DIAGNOSING IMAGE TRUTH: '{label[0]}'")
print("="*50)

# Start with SOS (1)
input_ids = torch.full((1, 1), 1, dtype=torch.long).to(device)
raw_tokens = []

with torch.no_grad():
    for step in range(10): # We only need to check the first 10 steps
        output = model(img, input_ids)
        
        # Get probabilities for the last token
        last_logits = output[0, -1, :]
        probs = torch.softmax(last_logits, dim=0)
        top_prob, top_token = torch.max(probs, dim=0)
        
        next_token = top_token.item()
        raw_tokens.append(next_token)
        
        print(f"Step {step+1}: Model chose Token ID [{next_token:2d}] with {top_prob.item()*100:.2f}% confidence")
        
        # Feed it back
        next_tensor = torch.full((1, 1), next_token, dtype=torch.long).to(device)
        input_ids = torch.cat([input_ids, next_tensor], dim=1)

print("\n--- ANALYSIS KEY ---")
print("Token 0 = <PAD> (Blank space)")
print("Token 1 = <SOS> (Start)")
print("Token 2 = <EOS> (Stop)")
print(f"Raw Output Array: {raw_tokens}")
print("==================================================")