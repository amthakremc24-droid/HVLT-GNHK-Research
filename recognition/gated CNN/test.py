# # import torch
# # import torchvision.transforms as T
# # from dataset import GNHK_Dataset
# # from model import OCRTransformer
# # import os

# # # --- 1. Load Lexicon for Word Correction ---
# # def load_lexicon():
# #     path = "/usr/share/dict/words"
# #     if os.path.exists(path):
# #         with open(path, 'r') as f:
# #             return set(word.strip().lower() for word in f)
# #     return set()

# # lexicon = load_lexicon()
# # print(f"Loaded {len(lexicon)} words into lexicon.")

# # # --- 2. Setup ---
# # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# # characters = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!@#$%^&*()_+-=[]{};:'\",.<>?/ "
# # char_to_id = {char: i + 3 for i, char in enumerate(characters)}
# # char_to_id['<PAD>'], char_to_id['<SOS>'], char_to_id['<EOS>'] = 0, 1, 2
# # id_to_char = {i: char for char, i in char_to_id.items()}

# # model = OCRTransformer(vocab_size=len(char_to_id)).to(device)

# # # --- 3. Robust Checkpoint Loading ---
# # checkpoint_path = "checkpoints/best_ocr_model.pth"
# # checkpoint = torch.load(checkpoint_path, map_location=device)

# # if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
# #     model.load_state_dict(checkpoint['model_state_dict'])
# #     print(f"Successfully loaded Epoch {checkpoint.get('epoch')} (Loss: {checkpoint.get('loss', 0):.4f})")
# # else:
# #     model.load_state_dict(checkpoint)
# #     print("Loaded raw weights state_dict.")

# # model.eval()

# # # --- 4. Lexicon-Aided Beam Search ---
# # def beam_search_plus(img_tensor, beam_size=5, max_len=32):
# #     start_token = char_to_id['<SOS>']
# #     beams = [([start_token], 0.0)]
    
# #     with torch.no_grad():
# #         for _ in range(max_len):
# #             candidates = []
# #             for seq, score in beams:
# #                 if seq[-1] == char_to_id['<EOS>']:
# #                     candidates.append((seq, score))
# #                     continue
                
# #                 tgt_tensor = torch.LongTensor(seq).unsqueeze(0).to(device)
# #                 output = model(img_tensor, tgt_tensor)
# #                 log_probs = torch.log_softmax(output[0, -1, :], dim=-1)
                
# #                 top_v, top_i = log_probs.topk(beam_size)
# #                 for i in range(beam_size):
# #                     next_id = top_i[i].item()
# #                     next_char = id_to_char.get(next_id, "")
                    
# #                     # Partial word bonus if it looks like a real English word
# #                     current_word = "".join([id_to_char[idx] for idx in seq if idx > 2]) + next_char
# #                     bonus = 0.4 if current_word.lower() in lexicon else 0.0
                    
# #                     candidates.append((seq + [next_id], score + top_v[i].item() + bonus))
            
# #             beams = sorted(candidates, key=lambda x: x[1], reverse=True)[:beam_size]
# #             if all(s[-1] == char_to_id['<EOS>'] for s, _ in beams):
# #                 break
                
# #     return "".join([id_to_char[idx] for idx in beams[0][0] if idx > 2])

# # # --- 5. Execution ---
# # if __name__ == "__main__":
# #     transform = T.Compose([T.ToTensor(), T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
# #     dataset = GNHK_Dataset("../gnhk_lmdb/valid", transform=transform)
    
# #     print("\n--- Final Validation Test Results ---")
# #     for i in range(5):
# #         img, label = dataset[i]
# #         pred = beam_search_plus(img.unsqueeze(0).to(device))
# #         status = "✅" if pred.strip() == label.strip() else "❌"
# #         print(f"Sample {i+1} | GT: {label:12} | Pred: {pred:12} | {status}")

# import torch
# import torchvision.transforms as T
# from dataset import GNHK_Dataset
# from model import OCRTransformer
# import os

# # --- 1. Load Lexicon ---
# def load_lexicon():
#     # Standard Linux dictionary path
#     path = "/usr/share/dict/words"
#     if os.path.exists(path):
#         with open(path, 'r') as f:
#             return set(word.strip().lower() for word in f)
#     return set()

# lexicon = load_lexicon()
# print(f"Loaded {len(lexicon)} words into lexicon.")

# # --- 2. Setup ---
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# characters = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!@#$%^&*()_+-=[]{};:'\",.<>?/ "
# char_to_id = {char: i + 3 for i, char in enumerate(characters)}
# char_to_id['<PAD>'], char_to_id['<SOS>'], char_to_id['<EOS>'] = 0, 1, 2
# id_to_char = {i: char for char, i in char_to_id.items()}

# model = OCRTransformer(vocab_size=len(char_to_id)).to(device)
# model.load_state_dict(torch.load("checkpoints/best_ocr_model.pth", map_location=device))
# # if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
import torch
import lmdb
import io
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from model import OCRTransformer # Ensure this matches your model filename

# --- Setup Vocab (Must be identical to train.py) ---
chars = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ -.,'\""
vocab = {char: i + 4 for i, char in enumerate(chars)}
vocab["<PAD>"], vocab["<SOS>"], vocab["<EOS>"], vocab["<UNK>"] = 0, 1, 2, 3
id_to_char = {v: k for k, v in vocab.items() if v > 3}

class GNHK_Dataset(Dataset):
    def __init__(self, root, transform=None):
        self.env = lmdb.open(root, readonly=True, lock=False)
        with self.env.begin() as txn:
            self.nSamples = int(txn.get('num-samples'.encode()).decode())
        self.transform = transform
    def __len__(self): return self.nSamples
    def __getitem__(self, index):
        with self.env.begin() as txn:
            img = Image.open(io.BytesIO(txn.get(f'image-{index+1:09d}'.encode()))).convert('RGB')
            lbl = txn.get(f'label-{index+1:09d}'.encode()).decode()
        if self.transform: img = self.transform(img)
        return img, lbl

# --- Config ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
transform = transforms.Compose([
    transforms.Resize((64, 256)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

def run_inference():
    # 1. Load Model
    model = OCRTransformer(len(vocab)).to(device)
    checkpoint_path = "checkpoints/ocr_v2_final.pth"
    
    if not os.path.exists(checkpoint_path):
        print(f"Error: {checkpoint_path} not found. Run train.py first!")
        return

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    
    # 2. Load Validation Data
    dataset = GNHK_Dataset("../gnhk_lmdb/valid", transform)
    loader = DataLoader(dataset, batch_size=1)

    print(f"\n{'TRUTH':<18} | {'PREDICTION'}")
    print("-" * 40)

    with torch.no_grad():
        for i, (img, label) in enumerate(loader):
            img = img.to(device)
            
            # Start decoding with <SOS> (Token ID 1)
            generated = torch.full((1, 1), 1, dtype=torch.long).to(device)
            pred_str = ""
            
            for _ in range(32): # Max characters to predict
                output = model(img, generated)
                # Get the last token's logits
                next_token = torch.argmax(output[:, -1, :], dim=-1).item()
                
                if next_token == 2: # <EOS> reached
                    break
                
                if next_token > 3:
                    pred_str += id_to_char.get(next_token, "")
                
                # Append predicted token for the next step
                next_tensor = torch.tensor([[next_token]]).to(device)
                generated = torch.cat([generated, next_tensor], dim=1)

            print(f"{label[0]:<18} | {pred_str}")
            if i >= 15: break # Show first 15 results

if __name__ == "__main__":
    run_inference()