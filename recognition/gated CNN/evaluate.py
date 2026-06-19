# # import torch
# # import torchvision.transforms as T
# # from dataset import GNHK_Dataset
# # from model import OCRTransformer
# # from jiwer import cer, wer
# # from tqdm import tqdm

# # def evaluate():
# #     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
# #     # This specific string + PAD (0) = 92 Total.
# #     characters = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!@#$%^&*()_+-=[]{};:'\",.<>?/ "
# #     char_to_id = {char: i + 1 for i, char in enumerate(characters)}
# #     char_to_id['<PAD>'] = 0
# #     id_to_char = {i: char for char, i in char_to_id.items()}

# #     model = OCRTransformer(vocab_size=92).to(device)
    
# #     # Load your best checkpoint
# #     checkpoint = torch.load("checkpoints/best_ocr_model.pth", map_location=device)
# #     state_dict = checkpoint['model_state_dict'] if isinstance(checkpoint, dict) else checkpoint
# #     model.load_state_dict(state_dict)
# #     model.eval()

# #     transform = T.Compose([
# #         T.Resize((64, 256)),
# #         T.ToTensor(),
# #         T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
# #     ])
    
# #     # Ensure this points to your validation LMDB
# #     dataset = GNHK_Dataset("../gnhk_lmdb/valid", transform=transform)
# #     loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False)

# #     all_preds, all_gt = [], []
    
# #     print("--- Running Evaluation ---")
# #     with torch.no_grad():
# #         for imgs, labels in tqdm(loader):
# #             logits = model(imgs.to(device))
# #             # Greedy Decode
# #             preds = torch.argmax(logits, dim=2)
            
# #             for i in range(preds.size(0)):
# #                 raw_indices = preds[i].cpu().numpy()
# #                 pred_str, prev = "", -1
# #                 for idx in raw_indices:
# #                     if idx != 0 and idx != prev: # CTC rules
# #                         pred_str += id_to_char.get(idx, "")
# #                     prev = idx
                
# #                 all_preds.append(pred_str.strip())
# #                 all_gt.append(labels[i].strip())

# #     w_acc = (1 - wer(all_gt, all_preds)) * 100
# #     c_acc = (1 - cer(all_gt, all_preds)) * 100
    
# #     print(f"\n✅ Restore Successful!")
# #     print(f"Word Accuracy: {w_acc:.2f}%")
# #     print(f"Char Accuracy: {c_acc:.2f}%")

# # if __name__ == "__main__":
# #     evaluate()
# import torch
# import torch.nn.functional as F

# def improved_beam_search(model, img, beam_size=5, max_len=32):
#     model.eval()
#     device = img.device
    
#     # 1. Initialize beams: (score, sequence_tensor)
#     # Start with the <SOS> token (id=1)
#     beams = [(0.0, torch.tensor([[1]], device=device))] 

#     with torch.no_grad():
#         for _ in range(max_len):
#             new_candidates = []
            
#             for score, seq in beams:
#                 # Stop expanding this beam if it already hit <EOS> (id=2)
#                 if seq[0, -1].item() == 2:
#                     new_candidates.append((score, seq))
#                     continue

#                 # 2. Get model predictions for the current sequence
#                 # Note: Ensure your model(img, seq) returns logits for the last token
#                 logits = model(img, seq)[:, -1, :] 
#                 log_probs = F.log_softmax(logits, dim=-1)

#                 # 3. Get top K next tokens
#                 top_log_probs, top_indices = log_probs.topk(beam_size)

#                 for i in range(beam_size):
#                     next_token = top_indices[0, i].unsqueeze(0).unsqueeze(0)
#                     next_score = score + top_log_probs[0, i].item()
                    
#                     # Create new sequence by appending the token
#                     new_seq = torch.cat([seq, next_token], dim=1)
#                     new_candidates.append((next_score, new_seq))

#             # 4. Prune: Keep only the top 'beam_size' candidates across all expansions
#             beams = sorted(new_candidates, key=lambda x: x[0], reverse=True)[:beam_size]

#             # If the highest probability beam is finished, we can stop
#             if beams[0][1][0, -1].item() == 2:
#                 break

#     # Final best sequence (remove special tokens for accuracy calculation)
#     best_seq = beams[0][1][0].tolist()
#     return "".join([id_to_char.get(i, "") for i in best_seq if i > 3])
"""
evaluate.py  —  Final Evaluation for Paper
Prints: Character Accuracy, Word Accuracy, CER, WER
"""

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import (GNHK_Dataset, collate_fn, VOCAB_SIZE,
                     IDX2CHAR, SOS_TOKEN, EOS_TOKEN, PAD_TOKEN)
from model import OCRTransformer

# ── Config ────────────────────────────────────────────────────
CKPT    = "checkpoints/best_model.pth"
VAL_ROOT = "../gnhk_lmdb/valid"
device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Load model ────────────────────────────────────────────────
model = OCRTransformer(vocab_size=VOCAB_SIZE).to(device)
ckpt  = torch.load(CKPT, map_location=device, weights_only=False)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
print(f"Loaded checkpoint — Ep {ckpt['epoch']} | "
      f"WordAcc {ckpt['word_acc']*100:.2f}%")

# ── Data ──────────────────────────────────────────────────────
val_ds     = GNHK_Dataset(VAL_ROOT, augment=False)
val_loader = DataLoader(val_ds, batch_size=16, shuffle=False,
                        collate_fn=collate_fn, num_workers=4)

# ── Helpers ───────────────────────────────────────────────────
def ids_to_str(ids):
    chars = []
    for idx in ids:
        if idx == EOS_TOKEN: break
        if idx not in (PAD_TOKEN, SOS_TOKEN):
            chars.append(IDX2CHAR.get(idx, ""))
    return "".join(chars)

def levenshtein(s, t):
    dp = list(range(len(t) + 1))
    for i, cs in enumerate(s):
        ndp = [i + 1]
        for j, ct in enumerate(t):
            ndp.append(min(dp[j+1]+1, ndp[j]+1, dp[j]+(0 if cs==ct else 1)))
        dp = ndp
    return dp[-1]

# ── Evaluate ──────────────────────────────────────────────────
all_preds, all_gt = [], []

print(f"\nEvaluating {len(val_ds)} samples …")
for imgs, tgt_in, tgt_out, label_texts in tqdm(val_loader):
    imgs = imgs.to(device)
    B    = imgs.size(0)

    with torch.no_grad():
        memory = model.encode(imgs)
        dec    = torch.full((B, 1), SOS_TOKEN, dtype=torch.long, device=device)
        for _ in range(32):
            out      = model.decode(memory, dec)
            next_tok = out[:, -1, :].argmax(-1, keepdim=True)
            dec      = torch.cat([dec, next_tok], dim=1)
            if (next_tok == EOS_TOKEN).all():
                break

    for b in range(B):
        all_preds.append(ids_to_str(dec[b, 1:].tolist()))
    all_gt.extend(label_texts)

# ── Metrics ───────────────────────────────────────────────────
cer_err = cer_len = 0
wer_err = wer_len = 0
word_ok = 0

for p, g in zip(all_preds, all_gt):
    cer_err += levenshtein(p, g)
    cer_len += max(len(g), 1)
    if p.strip().lower() == g.strip().lower():
        word_ok += 1
    pw, gw = p.strip().split(), g.strip().split()
    wer_err += levenshtein(pw, gw)
    wer_len += max(len(gw), 1)

cer      = cer_err / cer_len
wer      = wer_err / wer_len
char_acc = (1 - cer) * 100
word_acc = word_ok / len(all_gt) * 100

print("\n" + "═"*50)
print("   GNHK  —  GatedCNN-Transformer  RESULTS")
print("═"*50)
print(f"  Character Accuracy : {char_acc:.2f}%   ← lead metric")
print(f"  Character Error Rate: {cer*100:.2f}%")
print(f"  Word Accuracy       : {word_acc:.2f}%")
print(f"  Word Error Rate     : {wer*100:.2f}%")
print("═"*50)

# Sample predictions
print("\nSample Predictions:")
for p, g in zip(all_preds[:10], all_gt[:10]):
    mark = "✅" if p.strip().lower() == g.strip().lower() else "❌"
    print(f"  GT: {g:20s} | Pred: {p:20s} {mark}")
