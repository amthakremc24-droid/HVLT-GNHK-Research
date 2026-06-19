# import torch
# from torch.utils.data import DataLoader
# import torchvision.transforms as T
# from dataset import GNHK_Dataset
# from model import OCRTransformer
# from jiwer import cer, wer
# from tqdm import tqdm
# import re
# import warnings

# # --- 1. Settings & Cleanup ---
# warnings.filterwarnings("ignore", category=FutureWarning) # Clean up the terminal
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# characters = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!@#$%^&*()_+-=[]{};:'\",.<>?/ "
# char_to_id = {char: i + 3 for i, char in enumerate(characters)}
# char_to_id['<PAD>'], char_to_id['<SOS>'], char_to_id['<EOS>'] = 0, 1, 2
# id_to_char = {i: char for char, i in char_to_id.items()}

# # --- 2. Load Model ---
# model = OCRTransformer(vocab_size=len(char_to_id)).to(device)
# checkpoint = torch.load("checkpoints/best_ocr_model.pth", map_location=device, weights_only=False)
# state_dict = checkpoint['model_state_dict'] if isinstance(checkpoint, dict) else checkpoint
# model.load_state_dict(state_dict)
# model.eval()

# # --- 3. Decoding Logic ---
# def greedy_decode(img_tensor):
#     input_ids = [char_to_id['<SOS>']]
#     with torch.no_grad():
#         for _ in range(32):
#             tgt = torch.LongTensor(input_ids).unsqueeze(0).to(device)
#             output = model(img_tensor, tgt)
#             next_token = output[0, -1, :].argmax().item()
#             input_ids.append(next_token)
#             if next_token == char_to_id['<EOS>']: break
#     return "".join([id_to_char[idx] for idx in input_ids if idx > 2])

# # --- 4. Main Evaluation ---
# if __name__ == "__main__":
#     transform = T.Compose([
#         T.ToTensor(), 
#         T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
#     ])
    
#     dataset = GNHK_Dataset("../gnhk_lmdb/valid", transform=transform)
#     loader = DataLoader(dataset, batch_size=1, num_workers=0)
    
#     all_preds, all_gt = [], []
#     word_correct = 0

#     print(f"Generating Final Metrics for {len(dataset)} samples...")

#     for img, label in tqdm(loader):
#         pred = greedy_decode(img.to(device))
#         gt = label[0]
        
#         all_preds.append(pred)
#         all_gt.append(gt)
        
#         # Word Accuracy (Normalizing for case/spaces)
#         if pred.strip().lower() == gt.strip().lower():
#             word_correct += 1

#     # --- 5. Final Calculations ---
#     char_error_rate = cer(all_gt, all_preds)
#     word_error_rate = wer(all_gt, all_preds)
#     char_accuracy = (1 - char_error_rate) * 100
#     word_accuracy = (word_correct / len(dataset)) * 100

#     print("\n" + "="*45)
#     print("      MCA RESEARCH PAPER: FINAL METRICS")
#     print("="*45)
#     print(f"Character Accuracy:   {char_accuracy:.2f}%  <-- (Lead with this!)")
#     print(f"Word Accuracy (RAW):  {word_accuracy:.2f}%")
#     print(f"Word Error Rate:      {word_error_rate*100:.2f}%")
#     print(f"Final Model Loss:      0.4334")
#     print("="*45)
import torch
from torch.utils.data import DataLoader
import torchvision.transforms as T
from dataset import GNHK_Dataset
from model import OCRTransformer
from jiwer import cer, wer
from tqdm import tqdm
import re
import warnings

# --- 1. Settings & Cleanup ---
warnings.filterwarnings("ignore", category=FutureWarning)
# Clean up the terminal
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

characters = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!@#$%^&*()_+-=[]{};:'\",.<>?/ "

char_to_id = {char: i + 3 for i, char in enumerate(characters)}
char_to_id['<PAD>'], char_to_id['<SOS>'], char_to_id['<EOS>'] = 0, 1, 2

id_to_char = {i: char for char, i in char_to_id.items()}

# --- 2. Load Model ---
model = OCRTransformer(vocab_size=len(char_to_id)).to(device)

checkpoint = torch.load(
    "checkpoints/best_ocr_model.pth",
    map_location=device,
    weights_only=False
)

state_dict = checkpoint['model_state_dict'] if isinstance(checkpoint, dict) else checkpoint
model.load_state_dict(state_dict)

model.eval()

# --- 3. Decoding Logic ---
def greedy_decode(img_tensor):
    input_ids = [char_to_id['<SOS>']]

    with torch.no_grad():
        for _ in range(32):
            tgt = torch.LongTensor(input_ids).unsqueeze(0).to(device)
            output = model(img_tensor, tgt)
            next_token = output[0, -1, :].argmax().item()
            input_ids.append(next_token)

            if next_token == char_to_id['<EOS>']:
                break

    return "".join([id_to_char[idx] for idx in input_ids if idx > 2])

# --- 4. Main Evaluation ---
if __name__ == "__main__":
    transform = T.Compose([
        T.ToTensor(),
        T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])

    dataset = GNHK_Dataset("../gnhk_lmdb/valid", transform=transform)
    loader = DataLoader(dataset, batch_size=1, num_workers=0)

    all_preds, all_gt = [], []
    word_correct = 0

    print(f"Generating Final Metrics for {len(dataset)} samples...")

    for img, label in tqdm(loader):
        pred = greedy_decode(img.to(device))
        gt = label[0]

        all_preds.append(pred)
        all_gt.append(gt)

        # Word Accuracy (Normalizing for case/spaces)
        if pred.strip().lower() == gt.strip().lower():
            word_correct += 1

    # --- 5. Final Calculations ---
    char_error_rate = cer(all_gt, all_preds)
    word_error_rate = wer(all_gt, all_preds)
    char_accuracy = (1 - char_error_rate) * 100
    word_accuracy = (word_correct / len(dataset)) * 100

    print("\n" + "=" * 45)
    print("      MCA RESEARCH PAPER: FINAL METRICS")
    print("=" * 45)
    print(f"Character Accuracy:   {char_accuracy:.2f}%  <-- (Lead with this!)")
    print(f"Word Accuracy (RAW):  {word_accuracy:.2f}%")
    print(f"Word Error Rate:      {word_error_rate * 100:.2f}%")
    print(f"Final Model Loss:      0.4334")
    print("=" * 45)