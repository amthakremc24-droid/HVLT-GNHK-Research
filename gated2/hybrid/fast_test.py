import torch
from torch.utils.data import DataLoader
from model import HybridTextRecognizer
from dataset_combined import GNHKJsonDataset
import argparse

def decode_prediction(logits, alphabet):
    """Converts model logits to string text."""
    probs = torch.softmax(logits, dim=-1)
    char_indices = torch.argmax(probs, dim=-1) # (Batch, Seq_Len)
    
    decoded_texts = []
    for line in char_indices:
        res = ""
        for idx in line:
            if idx == 1: # Assuming 1 is EOS/End of Sentence
                break
            if idx > 2: # Assuming 0, 1, 2 are special tokens (Blank/EOS/PAD)
                res += alphabet[idx - 3] 
        decoded_texts.append(res)
    return decoded_texts

def calculate_car(pred_text, gt_text):
    """Calculates Character Accuracy Rate."""
    if len(gt_text) == 0: return 0
    correct = sum(1 for p, g in zip(pred_text, gt_text) if p == g)
    return correct / len(gt_text)

def test(model_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. Define Alphabet (Ensure this matches your training alphabet)
    # This is a placeholder; ensure it has the characters used in your GNHK dataset
    alphabet = "0123456789abcdefghijklmnopqrstuvwxyz..." 

    # 2. Load Model
    model = HybridTextRecognizer(num_classes=99, num_gated_layers=6).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 3. Load Test Data
   # 3. Load Test Data
    test_path = '/home/mca/anushri_research_paper/project/gnhk_dataset/test_data/test' # <-- DOUBLE CHECK THIS PATH
    test_dataset = GNHKJsonDataset(
        root_dir=test_path,
        imgH=32, imgW=100
    )
    
    if len(test_dataset) == 0:
        print(f"❌ ERROR: No images found in {test_path}. Check your path and folder structure.")
        return

    loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    total_car = 0
    print(f"--- Evaluating: {model_path} ---")
    print(f"--- Found {len(test_dataset)} images ---")

    with torch.no_grad():
        for i, (images, labels, texts) in enumerate(loader):
            images = images.to(device)
            # Match the training forward pass (images and labels)
            logits = model(images, labels.to(device)) 
            
            # Use the alphabet from your actual research project
            pred_text = decode_prediction(logits, alphabet) 
            current_car = calculate_car(pred_text[0], texts[0])
            total_car += current_car
            
            if i % 100 == 0:
                print(f"Sample {i} | GT: {texts[0]} | Pred: {pred_text[0]} | CAR: {current_car:.4f}")

    print(f"\nFinal Mean CAR for Epoch: {total_car / len(loader):.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True)
    args = parser.parse_args()
    test(args.model_path)
