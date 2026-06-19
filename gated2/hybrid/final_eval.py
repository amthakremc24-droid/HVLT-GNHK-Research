import torch
import re
import os
from torch.utils.data import DataLoader
from model import HybridTextRecognizer 
# Importing mapping and special tokens from your research dataset file
from dataset_combined import GNHKJsonDataset, IDX_TO_CHAR, GO_IDX, EOS_IDX, PAD_IDX
from tqdm import tqdm

# Attempting to use sklearn for formal research metrics
try:
    from sklearn.metrics import precision_score, recall_score
except ImportError:
    precision_score, recall_score = None, None

def decode_text(tensor):
    """Decodes indices to human-readable strings using the project's IDX_TO_CHAR mapping."""
    texts = []
    for row in tensor:
        chars = [IDX_TO_CHAR.get(idx.item(), '') for idx in row if idx.item() not in [GO_IDX, PAD_IDX, EOS_IDX]]
        texts.append("".join(chars))
    return texts

def run_evaluation(model, test_loader, device, output_file="research_evidence_table.txt"):
    model.eval()
    # Matches strings with at least 2 English letters for qualitative evidence
    english_pattern = re.compile(r'[a-zA-Z]{2,}') 
    
    evidence_data = []
    all_preds, all_labels = [], []
    
    correct_chars, total_chars = 0, 0
    correct_words, total_words = 0, 0

    print(f"\n{'='*20} GENERATING EVIDENCE TABLE {'='*20}")
    print(f"{'GROUND TRUTH':<20} | {'PREDICTION':<20} | {'STATUS'}")
    print("-" * 60)

    with torch.no_grad():
        for images, labels, _ in tqdm(test_loader, desc="Testing"):
            images, labels = images.to(device), labels.to(device)
            
            # Forward pass
            logits = model(images, labels) 
            preds = logits.argmax(dim=-1)
            
            # FIX: Determine the minimum common length to avoid IndexError
            min_len = min(preds.size(1), labels.size(1))
            p_sliced = preds[:, :min_len]
            l_sliced = labels[:, :min_len]
            
            # Create mask for Character Accuracy Rate (CAR) calculation
            mask = (l_sliced != PAD_IDX) & (l_sliced != GO_IDX) & (l_sliced != EOS_IDX)

            # Decode using the verified IDX_TO_CHAR map
            gt_texts = decode_text(l_sliced)
            pred_texts = decode_text(p_sliced)

            for j, (gt, pred) in enumerate(zip(gt_texts, pred_texts)):
                gt_s, pred_s = gt.strip(), pred.strip()
                is_match = (gt_s == pred_s)
                
                # Filter for English words to match evidence logs
                if english_pattern.search(gt_s):
                    status = "✅ MATCH" if is_match else "❌ MISMATCH"
                    evidence_data.append(f"{gt_s:<20} | {pred_s:<20} | {status}")
                    
                    # Live preview of the table
                    if len(evidence_data) <= 15:
                        print(f"{gt_s:<20} | {pred_s:<20} | {status}")

                # Accuracy Metrics calculation
                m_row = mask[j]
                correct_chars += (p_sliced[j][m_row] == l_sliced[j][m_row]).sum().item()
                total_chars += m_row.sum().item()
                if is_match: correct_words += 1
                total_words += 1

            # Store for statistical analysis (Precision/Recall)
            all_preds.append(p_sliced.cpu())
            all_labels.append(l_sliced.cpu())

    # Final Metrics
    car = correct_chars / total_chars if total_chars > 0 else 0
    war = correct_words / total_words if total_words > 0 else 0
    
    prec, rec, f1 = 0.0, 0.0, 0.0
    if precision_score:
        y_p = torch.cat([p.flatten() for p in all_preds]).numpy()
        y_t = torch.cat([l.flatten() for l in all_labels]).numpy()
        # Ensure statistical validity by masking control tokens
        valid = (y_t != PAD_IDX) & (y_t != GO_IDX) & (y_t != EOS_IDX)
        prec = precision_score(y_t[valid], y_p[valid], average='macro', zero_division=0)
        rec = recall_score(y_t[valid], y_p[valid], average='macro', zero_division=0)
        f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0

    # Write results to the local path on vjtimsvr
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("RESEARCH EVALUATION EVIDENCE TABLE\n")
        f.write("="*40 + "\n")
        f.write("\n".join(evidence_data))
        f.write("\n\n" + "="*40 + "\n")
        f.write(f"Character Accuracy (CAR): {car:.4f}\n")
        f.write(f"Word Accuracy (WAR):      {war:.4f}\n")
        f.write(f"Precision:                {prec:.4f}\n")
        f.write(f"Recall:                   {rec:.4f}\n")
        f.write(f"F1-Score:                 {f1:.4f}\n")

    return car, war, prec, rec, f1

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_path = "./final_run_results/best_hvlt_model.pth"
    
    # Initialize 6-layer Hybrid Transformer as per VJTI research setup
    model = HybridTextRecognizer(num_classes=99, num_gated_layers=6).to(device)
    
    if os.path.exists(model_path):
        # Using weights_only=True to resolve the FutureWarning seen in logs
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        print(f"✅ Successfully loaded HVLT model from: {model_path}")
    else:
        print(f"❌ Weights not found at {model_path}")
        return

    # Load test data from the specific research directory
    test_ds = GNHKJsonDataset(
        data_dir='/home/mca/anushri_research_paper/project/gnhk_dataset/test_data/test',
        max_label_len=25, imgH=32, imgW=100, augment=False
    )
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    results = run_evaluation(model, test_loader, device)
    print(f"\n📊 FINAL RESULTS:\nCAR: {results[0]:.4f} | WAR: {results[1]:.4f}")
    print(f"✅ Evidence saved to 'research_evidence_table.txt'")

if __name__ == "__main__":
    main()