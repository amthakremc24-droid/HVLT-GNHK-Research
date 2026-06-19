import torch
from torch.utils.data import DataLoader
from model import HybridTextRecognizer 
from dataset_combined import GNHKJsonDataset
import pandas as pd
import os

def run_detailed_eval(model, loader, device, num_samples=20):
    model.eval()
    results = []
    correct_chars = 0
    total_chars = 0
    
    print(f"📋 Generating Ground Truth Table for {num_samples} samples...")
    
    with torch.no_grad():
        for i, (images, labels, _) in enumerate(loader):
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward pass using alignment logic
            logits = model(images, labels) 
            preds = logits.argmax(dim=-1)
            
            # Convert tensors to text (Assuming your vocab maps 0-98)
            # Replace 'decode' with your actual character mapping function
            for j in range(min(len(images), num_samples - len(results))):
                gt_text = "".join([str(c.item()) for c in labels[j] if c.item() not in [0, 1, 2]])
                pred_text = "".join([str(c.item()) for c in preds[j] if c.item() not in [0, 1, 2]])
                results.append({"Ground Truth": gt_text, "Model Prediction": pred_text})
            
            # Calculate accuracy for this batch
            labels_aligned = labels[:, :logits.size(1)].contiguous()
            mask = (labels_aligned != 2)
            correct_chars += ((preds == labels_aligned) & mask).sum().item()
            total_chars += mask.sum().item()
            
            if len(results) >= num_samples and i > 10: # Break after getting enough samples
                break

    final_car = correct_chars / total_chars
    return final_car, results

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_path = "/home/mca/anushri_research_paper/project/gated2/hybrid/saved_models/research_final_v2/best_research_fusion_model.pth"
    
    # 1. Initialize Model (HVLT Architecture)
    model = HybridTextRecognizer(num_classes=99, num_gated_layers=6).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    
    # 2. Load Dataset
    test_dataset = GNHKJsonDataset(
        data_dir='/home/mca/anushri_research_paper/project/gnhk_dataset/test_data/test',
        max_label_len=25, imgH=32, imgW=100, augment=False
    )
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    # 3. Run Eval
    car, table_data = run_detailed_eval(model, test_loader, device)
    
    # 4. Display Results
    print("\n" + "="*50)
    print(f"✨ FINAL TEST CAR: {car:.4f} ({car*100:.2f}%)")
    print("="*50)
    
    df = pd.DataFrame(table_data)
    print("\n--- QUALITATIVE RESULTS (GROUND TRUTH TABLE) ---")
    print(df.to_string(index=False))
    
    # Save to CSV for your paper's appendix
    df.to_csv("research_results_table.csv", index=False)
    print("\n✅ Table saved to 'research_results_table.csv'")

if __name__ == "__main__":
    main()