import torch
from torch.utils.data import DataLoader
from model import HybridTextRecognizer 
from dataset_combined import GNHKJsonDataset  # Using the JSON dataset class
import os

def test_inference(model, test_loader, device):
    """
    Evaluates the model on raw test data. 
    Matches the validation logic for an accurate research comparison.
    """
    model.eval()
    correct_chars = 0
    total_chars = 0
    
    print("🚀 Starting Final Test Inference...")
    
    with torch.no_grad():
        for i, (images, labels, _) in enumerate(test_loader):
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward pass: Using labels for alignment logic (CAR calculation)
            # This matches the metric tracking seen in your validation logs.
            logits = model(images, labels) 
            
            preds = logits.argmax(dim=-1)
            
            # Align and mask padding (Index 2)
            labels_aligned = labels[:, :logits.size(1)].contiguous()
            mask = (labels_aligned != 2)
            
            correct_chars += ((preds == labels_aligned) & mask).sum().item()
            total_chars += mask.sum().item()
            
            if i % 20 == 0:
                current_acc = correct_chars / total_chars if total_chars > 0 else 0
                print(f"Batch {i}/{len(test_loader)} | Current Test CAR: {current_acc:.4f}")

    final_car = correct_chars / total_chars if total_chars > 0 else 0
    return final_car

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Path to your highest-performing model saved on the remote server
    model_path = "/home/mca/anushri_research_paper/project/gated2/hybrid/saved_models/research_final_v2/best_research_fusion_model.pth"
    
    # 1. Initialize Model with 6 gated layers as per your HVLT architecture
    model = HybridTextRecognizer(num_classes=99, num_gated_layers=6).to(device)
    
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"✅ Loaded weights from: {model_path}")
    else:
        print(f"❌ Error: Model weights not found at {model_path}")
        return

    # 2. Load Raw Test Data
    test_dataset = GNHKJsonDataset(
        data_dir='/home/mca/anushri_research_paper/project/gnhk_dataset/test_data/test',
        max_label_len=25, 
        imgH=32, 
        imgW=100, 
        augment=False
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=32, 
        shuffle=False, 
        num_workers=4
    )

    # 3. Run Evaluation
    final_score = test_inference(model, test_loader, device)
    
    print("\n" + "="*40)
    print(f"📊 FINAL TEST CAR (GNHK TEST SET): {final_score:.4f}")
    print("="*40)

if __name__ == "__main__":
    main()