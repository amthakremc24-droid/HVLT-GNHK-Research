import torch
import os
from model import HybridTextRecognizer 
from dataset_combined import get_dataloaders, IDX_TO_CHAR, PAD_IDX

def run_final_test():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. Path to your best weights from Epoch 2
    checkpoint_path = '/home/mca/anushri_research_paper/project/gated2/hybrid/final_run_results/best_hvlt_model.pth'
    
    model = HybridTextRecognizer(num_classes=99).to(device)
    
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        print(f"✅ Loaded Best Model Weights: {checkpoint_path}")
    else:
        print("❌ Error: Checkpoint file not found!")
        return

    # 2. Configure paths to your ACTUAL TEST DATA
    root_dir = '/home/mca/anushri_research_paper/project/recognition/gnhk_lmdb'
    # Updated to your specific test directory
    gnhk_test_dir = '/home/mca/anushri_research_paper/project/gnhk_dataset/test_data/test' 

    # We use the second loader (val_loader) from the factory as our test_loader
    _, test_loader = get_dataloaders(
        root_dir=root_dir,
        gnhk_train_dir=gnhk_test_dir, 
        batch_size=32,
        num_workers=4
    )

    # 3. Evaluation Loop
    model.eval()
    total_correct_chars, total_chars = 0, 0
    total_correct_words, total_words = 0, 0
    
    print(f"🚀 Running Final Test on: {gnhk_test_dir}")

    with torch.no_grad():
        for images, labels, gt_texts in test_loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images, labels) 
            preds = logits.argmax(dim=-1)

            # CAR Calculation
            labels_aligned = labels[:, :logits.size(1)].contiguous()
            mask = (labels_aligned != PAD_IDX)
            total_correct_chars += ((preds == labels_aligned) & mask).sum().item()
            total_chars += mask.sum().item()

            # WAR Calculation
            for j in range(len(images)):
                pred_indices = preds[j].tolist()
                # Remove <GO>(0), <EOS>(1), <PAD>(2) for clean string comparison
                pred_text = "".join([IDX_TO_CHAR[idx] for idx in pred_indices if idx not in [0, 1, 2]])
                
                if gt_texts[j].strip() == pred_text.strip():
                    total_correct_words += 1
                total_words += 1

    # 4. Reporting
    test_car = total_correct_chars / total_chars if total_chars > 0 else 0
    test_war = total_correct_words / total_words if total_words > 0 else 0

    print("\n" + "="*45)
    print("🏆 OFFICIAL TEST SET RESULTS (Epoch 2)")
    print(f"Test CAR: {test_car*100:.2f}%")
    print(f"Test WAR: {test_war*100:.2f}%")
    print("="*45)

if __name__ == "__main__":
    run_final_test()