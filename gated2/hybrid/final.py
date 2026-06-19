import torch
from model import HybridTextRecognizer 
from dataset_combined import get_dataloaders, IDX_TO_CHAR, PAD_IDX

def run_final_test(checkpoint_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. Initialize Model
    model = HybridTextRecognizer(num_classes=99).to(device)
    
    # 2. Load Epoch 2 Weights
    print(f"🔄 Loading weights from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    # If saved as a full state dict, use: checkpoint['model_state_dict']
    model.load_state_dict(checkpoint) 
    model.eval()

    # 3. Load Validation/Test Data
    root_dir = '/home/mca/anushri_research_paper/project/recognition/gnhk_lmdb'
    gnhk_json_dir = '/home/mca/anushri_research_paper/project/gnhk_dataset/train_data/train'
    _, val_loader = get_dataloaders(root_dir=root_dir, gnhk_train_dir=gnhk_json_dir, batch_size=32)

    total_correct_chars = 0
    total_chars = 0
    total_correct_words = 0
    total_words = 0

    print("🚀 Running Inference...")
    with torch.no_grad():
        for images, labels, gt_texts in val_loader:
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
                pred_text = "".join([IDX_TO_CHAR[idx] for idx in pred_indices if idx not in [0, 1, 2]])
                
                if gt_texts[j].strip() == pred_text.strip():
                    total_correct_words += 1
                total_words += 1

    final_car = total_correct_chars / total_chars
    final_war = total_correct_words / total_words

    print("\n" + "="*40)
    print(f"📊 FINAL TEST RESULTS (Based on Epoch 2)")
    print(f"CAR: {final_car:.4f} ({final_car*100:.2f}%)")
    print(f"WAR: {final_war:.4f} ({final_war*100:.2f}%)")
    print("="*40)

if __name__ == "__main__":
    # Ensure this path matches where your Epoch 2 .pth file is saved
    run_final_test('/home/mca/anushri_research_paper/project/gated2/hybrid/saved_models/research_final_v2/fusion_stable_epoch_2.pth')