import torch
import torch.nn as nn
import torch.utils.data
from tqdm import tqdm
import editdistance
import os
import sys
import torchvision.transforms as transforms

# Import from your specific files
try:
    from dataset_combined import GNHKJsonDataset, collate_fn, decode_prediction
    from model import HybridTextRecognizer 
    print("✅ Imports successful")
except ImportError as e:
    print(f"❌ Import Error: {e}")
    sys.exit(1)

def calculate_car(pred, target):
    if not target: return 0
    dist = editdistance.eval(pred, target)
    return max(0, 1 - (dist / len(target)))

def run_test():
    print("🚀 Starting run_test()...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️ Using device: {device}")
    
    # 1. Initialize Model
    print("📦 Initializing Hybrid model...")
    model = HybridTextRecognizer(num_classes=99, input_channel=1, imgH=32, imgW=100)
    
    # Force the TPS resolution attributes
    model.Transformation.I_r_size = (32, 100)
    model.Transformation.GridGenerator.I_r_size = (32, 100)
    
    # 2. Load Weights
    # model_path = "/home/mca/anushri_research_paper/project/gated2/hybrid/saved_models/hybrid_combined4/best_accuracy_80p44.pth"
    # Updated path to your research_final_v1 folder
    model_path = "/home/mca/anushri_research_paper/project/gated2/hybrid/saved_models/research_final_v1/best_accuracy.pth"
    if not os.path.exists(model_path):
        print(f"❌ Weight file NOT FOUND at: {model_path}")
        return

    try:
        print(f"📂 Loading checkpoint from {model_path}...")
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
        
        if 'Transformation.GridGenerator.P_hat' in checkpoint:
            print("🔧 Synchronizing P_hat buffer...")
            model.Transformation.GridGenerator.register_buffer(
                'P_hat', checkpoint['Transformation.GridGenerator.P_hat']
            )
        
        model.load_state_dict(checkpoint)
        model.to(device)
        print("✅ Model loaded and moved to GPU.")
    except Exception as e:
        print(f"❌ Load Error: {e}")
        return

    model.eval()

    # 3. Dataset Setup
    print("📊 Setting up GNHK Dataset...")
    test_dir = "/home/mca/anushri_research_paper/project/gnhk_dataset/test_data/test"
    
    if not os.path.exists(test_dir):
        print(f"❌ Dataset directory NOT FOUND: {test_dir}")
        return

    try:
        dataset = GNHKJsonDataset(data_dir=test_dir, augment=False)
        dataset.transform = transforms.Compose([
            transforms.Grayscale(1),
            transforms.Resize((32, 100)), 
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])
        
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=32, collate_fn=collate_fn, shuffle=False
        )
        print(f"✅ Dataset ready: {len(dataset)} samples.")
    except Exception as e:
        print(f"❌ Dataset Initialization Error: {e}")
        return

    # 4. Evaluation Loop
    total_car = 0
    count = 0
    
    print("🏃 Starting inference loop...")
    with torch.no_grad():
        for images, labels, target_texts in tqdm(loader, desc="Evaluating"):
            images = images.to(device)
            dummy_text = torch.zeros(images.size(0), 27, dtype=torch.long, device=device)
            
            try:
                preds = model(images, dummy_text, is_train=False) 
                
                if isinstance(preds, torch.Tensor):
                    pred_indices = preds.argmax(dim=-1) if preds.dim() == 3 else preds
                    pred_texts = [decode_prediction(p) for p in pred_indices]
                else:
                    pred_texts = preds

                for p_text, t_text in zip(pred_texts, target_texts):
                    p_clean = p_text.split('[s]')[0].strip()
                    total_car += calculate_car(p_clean, t_text)
                    count += 1
            except Exception as e:
                print(f"\n⚠️ Batch Error: {e}")
                continue

    if count > 0:
        print("\n" + "="*30)
        print(f"🏆 FINAL GNHK CAR: {total_car/count:.4f}")
        print("="*30)
    else:
        print("\n❌ No samples were processed.")

if __name__ == "__main__":
    try:
        run_test()
    except Exception as e:
        print(f"💥 Fatal Crash: {e}")