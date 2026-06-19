import os
import json
import torch
from sota_test import SOTAPipeline  # Use the pipeline we built earlier
from evaluate_gnhk import levenshtein_distance

# Configuration
WEIGHTS = "/home/mca/anushri_research_paper/project/gated2/hybrid/saved_models/hybrid_combined4/best_accuracy.pth"
DATA_DIR = "/home/mca/anushri_research_paper/project/gnhk_dataset/test_data/test/"

def main():
    # Load the model once
    engine = SOTAPipeline(WEIGHTS)
    all_accuracies = []
    
    # Get all JSON/Image pairs
    files = [f for f in os.listdir(DATA_DIR) if f.endswith('.json')]
    print(f"Testing {len(files)} files...\n")

    for f_name in files[:5]: # Start with a small batch of 5
        json_path = os.path.join(DATA_DIR, f_name)
        img_path = json_path.replace('.json', '.jpg') # Matches json to image
        
        if not os.path.exists(img_path): continue
        
        # 1. Get Prediction from your Model
        prediction = engine.predict(img_path)
        
        # 2. Get Ground Truth from JSON
        with open(json_path, 'r') as f:
            data = json.load(f)
            gt = " ".join([item.get('text', '') for item in data]) if isinstance(data, list) else data.get('text', '')

        # 3. Calculate Accuracy
        dist = levenshtein_distance(prediction.lower(), gt.lower())
        acc = max(0, 1 - (dist / max(len(gt), 1)))
        all_accuracies.append(acc)
        
        print(f"[{f_name}]")
        print(f"  GT:   {gt}")
        print(f"  PRED: {prediction}")
        print(f"  ACC:  {acc*100:.2f}%\n")

    if all_accuracies:
        print("="*30)
        print(f"MEAN ACCURACY: {sum(all_accuracies)/len(all_accuracies)*100:.2f}%")
        print("="*30)

if __name__ == "__main__":
    main()
