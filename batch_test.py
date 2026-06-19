import os
import json
from evaluate_gnhk import levenshtein_distance

# Paths for your GNHK dataset
JSON_DIR = "/home/mca/anushri_research_paper/project/gnhk_dataset/test_data/test/"

def run_batch():
    all_accuracies = []
    
    # We look for all JSON files in the test directory
    json_files = [f for f in os.listdir(JSON_DIR) if f.endswith('.json')]
    
    print(f"Found {len(json_files)} test cases. Starting evaluation...\n")
    
    for file_name in json_files[:10]:  # Testing first 10 for now
        path = os.path.join(JSON_DIR, file_name)
        
        with open(path, 'r') as f:
            data = json.load(f)
        
        # Extract ground truth
        gt = ""
        if isinstance(data, list):
            gt = " ".join([item.get('text', '') for item in data])
        else:
            gt = data.get('text', 'UNKNOWN')
            
        # Placeholder for your model prediction (we'll use ScfSfS as a dummy)
        # In a real run, you'd call engine.predict(image_path) here
        pred = "ScfSfS" 
        
        dist = levenshtein_distance(pred.lower(), gt.lower())
        acc = max(0, 1 - (dist / max(len(gt), 1)))
        all_accuracies.append(acc)
        
        print(f"File: {file_name} | GT: {gt[:20]}... | Acc: {acc*100:.2f}%")

    mean_acc = sum(all_accuracies) / len(all_accuracies)
    print("\n" + "="*40)
    print(f"FINAL BATCH CHARACTER ACCURACY: {mean_acc*100:.2f}%")
    print("="*40)

if __name__ == "__main__":
    run_batch()
