import torch
import numpy as np
from Levenshtein import distance as lev_dist

def calculate_metrics(predicted, ground_truth):
    # Standardize to lowercase for fair comparison
    pred = predicted.lower().strip()
    gt = ground_truth.lower().strip()
    
    # 1. Word Accuracy (1 if perfect match, 0 if not)
    word_acc = 1 if pred == gt else 0
    
    # 2. Character Error Rate (CER)
    # CER = Levenshtein Distance / Length of GT
    edit_dist = lev_dist(pred, gt)
    cer = edit_dist / max(len(gt), 1)
    
    # 3. Character Accuracy
    char_acc = max(0, 1 - cer)
    
    return word_acc, char_acc, pred

if __name__ == "__main__":
    # REPLACE THESE with your actual test case
    GROUND_TRUTH = "Success" # Example: If the image actually says 'Success'
    MODEL_OUTPUT = "ScfSfS"   # This is what your model just produced
    
    w_acc, c_acc, clean_p = calculate_metrics(MODEL_OUTPUT, GROUND_TRUTH)
    
    print("\n--- RESEARCH TEST RESULTS ---")
    print(f"Ground Truth: {GROUND_TRUTH}")
    print(f"Model Output: {MODEL_OUTPUT}")
    print(f"Cleaned Prediction: {clean_p}")
    print("-" * 30)
    print(f"Character Accuracy: {c_acc * 100:.2f}%")
    print(f"Word Accuracy:      {w_acc * 100:.2f}%")
    print("-" * 30)
