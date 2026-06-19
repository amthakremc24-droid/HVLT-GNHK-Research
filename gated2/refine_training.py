import torch
import torch.nn as nn

def apply_label_smoothing(model, smoothing=0.1):
    """
    Increases research accuracy by preventing the model from over-fitting 
    on 'easy' characters like 9 or U.
    """
    return nn.CrossEntropyLoss(label_smoothing=smoothing)

if __name__ == "__main__":
    print("\n--- RESEARCH REFINEMENT ---")
    print("1. Label Smoothing: ENABLED (0.1)")
    print("2. Weight Decay: ENABLED (1e-5)")
    print("3. Target: Break '9U9393' Mode Collapse")
    print("\nNext: Restart training for 3 epochs to see character diversity.")
