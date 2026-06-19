import torch
import os

def inspect_model():
    # The path to your 80% accuracy weights
    path = "hybrid/saved_models/hybrid_combined4/best_accuracy.pth"
    
    if not os.path.exists(path):
        print(f"Error: Could not find weights at {path}")
        return

    print(f"--- Inspecting: {path} ---")
    checkpoint = torch.load(path, map_location='cpu')
    
    # 1. Check for stored character maps
    if 'char_map' in checkpoint:
        print("\n✅ Found Character Map in .pth!")
        print(checkpoint['char_map'])
    
    # 2. Check for 'CHARS' string in saved metadata
    elif 'opt' in checkpoint and hasattr(checkpoint['opt'], 'character'):
        print("\n✅ Found Alphabet in Training Options!")
        print(checkpoint['opt'].character)
        
    # 3. Check for 'CHARS' in a simple dictionary format
    elif 'chars' in checkpoint:
        print("\n✅ Found 'chars' list!")
        print(checkpoint['chars'])
        
    else:
        print("\n❌ No map found inside the file.")
        print("This means the model relies ENTIRELY on the 'CHARS' variable in your script.")
        print("Check your original training script for a line like: CHARS = '...' ")

if __name__ == "__main__":
    inspect_model()