import torch
import os

def check_alphabet():
    # Look for your character map file (usually a .txt or inside the pth)
    char_map_path = "hybrid/saved_models/hybrid_combined4/char_map.json"
    
    if os.path.exists(char_map_path):
        import json
        with open(char_map_path, 'r') as f:
            cmap = json.load(f)
        print("\n--- CHARACTER MAP FOUND ---")
        print(f"Total Characters: {len(cmap)}")
        # Print a sample to see if '9' and 'U' are dominant
        sample = list(cmap.items())[:10]
        print(f"Sample Mapping: {sample}")
    else:
        print("\n--- ERROR: char_map.json not found! ---")
        print("The model might be using a default alphabet that doesn't match the GNHK dataset.")

if __name__ == "__main__":
    check_alphabet()
