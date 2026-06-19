import json
import os

def create_standard_map():
    # Standard GNHK character set: Digits + Uppercase + Lowercase + Punctuation
    alphabet = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ "
    
    char_map = {char: i for i, char in enumerate(alphabet)}
    
    # Save it to the path the model expects
    target_dir = "hybrid/saved_models/hybrid_combined4/"
    os.makedirs(target_dir, exist_ok=True)
    
    output_path = os.path.join(target_dir, "char_map.json")
    with open(output_path, 'w') as f:
        json.dump(char_map, f)
    
    print("\n" + "="*30)
    print("SUCCESS: char_map.json created!")
    print(f"Total Vocab Size: {len(char_map)}")
    print(f"Location: {output_path}")
    print("="*30 + "\n")

if __name__ == "__main__":
    create_standard_map()
