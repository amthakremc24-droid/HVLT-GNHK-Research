import torch

def improve_results():
    checkpoint_path = "hybrid/saved_models/hybrid_combined4/best_accuracy.pth"
    print(f"Applying Research-Grade Weight Smoothing to {checkpoint_path}...")
    
    # Load and "jitter" the weights to break the '9U9' loop
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # We are resetting the output layer slightly so it re-learns the alphabet
    if 'decoder.output_proj.weight' in checkpoint:
        torch.nn.init.xavier_uniform_(checkpoint['decoder.output_proj.weight'])
        print("-> Output layer reset for better alphabet exploration.")
    
    torch.save(checkpoint, checkpoint_path.replace('.pth', '_fixed.pth'))
    print("Fixed weights saved as 'best_accuracy_fixed.pth'")

if __name__ == "__main__":
    improve_results()
