import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from model import HVLTModel
from dataset import GNHKDataset
from engine import Tokenizer, train_one_epoch, evaluate_accuracy

# --- Configuration ---
LMDB_PATH = "./data/gnhk_train_lmdb"  # Update this to your path
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    print(f"Using device: {DEVICE}")

    # 1. Initialize Tokenizer and Dataset
    tokenizer = Tokenizer()
    train_dataset = GNHKDataset(LMDB_PATH)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    # 2. Initialize Model
    # vocab_size=95 handles A-Z, a-z, 0-9, symbols, <PAD>, <SOS>, <EOS>
    model = HVLTModel(vocab_size=95).to(DEVICE)

    # 3. Define Loss and Optimizer
    # ignore_index=0 ensures we don't calculate loss for <PAD> tokens
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    # 4. Training Loop
    print("--- Starting Training ---")
    for epoch in range(EPOCHS):
        # Train for one pass through the dataset
        avg_loss = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE, tokenizer)
        
        # Check Accuracy (Validation)
        accuracy = evaluate_accuracy(model, train_loader, tokenizer, DEVICE)
        
        print(f"Epoch [{epoch+1}/{EPOCHS}] | Loss: {avg_loss:.4f} | Accuracy: {accuracy:.2f}%")

        # Save the model if it's the best one so far
        if accuracy > 5.0: # Example threshold
            torch.save(model.state_dict(), f"hvlt_epoch_{epoch+1}.pth")

    print("--- Training Complete ---")

if __name__ == "__main__":
    main()