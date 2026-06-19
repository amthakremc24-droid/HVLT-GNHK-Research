import torch

def test_accuracy(model, test_loader, tokenizer):
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(DEVICE)
            # Start with <SOS> token (1)
            generated = torch.full((1, imgs.size(0)), 1, dtype=torch.long).to(DEVICE)
            
            for _ in range(32): # Max word length
                output = model(imgs, generated)
                next_char = output[-1].argmax(-1).unsqueeze(0)
                generated = torch.cat([generated, next_char], dim=0)
                if (next_char == 2).all(): break # Stop at <EOS>
            
            # Compare with labels
            for i in range(imgs.size(0)):
                pred = tokenizer.decode(generated[:, i])
                if pred.strip() == labels[i].strip():
                    correct += 1
                total += 1
    
    print(f"Final Accuracy: {(correct/total)*100:.2f}%")