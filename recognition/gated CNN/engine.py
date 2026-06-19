import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np

class Tokenizer:
    def __init__(self):
        self.chars = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ "
        self.char_to_id = {c: i + 3 for i, c in enumerate(self.chars)}
        self.id_to_char = {i + 3: c for i, c in enumerate(self.chars)}
        self.char_to_id.update({'<PAD>': 0, '<SOS>': 1, '<EOS>': 2})

    def encode(self, text, max_len=32):
        tokens = [1] + [self.char_to_id.get(c, 3) for c in text] + [2]
        tokens += [0] * (max_len - len(tokens))
        return torch.tensor(tokens[:max_len])

    def decode(self, tokens):
        return "".join([self.id_to_char.get(t.item(), "") for t in tokens if t.item() > 2])

def train_one_epoch(model, dataloader, optimizer, criterion, device, tokenizer):
    model.train()
    total_loss = 0
    
    for imgs, labels in dataloader:
        imgs = imgs.to(device)
        
        # Encode labels for Teacher Forcing
        tgt_tokens = torch.stack([tokenizer.encode(l) for l in labels]).T.to(device)
        
        optimizer.zero_grad()
        
        # Input to decoder is <SOS> to penultimate token
        # Target for loss is next tokens after <SOS>
        output = model(imgs, tgt_tokens[:-1, :]) 
        
        loss = criterion(output.view(-1, 95), tgt_tokens[1:, :].view(-1))
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
    return total_loss / len(dataloader)

def evaluate_accuracy(model, dataloader, tokenizer, device):
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for imgs, labels in dataloader:
            imgs = imgs.to(device)
            batch_size = imgs.size(0)
            
            # Start prediction with <SOS>
            input_ids = torch.full((1, batch_size), 1, dtype=torch.long).to(device)
            
            for _ in range(32): # Generate up to max length
                output = model(imgs, input_ids)
                next_token = output[-1].argmax(-1).unsqueeze(0)
                input_ids = torch.cat([input_ids, next_token], dim=0)
                if (next_token == 2).all(): break
                
            for i in range(batch_size):
                pred_text = tokenizer.decode(input_ids[:, i])
                if pred_text.strip() == labels[i].strip():
                    correct += 1
                total += 1
                
    return (correct / total) * 100