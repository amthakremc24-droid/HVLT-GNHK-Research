import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    """Gives the model a sense of 'order' (which letter comes first)."""
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class CustomTransformerDecoder(nn.Module):
    def __init__(self, vocab_size, d_model=256, nhead=8, num_layers=4):
        super().__init__()
        self.d_model = d_model
        
        # 1. Embedding Layer: Turns ID (e.g., 5) into a Vector
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        
        # 2. The Core Decoder Layers
        # This uses 'Multi-Head Attention' to look at both the Image and Previous Letters
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=1024, 
            dropout=0.1, 
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        # 3. Output Layer: Predicts the probability of the next character
        self.fc_out = nn.Linear(d_model, vocab_size)

    def generate_square_subsequent_mask(self, sz):
        """Prevents the model from 'cheating' by looking at future letters."""
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

    def forward(self, tgt, memory):
        """
        tgt: The partial word (e.g., [SOS, M, A])
        memory: The visual features from your Gated CNN
        """
        # Create mask so model doesn't look ahead
        tgt_mask = self.generate_square_subsequent_mask(tgt.size(1)).to(tgt.device)
        
        # Embed letters and add position info
        tgt = self.embedding(tgt) * math.sqrt(self.d_model)
        tgt = self.pos_encoder(tgt)
        
        # Cross-Attention: Combine Image (memory) + Text (tgt)
        output = self.transformer_decoder(tgt, memory, tgt_mask=tgt_mask)
        
        return self.fc_out(output)