
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ─────────────────────────────────────────────
# 1. Gated Conv Block (Unchanged - solid foundation)
# ─────────────────────────────────────────────
class GatedConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, pool=None, residual=False):
        super().__init__()
        pad = kernel // 2
        self.conv  = nn.Conv2d(in_ch, out_ch, kernel, padding=pad, bias=False)
        self.gate  = nn.Conv2d(in_ch, out_ch, kernel, padding=pad, bias=False)
        self.bn    = nn.BatchNorm2d(out_ch)
        self.pool  = nn.MaxPool2d(*pool) if pool else None
        self.residual = residual
        self.proj = (nn.Conv2d(in_ch, out_ch, 1, bias=False) if residual and in_ch != out_ch else None)

    def forward(self, x):
        out = self.conv(x) * torch.sigmoid(self.gate(x))
        out = self.bn(out)
        if self.residual:
            skip = self.proj(x) if self.proj is not None else x
            if out.shape[2:] != skip.shape[2:]:
                skip = F.adaptive_avg_pool2d(skip, out.shape[2:])
            out = out + skip
        if self.pool is not None:
            out = self.pool(out)
        return out

# ─────────────────────────────────────────────
# 2. Gated CNN Encoder (Updated for 160x640)
# ─────────────────────────────────────────────
class GatedCNNEncoder(nn.Module):
    def __init__(self, in_channels=3, d_model=512):
        super().__init__()
        self.block1 = GatedConvBlock(in_channels, 64, pool=((2,2),(2,2)), residual=False)
        self.block2 = GatedConvBlock(64,  128, pool=((2,2),(2,2)), residual=True)
        self.block3 = GatedConvBlock(128, 256, pool=((2,1),(2,1)), residual=True)
        self.block4 = GatedConvBlock(256, d_model, pool=((2,1),(2,1)), residual=True)

    def forward(self, x):
        x = self.block1(x)   # 160x640 -> 80x320
        x = self.block2(x)   # 80x320  -> 40x160
        x = self.block3(x)   # 40x160  -> 20x160
        x = self.block4(x)   # 20x160  -> 10x160
        return x

# ─────────────────────────────────────────────
# 3. Vision-Language Bridge (Section 3.3.2)
# ─────────────────────────────────────────────
class VisionLanguageBridge(nn.Module):
    def __init__(self, d_model=512):
        super().__init__()
        self.pool    = nn.AdaptiveAvgPool2d((1, None)) 
        self.proj    = nn.Linear(d_model, d_model)
        self.norm    = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        x = self.pool(x)            # [B, d_model, 1, W']
        x = x.squeeze(2)            # [B, d_model, W']
        x = x.permute(0, 2, 1)      # [B, W', d_model]
        x = self.proj(x)
        x = self.norm(x)
        return self.dropout(x)

# ─────────────────────────────────────────────
# 4. NEW: DYNAMIC Positional Encoding
# ─────────────────────────────────────────────
class PositionalEncoding(nn.Module):
    def __init__(self, d_model=512, max_len=800, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0)) # [1, max_len, d_model]

    def forward(self, x):
        seq_len = x.size(1)
        # --- DYNAMIC INTERPOLATION FOR ACCURACY ---
        if seq_len > self.pe.size(1):
            # If the image resolution is higher than the max_len, interpolate
            pe_interpolated = F.interpolate(self.pe.permute(0, 2, 1), 
                                            size=seq_len, mode='linear', 
                                            align_corners=False).permute(0, 2, 1)
            x = x + pe_interpolated
        else:
            x = x + self.pe[:, :seq_len]
        return self.dropout(x)

# ─────────────────────────────────────────────
# 5. Pre-Norm Decoder Layer (Kept - Superior Stability)
# ─────────────────────────────────────────────
class PreNormDecoderLayer(nn.Module):
    def __init__(self, d_model=512, nhead=8, dim_ff=2048, dropout=0.1):
        super().__init__()
        self.self_attn  = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_ff), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model), nn.Dropout(dropout)
        )
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(d_model), nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, tgt, memory, tgt_mask=None, tgt_key_padding_mask=None):
        x = self.norm1(tgt)
        sa, _ = self.self_attn(x, x, x, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask)
        tgt = tgt + self.drop(sa)
        x = self.norm2(tgt)
        ca, _ = self.cross_attn(x, memory, memory)
        tgt = tgt + self.drop(ca)
        x = self.norm3(tgt)
        tgt = tgt + self.ff(x)
        return tgt

# ─────────────────────────────────────────────
# 6. Full HVLT Model (Final Update)
# ─────────────────────────────────────────────
class HVLTModel(nn.Module):
    def __init__(self, num_classes, d_model=512, nhead=8, num_layers=6,
                 dim_ff=2048, dropout=0.1, max_label_len=25):
        super().__init__()
        self.d_model = d_model
        self.num_classes = num_classes
        self.max_label_len = max_label_len

        self.encoder = GatedCNNEncoder(in_channels=3, d_model=d_model)
        self.bridge  = VisionLanguageBridge(d_model=d_model)
        
        # Increased max_len for high-res fine-tuning
        self.vis_pos_enc = PositionalEncoding(d_model, max_len=800) 
        self.tgt_embed   = nn.Embedding(num_classes, d_model, padding_idx=2)
        self.tgt_pos_enc = PositionalEncoding(d_model, max_len=max_label_len + 10)

        self.decoder_layers = nn.ModuleList([
            PreNormDecoderLayer(d_model, nhead, dim_ff, dropout) for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, 0, 0.01)

    def encode(self, images):
        feat = self.encoder(images) 
        memory = self.bridge(feat)
        # Apply visual positional encoding to the memory sequence
        memory = self.vis_pos_enc(memory)
        return memory

    def decode_step(self, memory, tgt_tokens):
        T = tgt_tokens.size(1)
        tgt = self.tgt_embed(tgt_tokens)
        tgt = self.tgt_pos_enc(tgt)
        
        mask = torch.triu(torch.full((T, T), float('-inf'), device=tgt.device), diagonal=1)
        pad_mask = (tgt_tokens == 2)

        for layer in self.decoder_layers:
            tgt = layer(tgt, memory, tgt_mask=mask, tgt_key_padding_mask=pad_mask)
        
        return self.head(self.final_norm(tgt))

    def forward(self, images, labels, is_train=True):
        memory = self.encode(images)
        if is_train:
            tgt_in = labels[:, :-1]
            return self.decode_step(memory, tgt_in)
        else:
            # Autoregressive greedy decoding logic here... (same as your original)
            pass