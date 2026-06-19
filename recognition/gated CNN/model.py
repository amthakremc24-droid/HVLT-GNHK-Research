# """
# model.py  —  Gated CNN + Transformer  (from scratch)
# Exact architecture from VJTI seminar report 2025-26.
# All shapes verified. No mismatches.

# Input image : (B, 3, 128, 512)
# Encoder out : (B, T_enc, 512)   ← visual memory
# Decoder out : (B, T_dec, vocab_size)
# """

# import math
# import torch
# import torch.nn as nn


# # ═══════════════════════════════════════════════════════════════
# # 1.  Gated CNN Block
# #     Output = Conv(x)  ⊗  Sigmoid(Gate(x))
# #     Ink strokes pass → Background suppressed
# # ═══════════════════════════════════════════════════════════════
# class GatedCNNBlock(nn.Module):
#     def __init__(self, in_ch, out_ch, kernel_size=3):
#         super().__init__()
#         p = kernel_size // 2
#         self.conv = nn.Conv2d(in_ch,  out_ch, kernel_size, padding=p, bias=False)
#         self.gate = nn.Conv2d(in_ch,  out_ch, kernel_size, padding=p, bias=False)
#         self.bn   = nn.BatchNorm2d(out_ch)

#     def forward(self, x):
#         return self.bn(self.conv(x) * torch.sigmoid(self.gate(x)))


# # ═══════════════════════════════════════════════════════════════
# # 2.  Gated CNN Encoder
# #     Input : (B, 3,   128, 512)
# #     Output: (B, 512, 8,   64)
# # ═══════════════════════════════════════════════════════════════
# class GatedEncoder(nn.Module):
#     def __init__(self):
#         super().__init__()
#         # Block 1: 3→64,   MaxPool(2,2): 128×512 → 64×256
#         self.b1 = nn.Sequential(GatedCNNBlock(3,   64),  nn.GELU(), nn.MaxPool2d(2))
#         # Block 2: 64→128, MaxPool(2,2): 64×256  → 32×128
#         self.b2 = nn.Sequential(GatedCNNBlock(64,  128), nn.GELU(), nn.MaxPool2d(2))
#         # Block 3: 128→256,MaxPool(2,2): 32×128  → 16×64
#         self.b3 = nn.Sequential(GatedCNNBlock(128, 256), nn.GELU(), nn.MaxPool2d(2))
#         # Block 4: 256→512,MaxPool(2,1): 16×64   → 8×64  (height only)
#         self.b4 = nn.Sequential(GatedCNNBlock(256, 512), nn.GELU(), nn.MaxPool2d((2, 1)))

#     def forward(self, x):
#         x = self.b1(x)   # (B, 64,  64, 256)
#         x = self.b2(x)   # (B, 128, 32, 128)
#         x = self.b3(x)   # (B, 256, 16, 64)
#         x = self.b4(x)   # (B, 512, 8,  64)
#         return x


# # ═══════════════════════════════════════════════════════════════
# # 3.  Vision-Language Bridge
# #     2D feature map → 1D sequence for Transformer
# #     (B, 512, 8, 64) → (B, 64, 512)
# # ═══════════════════════════════════════════════════════════════
# class VisionLanguageBridge(nn.Module):
#     def __init__(self, in_channels=512, d_model=512):
#         super().__init__()
#         # Collapse height dimension → vertical global average pool
#         self.pool    = nn.AdaptiveAvgPool2d((1, None))   # → (B, 512, 1, 64)
#         # Project each column vector to d_model
#         self.project = nn.Linear(in_channels, d_model)
#         self.norm    = nn.LayerNorm(d_model)

#     def forward(self, x):
#         # x: (B, C, H, W)
#         x = self.pool(x).squeeze(2)   # (B, C, W)  = (B, 512, 64)
#         x = x.permute(0, 2, 1)        # (B, W, C)  = (B, 64, 512)
#         x = self.norm(self.project(x))# (B, 64, d_model)
#         return x


# # ═══════════════════════════════════════════════════════════════
# # 4.  Sinusoidal Positional Encoding
# # ═══════════════════════════════════════════════════════════════
# class PositionalEncoding(nn.Module):
#     def __init__(self, d_model, max_len=512, dropout=0.1):
#         super().__init__()
#         self.dropout = nn.Dropout(dropout)
#         pe       = torch.zeros(max_len, d_model)
#         pos      = torch.arange(0, max_len).unsqueeze(1).float()
#         div_term = torch.exp(torch.arange(0, d_model, 2).float() *
#                              (-math.log(10000.0) / d_model))
#         pe[:, 0::2] = torch.sin(pos * div_term)
#         pe[:, 1::2] = torch.cos(pos * div_term)
#         self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

#     def forward(self, x):
#         return self.dropout(x + self.pe[:, :x.size(1)])


# # ═══════════════════════════════════════════════════════════════
# # 5.  Full OCRTransformer  (GatedCNN + Bridge + TransformerDecoder)
# # ═══════════════════════════════════════════════════════════════
# class OCRTransformer(nn.Module):
#     """
#     Complete model matching the seminar report.

#     Forward pass
#     ─────────────
#     imgs (B,3,128,512) ──► GatedEncoder ──► (B,512,8,64)
#                        ──► VLBridge     ──► memory (B,64,512)
#     tgt  (B,T)         ──► Embedding+PE ──► tgt_emb (B,T,512)
#                        ──► TransformerDecoder(tgt_emb, memory)
#                        ──► fc_out       ──► logits (B,T,vocab_size)
#     """
#     def __init__(self,
#                  vocab_size,
#                  d_model    = 512,
#                  nhead      = 8,
#                  num_layers = 4,
#                  dropout    = 0.1):
#         super().__init__()

#         # Encoder
#         self.encoder   = GatedEncoder()
#         # Bridge
#         self.bridge    = VisionLanguageBridge(in_channels=512, d_model=d_model)
#         # Target token embedding
#         self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
#         # Positional encoding (shared for encoder memory & decoder)
#         self.pos_enc   = PositionalEncoding(d_model, dropout=dropout)

#         # Transformer Decoder
#         dec_layer = nn.TransformerDecoderLayer(
#             d_model        = d_model,
#             nhead          = nhead,
#             dim_feedforward = d_model * 4,   # 2048
#             dropout        = dropout,
#             activation     = "gelu",
#             batch_first    = True,           # IMPORTANT: batch first
#             norm_first     = True,           # Pre-LN → more stable
#         )
#         self.transformer_decoder = nn.TransformerDecoder(
#             dec_layer, num_layers=num_layers
#         )

#         # Output projection
#         self.fc_out = nn.Linear(d_model, vocab_size)

#         # Weight init
#         self._init_weights()

#     # ── Weight initialisation ──────────────────────────────────────────────
#     def _init_weights(self):
#         for m in self.modules():
#             if isinstance(m, nn.Linear):
#                 nn.init.trunc_normal_(m.weight, std=0.02)
#                 if m.bias is not None:
#                     nn.init.zeros_(m.bias)
#             elif isinstance(m, nn.Embedding):
#                 nn.init.trunc_normal_(m.weight, std=0.02)
#             elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
#                 nn.init.ones_(m.weight)
#                 nn.init.zeros_(m.bias)
#             elif isinstance(m, nn.Conv2d):
#                 nn.init.kaiming_normal_(m.weight, mode="fan_out")

#     # ── Causal mask for decoder (prevent future token peek) ───────────────
#     @staticmethod
#     def _causal_mask(sz, device):
#         return torch.triu(
#             torch.ones(sz, sz, device=device, dtype=torch.bool), diagonal=1
#         )

#     # ── Encode image → visual memory ─────────────────────────────────────
#     def encode(self, imgs):
#         feat   = self.encoder(imgs)    # (B, 512, 8, 64)
#         memory = self.bridge(feat)     # (B, 64, 512)
#         return memory

#     # ── Decode with visual memory ─────────────────────────────────────────
#     def decode(self, memory, tgt):
#         T       = tgt.size(1)
#         tgt_emb = self.pos_enc(
#             self.embedding(tgt) * math.sqrt(self.embedding.embedding_dim)
#         )                                         # (B, T, d_model)
#         tgt_mask    = self._causal_mask(T, tgt.device)
#         tgt_key_pad = (tgt == 0)                  # PAD mask

#         out = self.transformer_decoder(
#             tgt_emb, memory,
#             tgt_mask             = tgt_mask,
#             tgt_key_padding_mask = tgt_key_pad,
#         )                                         # (B, T, d_model)
#         return self.fc_out(out)                   # (B, T, vocab_size)

#     # ── Forward (training) ────────────────────────────────────────────────
#     def forward(self, imgs, tgt):
#         """
#         imgs : (B, 3, 128, 512)
#         tgt  : (B, T)  — decoder input, starts with SOS token
#         returns logits (B, T, vocab_size)
#         """
#         memory = self.encode(imgs)
#         return self.decode(memory, tgt)


# # ── Quick shape check ─────────────────────────────────────────
# if __name__ == "__main__":
#     from dataset import VOCAB_SIZE
#     model = OCRTransformer(vocab_size=VOCAB_SIZE)
#     imgs  = torch.zeros(2, 3, 128, 512)
#     tgt   = torch.randint(0, VOCAB_SIZE, (2, 10))
#     out   = model(imgs, tgt)
#     n     = sum(p.numel() for p in model.parameters() if p.requires_grad)
#     print(f"✅ Output shape : {out.shape}")     # should be (2, 10, VOCAB_SIZE)
#     print(f"✅ Parameters   : {n/1e6:.2f} M")
#     print("No shape mismatches!")
import torch
import torch.nn as nn
import torch.nn.functional as F

class GatedCNN(nn.Module):
    """The 'Smart Filter' that decides which pixels are ink vs noise."""
    def __init__(self, in_channels, out_channels):
        super(GatedCNN, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.gate = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x):
        # H = (X * W + b) ⊗ σ(X * V + c)
        return self.conv(x) * torch.sigmoid(self.gate(x))

class HVLTModel(nn.Module):
    def __init__(self, vocab_size=95, d_model=512, nhead=8, num_layers=4):
        super(HVLTModel, self).__init__()
        
        # 1. Encoder: 4 stages of Gated Convolutions
        self.encoder = nn.Sequential(
            GatedCNN(3, 64), nn.MaxPool2d(2),      # 64x256
            GatedCNN(64, 128), nn.MaxPool2d(2),     # 32x128
            GatedCNN(128, 256), nn.MaxPool2d(2),    # 16x64
            GatedCNN(256, d_model), nn.AdaptiveAvgPool2d((1, None)) # Bridge: 1x64
        )
        
        # 2. Decoder: Transformer Logic
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_query = nn.Parameter(torch.randn(1, 500, d_model))
        
        decoder_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead)
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        # 3. Output: Vocabulary Projection
        self.fc_out = nn.Linear(d_model, vocab_size)

    def forward(self, src, tgt):
        # src: [Batch, 3, 128, 512] | tgt: [Seq_Len, Batch]
        
        # CNN Feature Extraction
        features = self.encoder(src) # [B, 512, 1, 64]
        features = features.squeeze(2).permute(2, 0, 1) # [64, B, 512]
        
        # Transformer Decoding
        tgt_emb = self.embedding(tgt) + self.pos_query[:, :tgt.size(0), :].permute(1, 0, 2)
        output = self.transformer_decoder(tgt_emb, features)
        
        return self.fc_out(output)