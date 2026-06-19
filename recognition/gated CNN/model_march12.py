import torch
import torch.nn as nn

class GatedBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, kernel_size=3, padding=1)
        self.gate = nn.Conv2d(in_c, out_c, kernel_size=3, padding=1)

    def forward(self, x):
        return self.conv(x) * torch.sigmoid(self.gate(x))

class March12_OCR(nn.Module):
    def __init__(self, vocab_size=95):
        super().__init__()
        self.encoder = nn.Sequential(
            GatedBlock(3, 64), nn.MaxPool2d(2),
            GatedBlock(64, 128), nn.MaxPool2d(2),
            GatedBlock(128, 256), nn.MaxPool2d(2),
            GatedBlock(256, 512), nn.MaxPool2d((2, 1)) # H becomes 8
        )
        
        # The 84% Accuracy Bridge
        self.bridge = nn.Linear(8 * 512, 512)
        
        self.embed = nn.Embedding(vocab_size, 512)
        self.pos_enc = nn.Parameter(torch.randn(1, 100, 512))
        
        dec_layer = nn.TransformerDecoderLayer(d_model=512, nhead=8)
        self.transformer = nn.TransformerDecoder(dec_layer, num_layers=4)
        self.fc_out = nn.Linear(512, vocab_size)

    def forward(self, img, tgt):
        x = self.encoder(img)
        b, c, h, w = x.size()
        x = x.permute(0, 3, 1, 2).contiguous().view(b, w, -1)
        memory = self.bridge(x).permute(1, 0, 2) # [W, B, 512]
        
        tgt_emb = self.embed(tgt) + self.pos_enc[:, :tgt.size(0), :]
        return self.fc_out(self.transformer(tgt_emb, memory))