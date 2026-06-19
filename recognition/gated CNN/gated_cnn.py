import torch
import torch.nn as nn

class GatedConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.gate = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        # The Sigmoid gate helps "ignore" background noise in camera images
        return self.bn(self.conv(x) * torch.sigmoid(self.gate(x)))

class GatedBackbone(nn.Module):
    def __init__(self, d_model=256):
        super().__init__()
        self.layer1 = GatedConvBlock(3, 64)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.layer2 = GatedConvBlock(64, 128)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.layer3 = GatedConvBlock(128, d_model)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, None)) # Collapse Height for sequence

    def forward(self, x):
        x = self.pool1(self.layer1(x))
        x = self.pool2(self.layer2(x))
        x = self.avg_pool(self.layer3(x))
        return x.squeeze(2).permute(0, 2, 1) # [Batch, Seq, d_model]