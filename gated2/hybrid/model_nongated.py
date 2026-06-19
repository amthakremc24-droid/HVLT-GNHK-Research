import torch
import torch.nn as nn

class NonGatedCNN(nn.Module):
    """
    Ablation Version: Standard CNN without Sigmoid Gating.
    Purpose: To prove that the Transformer alone cannot handle GNHK noise 
    without the Gated CNN's filtering.
    """
    def __init__(self, in_channels=3, out_channels=512):
        super(NonGatedCNN, self).__init__()
        # Standard ResNet-style blocks without the gating branch
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(256, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # Features pass through directly; no sigmoid(gate) * x operation.
        return self.conv(x)

class HybridTextRecognizer(nn.Module):
    def __init__(self, num_classes=99):
        super(HybridTextRecognizer, self).__init__()
        self.encoder = NonGatedCNN()
        
        # Keep the Non-Linear Bridge identical to your HVLT model for a fair test
        self.bridge = nn.Sequential(
            nn.Linear(512, 768),
            nn.GELU(),
            nn.LayerNorm(768)
        )
        
        # Swin-RoBERTa Placeholder (Replace with your actual Transformer Head)
        self.decoder = nn.Linear(768, num_classes) 

    def forward(self, images, labels=None):
        features = self.encoder(images) 
        # Flatten and project to Transformer dimension
        features = features.flatten(2).permute(0, 2, 1) 
        projected = self.bridge(features)
        logits = self.decoder(projected)
        return logits