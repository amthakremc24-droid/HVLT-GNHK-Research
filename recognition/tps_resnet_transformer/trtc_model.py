import torch
import torch.nn as nn
import torchvision.models as models


class FeatureExtractor(nn.Module):

    def __init__(self):
        super().__init__()

        resnet = models.resnet18(weights=None)

        self.feature = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
            resnet.layer4
        )

    def forward(self, x):

        x = self.feature(x)

        return x


class TransformerEncoder(nn.Module):

    def __init__(self, d_model=512, nhead=8, num_layers=4):

        super().__init__()

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=2048,
            dropout=0.1,
            batch_first=True
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

    def forward(self, x):

        x = self.encoder(x)

        return x


class TRTC_OCR(nn.Module):

    def __init__(self, num_classes):

        super().__init__()

        self.feature_extractor = FeatureExtractor()

        self.pool = nn.AdaptiveAvgPool2d((1, None))

        self.dropout = nn.Dropout(0.2)

        self.transformer = TransformerEncoder()

        self.classifier = nn.Linear(512, num_classes)


    def forward(self, x):

        features = self.feature_extractor(x)

        features = self.pool(features)

        features = features.squeeze(2)

        features = features.permute(0, 2, 1)

        features = self.dropout(features)

        seq = self.transformer(features)

        output = self.classifier(seq)

        return output