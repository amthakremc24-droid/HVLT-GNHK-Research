import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedConv1d(nn.Module):
    """
    Gated Convolutional Unit (GLU) for 1D sequences.
    Output = tanh(W * x) * sigmoid(V * x)
    This is the core "gating" mechanism that replaces RNNs.
    """

    def __init__(self, in_channels, out_channels, kernel_size, padding=0, dilation=1):
        super(GatedConv1d, self).__init__()
        # Two parallel convolutions: one for values, one for gates
        self.conv_val = nn.Conv1d(in_channels, out_channels, kernel_size,
                                   padding=padding, dilation=dilation)
        self.conv_gate = nn.Conv1d(in_channels, out_channels, kernel_size,
                                    padding=padding, dilation=dilation)
        self.bn_val = nn.BatchNorm1d(out_channels)
        self.bn_gate = nn.BatchNorm1d(out_channels)

    def forward(self, x):
        val = torch.tanh(self.bn_val(self.conv_val(x)))
        gate = torch.sigmoid(self.bn_gate(self.conv_gate(x)))
        return val * gate  # Element-wise gating


class GatedCNNFeatureExtractor(nn.Module):
    """
    CNN-based feature extractor using standard conv layers.
    Converts [B, 1, H, W] image to [B, C, W'] feature sequence.
    """

    def __init__(self, input_channels=1, output_channels=512):
        super(GatedCNNFeatureExtractor, self).__init__()

        self.cnn = nn.Sequential(
            # Block 1
            nn.Conv2d(input_channels, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # [B, 64, H/2, W/2]

            # Block 2
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # [B, 128, H/4, W/4]

            # Block 3
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            # Block 4
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),  # [B, 256, H/8, W/4]

            # Block 5
            nn.Conv2d(256, 512, 3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),

            # Block 6
            nn.Conv2d(512, 512, 3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),  # [B, 512, H/16, W/4]

            # Block 7
            nn.Conv2d(512, output_channels, 2, padding=0),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),  # [B, C, 1, W']
        )

    def forward(self, x):
        features = self.cnn(x)          # [B, C, 1, W']
        features = features.squeeze(2)  # [B, C, W']
        return features


class GatedCNNSequenceModel(nn.Module):
    """
    Gated CNN sequence model.
    Replaces BiLSTM with stacked Gated Conv1d layers.
    Processes the feature sequence using dilated gated convolutions.
    """

    def __init__(self, input_size=512, hidden_size=512, num_layers=6):
        super(GatedCNNSequenceModel, self).__init__()

        layers = []
        # First layer: input_size -> hidden_size
        layers.append(GatedConv1d(input_size, hidden_size,
                                   kernel_size=3, padding=1))

        # Stacked layers with increasing dilation for wider receptive field
        for i in range(1, num_layers):
            dilation = min(2 ** i, 8)  # 1, 2, 4, 8, 8, 8...
            padding = dilation  # Same padding
            layers.append(GatedConv1d(hidden_size, hidden_size,
                                       kernel_size=3,
                                       padding=padding,
                                       dilation=dilation))

        self.layers = nn.ModuleList(layers)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        # x: [B, C, W]
        out = x
        for layer in self.layers:
            residual = out
            out = layer(out)
            # Residual connection (skip first layer since dims may differ)
            if out.shape == residual.shape:
                out = out + residual
            out = self.dropout(out)
        return out  # [B, hidden_size, W]


class AttentionDecoder(nn.Module):
    """
    Attention-based decoder.
    Attends over the sequence features to predict one character at a time.
    """

    def __init__(self, input_size, hidden_size, num_classes):
        super(AttentionDecoder, self).__init__()
        self.hidden_size = hidden_size
        self.attention = nn.Linear(hidden_size + input_size, 1)
        self.gru = nn.GRUCell(input_size + num_classes, hidden_size)
        self.output_proj = nn.Linear(hidden_size, num_classes)
        self.num_classes = num_classes

    def forward(self, features, max_len, targets=None, teacher_forcing=True):
        """
        Args:
            features: [B, C, W] from sequence model
            max_len : Max decoding steps
            targets : [B, max_len] ground truth token IDs (for training)
        Returns:
            logits: [B, max_len, num_classes]
        """
        B, C, W = features.shape
        features_t = features.permute(0, 2, 1)  # [B, W, C]

        hidden = torch.zeros(B, self.hidden_size, device=features.device)
        input_token = torch.zeros(B, self.num_classes, device=features.device)

        all_logits = []

        for t in range(max_len):
            # Attention
            hidden_expanded = hidden.unsqueeze(1).expand(-1, W, -1)
            attn_input = torch.cat([hidden_expanded, features_t], dim=-1)
            attn_weights = torch.softmax(
                self.attention(attn_input).squeeze(-1), dim=1
            )  # [B, W]
            context = (attn_weights.unsqueeze(-1) * features_t).sum(dim=1)  # [B, C]

            # GRU step
            gru_input = torch.cat([context, input_token], dim=-1)
            hidden = self.gru(gru_input, hidden)

            # Output
            logit = self.output_proj(hidden)  # [B, num_classes]
            all_logits.append(logit.unsqueeze(1))

            # Next input token
            if teacher_forcing and targets is not None:
                next_token = targets[:, t]
                input_token = F.one_hot(next_token, self.num_classes).float()
            else:
                input_token = F.softmax(logit, dim=-1)

        return torch.cat(all_logits, dim=1)  # [B, max_len, num_classes]


class GatedCNNTextRecognizer(nn.Module):
    """
    Full Gated CNN Text Recognition Model.

    Pipeline:
        Image [B,1,H,W]
            -> CNN Feature Extractor [B, C, W']
            -> Gated CNN Sequence Model [B, hidden, W']
            -> Attention Decoder [B, max_len, num_classes]

    This is the architecture equivalent to TPS-ResNet-BiLSTM-Attn
    but replaces BiLSTM with Gated CNN for sequence modeling.
    """

    def __init__(self, num_classes, img_h=32, img_w=128,
                 cnn_out=512, hidden_size=512, num_gated_layers=6):
        super(GatedCNNTextRecognizer, self).__init__()

        self.feature_extractor = GatedCNNFeatureExtractor(
            input_channels=1,
            output_channels=cnn_out
        )
        self.sequence_model = GatedCNNSequenceModel(
            input_size=cnn_out,
            hidden_size=hidden_size,
            num_layers=num_gated_layers
        )
        self.decoder = AttentionDecoder(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_classes=num_classes
        )

        self.num_classes = num_classes
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, images, targets=None, max_len=32, teacher_forcing=True):
        """
        Args:
            images   : [B, 1, H, W]
            targets  : [B, max_len] token IDs (for training)
            max_len  : Max decoding length
        Returns:
            logits   : [B, max_len, num_classes]
        """
        features = self.feature_extractor(images)        # [B, C, W']
        sequence = self.sequence_model(features)          # [B, hidden, W']
        logits = self.decoder(sequence, max_len,
                               targets, teacher_forcing)  # [B, max_len, C]
        return logits
