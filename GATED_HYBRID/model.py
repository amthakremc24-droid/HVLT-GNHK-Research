import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────
# Positional Encoding
# ─────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding injected into the feature sequence.
    Gives the gated CNN an explicit sense of position — missing in original.
    """
    def __init__(self, d_model, max_len=512, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() *
            (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)          # [1, max_len, d_model]
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: [B, d_model, W] — convert to [B, W, d_model], add PE, convert back
        x = x.permute(0, 2, 1)               # [B, W, d_model]
        x = x + self.pe[:, :x.size(1), :]
        x = self.dropout(x)
        return x.permute(0, 2, 1)            # [B, d_model, W]


# ─────────────────────────────────────────────
# Gated Conv Block
# ─────────────────────────────────────────────

class GatedConv1d(nn.Module):
    """
    Gated Linear Unit (GLU) for 1D sequences.
    val  = tanh(BN(W_val * x))
    gate = sigmoid(BN(W_gate * x))
    out  = val * gate
    """
    def __init__(self, in_channels, out_channels,
                 kernel_size, padding=0, dilation=1):
        super().__init__()
        self.conv_val  = nn.Conv1d(in_channels, out_channels, kernel_size,
                                    padding=padding, dilation=dilation)
        self.conv_gate = nn.Conv1d(in_channels, out_channels, kernel_size,
                                    padding=padding, dilation=dilation)
        self.bn_val    = nn.BatchNorm1d(out_channels)
        self.bn_gate   = nn.BatchNorm1d(out_channels)

    def forward(self, x):
        val  = torch.tanh(self.bn_val(self.conv_val(x)))
        gate = torch.sigmoid(self.bn_gate(self.conv_gate(x)))
        return val * gate


# ─────────────────────────────────────────────
# CNN Feature Extractor
# ─────────────────────────────────────────────

class GatedCNNFeatureExtractor(nn.Module):
    """
    Deep CNN backbone converting [B, 1, H, W] → [B, C, W'].
    Improved with:
    - Deeper architecture
    - SELU activations for self-normalizing properties
    - Adaptive pooling to handle variable width cleanly
    """
    def __init__(self, input_channels=1, output_channels=512):
        super().__init__()

        # def conv_block(ic, oc, k=3, p=1, pool=None):
        #     layers = [
        #         nn.Conv2d(ic, oc, k, padding=p, bias=False),
        #         nn.BatchNorm2d(oc),
        #         nn.ReLU(inplace=True),
        #     ]
        def conv_block(ic, oc, k=3, p=1, pool=None, bias=False):
            layers = [
                nn.Conv2d(ic, oc, k, padding=p, bias=bias),
                nn.BatchNorm2d(oc),
                nn.ReLU(inplace=True),
            ]
            if pool:
                layers.append(nn.MaxPool2d(*pool))
            return layers

        self.cnn = nn.Sequential(
            *conv_block(input_channels, 64,  pool=((2,2),(2,2))),
            *conv_block(64,  128,             pool=((2,2),(2,2))),
            *conv_block(128, 256),
            *conv_block(256, 256,             pool=((2,1),(2,1))),
            *conv_block(256, 512, bias=False),
            *conv_block(512, 512, bias=False, pool=((2,1),(2,1))),
            nn.Conv2d(512, output_channels, 2, padding=0, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
        )

        # Fix: rebuild without bias kwarg bug in conv_block
        self.cnn = nn.Sequential(
            # Block 1
            nn.Conv2d(input_channels, 64, 3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Block 2
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Block 3
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            # Block 4
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.MaxPool2d((2,1), (2,1)),
            # Block 5
            nn.Conv2d(256, 512, 3, padding=1, bias=False),
            nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            # Block 6
            nn.Conv2d(512, 512, 3, padding=1, bias=False),
            nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.MaxPool2d((2,1), (2,1)),
            # Block 7
            nn.Conv2d(512, output_channels, 2, padding=0, bias=False),
            nn.BatchNorm2d(output_channels), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        feat = self.cnn(x)        # [B, C, 1, W']
        feat = feat.squeeze(2)    # [B, C, W']
        return feat


# ─────────────────────────────────────────────
# Gated CNN Sequence Model
# ─────────────────────────────────────────────

class GatedCNNSequenceModel(nn.Module):
    """
    Improved sequence model with:
    - Sinusoidal positional encoding (NEW)
    - Dilated gated convolutions with residual connections
    - Layer norm instead of only BN for sequence stability (NEW)
    """
    def __init__(self, input_size=512, hidden_size=512, num_layers=6):
        super().__init__()

        self.pos_enc = PositionalEncoding(input_size, dropout=0.1)  # NEW

        layers = []
        # First layer: input_size → hidden_size
        layers.append(GatedConv1d(input_size, hidden_size,
                                   kernel_size=3, padding=1))
        # Stacked dilated layers
        for i in range(1, num_layers):
            dilation = min(2 ** i, 8)
            layers.append(GatedConv1d(hidden_size, hidden_size,
                                       kernel_size=3,
                                       padding=dilation,
                                       dilation=dilation))

        self.layers  = nn.ModuleList(layers)
        self.dropout = nn.Dropout(0.1)

        # Layer norms for each layer (NEW — stabilizes deep stacking)
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_size) for _ in range(num_layers)
        ])

    def forward(self, x):
        # x: [B, C, W]
        x = self.pos_enc(x)                  # add positional info

        out = x
        for i, layer in enumerate(self.layers):
            residual = out
            out = layer(out)
            if out.shape == residual.shape:
                out = out + residual         # residual connection

            # Apply LayerNorm: [B, C, W] → [B, W, C] → norm → [B, C, W]
            out = out.permute(0, 2, 1)
            out = self.layer_norms[i](out)
            out = out.permute(0, 2, 1)

            out = self.dropout(out)

        return out   # [B, hidden_size, W]


# ─────────────────────────────────────────────
# Multi-Head Attention Decoder  (KEY UPGRADE)
# ─────────────────────────────────────────────

class MultiHeadAttentionDecoder(nn.Module):
    """
    Upgraded decoder replacing simple additive attention with
    multi-head scaled dot-product attention.

    Improvements over original:
    - Multi-head attention (4 heads) instead of single additive linear
    - GRU hidden state projected to query — richer context
    - Output projection with dropout
    - Teacher forcing schedule support
    """

    def __init__(self, input_size, hidden_size, num_classes, num_heads=4):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.num_heads   = num_heads
        self.head_dim    = hidden_size // num_heads

        assert hidden_size % num_heads == 0, \
            "hidden_size must be divisible by num_heads"

        # Multi-head attention projections
        self.q_proj   = nn.Linear(hidden_size, hidden_size)
        self.k_proj   = nn.Linear(input_size,  hidden_size)
        self.v_proj   = nn.Linear(input_size,  hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)

        # GRU cell
        self.gru = nn.GRUCell(input_size + num_classes, hidden_size)

        # Output layers
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, num_classes)
        )

        self.attn_dropout = nn.Dropout(0.1)
        self.scale = math.sqrt(self.head_dim)

    def _multi_head_attn(self, hidden, features_t):
        """
        hidden:     [B, hidden_size]
        features_t: [B, W, input_size]
        returns:    [B, hidden_size] context vector
        """
        B, W, _ = features_t.shape

        # Project query from hidden state
        Q = self.q_proj(hidden).unsqueeze(1)       # [B, 1, H]
        K = self.k_proj(features_t)                # [B, W, H]
        V = self.v_proj(features_t)                # [B, W, H]

        # Reshape for multi-head
        Q = Q.view(B, 1,  self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, W,  self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, W,  self.num_heads, self.head_dim).transpose(1, 2)
        # Q: [B, H, 1, d]   K,V: [B, H, W, d]

        # Scaled dot-product attention
        scores  = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        weights = torch.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)

        context = torch.matmul(weights, V)         # [B, H, 1, d]
        context = context.transpose(1, 2).contiguous()
        context = context.view(B, self.hidden_size) # [B, H]
        context = self.out_proj(context)

        return context

    def forward(self, features, max_len, targets=None, teacher_forcing=True):
        """
        features: [B, C, W]
        returns:  logits [B, max_len, num_classes]
        """
        B, C, W   = features.shape
        features_t = features.permute(0, 2, 1)    # [B, W, C]

        hidden      = torch.zeros(B, self.hidden_size, device=features.device)
        input_token = torch.zeros(B, self.num_classes, device=features.device)

        all_logits = []

        for t in range(max_len):
            # Multi-head attention context
            context = self._multi_head_attn(hidden, features_t)  # [B, H]

            # GRU update
            gru_input = torch.cat([context, input_token], dim=-1)
            hidden    = self.gru(gru_input, hidden)

            # Predict
            logit = self.output_proj(hidden)       # [B, num_classes]
            all_logits.append(logit.unsqueeze(1))

            # Next input
            if teacher_forcing and targets is not None:
                next_token  = targets[:, t]
                input_token = F.one_hot(next_token,
                                        self.num_classes).float()
            else:
                input_token = F.softmax(logit, dim=-1)

        return torch.cat(all_logits, dim=1)        # [B, max_len, num_classes]


# ─────────────────────────────────────────────
# Full Model
# ─────────────────────────────────────────────

class GatedCNNTextRecognizer(nn.Module):
    """
    Full pipeline — improved over baseline:

    Image [B,1,H,W]
        → CNN Feature Extractor       [B, 512, W']
        → Positional Encoding         [B, 512, W']   ← NEW
        → Gated CNN + LayerNorm       [B, 512, W']   ← IMPROVED
        → Multi-Head Attention Decoder [B, L, C]     ← NEW

    vs paper's:  TPS → ResNet → BiLSTM → Attention
    ours:        — → CNN → GatedCNN+PE → MultiHeadAttn
    Training from scratch, novel sequence model.
    """

    def __init__(self, num_classes, img_h=32, img_w=128,
                 cnn_out=512, hidden_size=512,
                 num_gated_layers=6, num_heads=4):
        super().__init__()

        self.feature_extractor = GatedCNNFeatureExtractor(
            input_channels=1,
            output_channels=cnn_out
        )
        self.sequence_model = GatedCNNSequenceModel(
            input_size=cnn_out,
            hidden_size=hidden_size,
            num_layers=num_gated_layers
        )
        self.decoder = MultiHeadAttentionDecoder(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_classes=num_classes,
            num_heads=num_heads
        )
        self.num_classes = num_classes
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Conv1d)):
                nn.init.kaiming_normal_(m.weight,
                                        mode='fan_out',
                                        nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d,
                                 nn.LayerNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.GRUCell):
                for name, p in m.named_parameters():
                    if 'weight' in name:
                        nn.init.orthogonal_(p)
                    elif 'bias' in name:
                        nn.init.zeros_(p)

    def forward(self, images, targets=None,
                max_len=32, teacher_forcing=True):
        features = self.feature_extractor(images)
        sequence = self.sequence_model(features)
        logits   = self.decoder(sequence, max_len,
                                 targets, teacher_forcing)
        return logits