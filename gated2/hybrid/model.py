
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ─────────────────────────────────────────────
# 1. TPS SPATIAL TRANSFORMER
# ─────────────────────────────────────────────
class TPSSpatialTransformerNetwork(nn.Module):
    def __init__(self, F=20, I_size=(32, 100), I_r_size=(32, 100), I_channel_num=1):
        super().__init__()
        self.F        = F
        self.I_size   = I_size
        self.I_r_size = I_r_size
        self.LocalizationNetwork = LocalizationNetwork(F, I_channel_num)
        self.GridGenerator       = GridGenerator(F, I_r_size)

    def forward(self, batch_I):
        batch_C_prime         = self.LocalizationNetwork(batch_I)
        build_P_prime         = self.GridGenerator.build_P_prime(batch_C_prime)
        # Get Batch size and calculate total number of points
        B = build_P_prime.size(0)
# Use the height and width you actually want (32 and 100)
        target_h, target_w = 32, 100 

        build_P_prime_reshape = build_P_prime.reshape([B, target_h, target_w, 2])
        return F.grid_sample(batch_I, build_P_prime_reshape,
                              padding_mode='border', align_corners=True)


class LocalizationNetwork(nn.Module):
    def __init__(self, F, I_channel_num):
        super().__init__()
        self.F    = F
        self.conv = nn.Sequential(
            nn.Conv2d(I_channel_num, 64,  3, 1, 1), nn.BatchNorm2d(64),  nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64,  128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(True), nn.AdaptiveAvgPool2d(1),
        )
        self.fc1 = nn.Linear(512, 256)
        self.fc2 = nn.Linear(256, F * 2)
        self._init_ctrl_pts()

    def _init_ctrl_pts(self):
        ctrl_pts_x        = np.linspace(-1.0, 1.0, int(self.F / 2))
        ctrl_pts_y_top    = np.linspace(0.0, -1.0, num=int(self.F / 2))
        ctrl_pts_y_bottom = np.linspace(1.0,  0.0, num=int(self.F / 2))
        initial_bias = np.concatenate([
            np.stack([ctrl_pts_x, ctrl_pts_y_top],    1),
            np.stack([ctrl_pts_x, ctrl_pts_y_bottom], 1)
        ], 0)
        self.fc2.bias.data = torch.from_numpy(initial_bias).float().view(-1)
        self.fc2.weight.data.fill_(0)

    def forward(self, x):
        x = self.conv(x).squeeze(-1).squeeze(-1)
        x = F.relu(self.fc1(x))
        return self.fc2(x).view(-1, self.F, 2)


class GridGenerator(nn.Module):
    def __init__(self, F, I_r_size):
        super().__init__()
        self.F   = F
        self.eps = 1e-6
        h, w     = I_r_size
        self.P   = self._build_P(w, h)
        self.register_buffer('inv_delta_C', self._build_inv_delta_C(F).float())
        self.register_buffer('P_hat',       self._build_P_hat(F, self.P).float())

    def _build_P(self, w, h):
        gx = (np.arange(-w, w, 2) + 1.0) / w
        gy = (np.arange(-h, h, 2) + 1.0) / h
        return np.stack(np.meshgrid(gx, gy), axis=2).reshape(-1, 2)

    def _C(self):
        x = np.linspace(-1.0, 1.0, int(self.F / 2))
        return np.concatenate([
            np.stack([x, -np.ones(int(self.F / 2))], 1),
            np.stack([x,  np.ones(int(self.F / 2))], 1)
        ], 0)

    def _build_inv_delta_C(self, F):
        C     = self._C()
        hat_C = np.zeros((F, F))
        for i in range(F):
            for j in range(F):
                r = np.linalg.norm(C[i] - C[j])
                hat_C[i, j] = r ** 2 * np.log(r + self.eps)
        delta_C = np.concatenate([
            np.concatenate([np.ones((F, 1)), C, hat_C], 1),
            np.concatenate([np.zeros((2, 3)), C.T],     1),
            np.concatenate([np.zeros((1, 3)), np.ones((1, F))], 1),
        ], 0)
        return torch.tensor(np.linalg.inv(delta_C))

    def _build_P_hat(self, F, P):
        C      = self._C()
        n      = P.shape[0]
        P_diff = np.tile(P[:, None, :], (1, F, 1)) - C[None, :, :]
        rbf    = np.linalg.norm(P_diff, axis=2)
        rbf    = rbf ** 2 * np.log(rbf + self.eps)
        return torch.tensor(np.concatenate([np.ones((n, 1)), P, rbf], 1))

    def build_P_prime(self, batch_C_prime):
        B = batch_C_prime.size(0)
        batch_C_prime_z = torch.cat([
            batch_C_prime,
            torch.zeros(B, 3, 2, device=batch_C_prime.device)
        ], 1)
        T = torch.bmm(self.inv_delta_C.expand(B, -1, -1), batch_C_prime_z)
        return torch.bmm(self.P_hat.expand(B, -1, -1), T)


# ─────────────────────────────────────────────
# 2. RESNET FEATURE EXTRACTOR
# ─────────────────────────────────────────────
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, dropout=0.1):
        super().__init__()
        self.conv1      = nn.Conv2d(inplanes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1        = nn.BatchNorm2d(planes)
        self.conv2      = nn.Conv2d(planes, planes, 3, padding=1, bias=False)
        self.bn2        = nn.BatchNorm2d(planes)
        self.relu       = nn.ReLU(inplace=True)
        self.dropout    = nn.Dropout2d(p=dropout)
        self.downsample = downsample

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        if self.downsample:
            residual = self.downsample(x)
        return self.relu(out + residual)


class ResNet(nn.Module):
    def __init__(self, input_channel, output_channel, block, layers):
        super().__init__()
        ocb           = [output_channel//4, output_channel//2,
                         output_channel, output_channel]
        self.inplanes = output_channel // 8
        self.conv0_1  = nn.Conv2d(input_channel, output_channel//16, 3, 1, 1, bias=False)
        self.bn0_1    = nn.BatchNorm2d(output_channel // 16)
        self.conv0_2  = nn.Conv2d(output_channel//16, self.inplanes, 3, 1, 1, bias=False)
        self.bn0_2    = nn.BatchNorm2d(self.inplanes)
        self.relu     = nn.ReLU(inplace=True)
        self.maxpool1 = nn.MaxPool2d(2, 2)
        self.layer1   = self._make_layer(block, ocb[0], layers[0])
        self.conv1    = nn.Conv2d(ocb[0], ocb[0], 3, 1, 1, bias=False)
        self.bn1      = nn.BatchNorm2d(ocb[0])
        self.maxpool2 = nn.MaxPool2d(2, 2)
        self.layer2   = self._make_layer(block, ocb[1], layers[1])
        self.conv2    = nn.Conv2d(ocb[1], ocb[1], 3, 1, 1, bias=False)
        self.bn2      = nn.BatchNorm2d(ocb[1])
        self.maxpool3 = nn.MaxPool2d((2, 1), (2, 1))
        self.layer3   = self._make_layer(block, ocb[2], layers[2])
        self.conv3    = nn.Conv2d(ocb[2], ocb[2], 3, 1, 1, bias=False)
        self.bn3      = nn.BatchNorm2d(ocb[2])
        self.layer4   = self._make_layer(block, ocb[3], layers[3])
        self.conv4_1  = nn.Conv2d(ocb[3], ocb[3], 2, 1, 0, bias=False)
        self.bn4_1    = nn.BatchNorm2d(ocb[3])
        self.conv4_2  = nn.Conv2d(ocb[3], ocb[3], 2, (1,1), (1,0), bias=False)
        self.bn4_2    = nn.BatchNorm2d(ocb[3])

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes, 1, stride, bias=False),
                nn.BatchNorm2d(planes))
        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.relu(self.bn0_1(self.conv0_1(x)))
        x = self.relu(self.bn0_2(self.conv0_2(x)))
        x = self.maxpool1(x)
        x = self.layer1(x)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool2(x)
        x = self.layer2(x)
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.maxpool3(x)
        x = self.layer3(x)
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.layer4(x)
        x = self.relu(self.bn4_1(self.conv4_1(x)))
        x = self.relu(self.bn4_2(self.conv4_2(x)))
        return x


class ResNet_FeatureExtractor(nn.Module):
    def __init__(self, input_channel, output_channel=512):
        super().__init__()
        self.ConvNet = ResNet(input_channel, output_channel,
                               BasicBlock, [1, 2, 5, 3])

    def forward(self, x):
        return self.ConvNet(x)


# ─────────────────────────────────────────────────────────────────────────────
# 3. NOVEL GATED CNN (local character context)
# ─────────────────────────────────────────────────────────────────────────────
class GatedConv1d(nn.Module):
    """GLU gating: output = tanh(Wx) ⊗ sigmoid(Vx) + residual"""
    def __init__(self, in_channels, out_channels, kernel_size=3,
                 dilation=1, dropout=0.15):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.conv_gate  = nn.Conv1d(in_channels, out_channels, kernel_size,
                                     padding=pad, dilation=dilation)
        self.conv_value = nn.Conv1d(in_channels, out_channels, kernel_size,
                                     padding=pad, dilation=dilation)
        self.bn_gate    = nn.BatchNorm1d(out_channels)
        self.bn_value   = nn.BatchNorm1d(out_channels)
        self.layer_norm = nn.LayerNorm(out_channels)
        self.dropout    = nn.Dropout(p=dropout)
        self.residual   = (nn.Conv1d(in_channels, out_channels, 1)
                           if in_channels != out_channels else nn.Identity())
        nn.init.kaiming_normal_(self.conv_gate.weight)
        nn.init.kaiming_normal_(self.conv_value.weight)

    def forward(self, x):
        gate  = torch.sigmoid(self.bn_gate(self.conv_gate(x)))
        value = torch.tanh(self.bn_value(self.conv_value(x)))
        out   = self.dropout(gate * value) + self.residual(x)
        return self.layer_norm(out.permute(0, 2, 1)).permute(0, 2, 1)


class GatedCNNSequenceModule(nn.Module):
    """
    Dilated Gated CNN stack.
    num_layers is configurable — must match the trained checkpoint.
    Dilations cycle through [1,2,4,8,16,8,4,1] for wide receptive field.
    """
    def __init__(self, input_size, hidden_size, num_layers=6, dropout=0.15):
        super().__init__()
        dilations = [1, 2, 4, 8, 16, 8, 4, 1]
        layers    = []
        in_ch     = input_size
        for i in range(num_layers):
            d = dilations[i % len(dilations)]
            layers.append(GatedConv1d(in_ch, hidden_size,
                                       kernel_size=3, dilation=d,
                                       dropout=dropout))
            in_ch = hidden_size
        self.gated_layers   = nn.Sequential(*layers)
        self.output_dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        x = x.permute(0, 2, 1)          # [B,T,C] → [B,C,T]
        x = self.gated_layers(x)
        x = self.output_dropout(x)
        return x.permute(0, 2, 1)        # [B,C,T] → [B,T,C]


# ─────────────────────────────────────────────
# 4. BiLSTM
# ─────────────────────────────────────────────
class BidirectionalLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, dropout=0.15):
        super().__init__()
        self.rnn     = nn.LSTM(input_size, hidden_size,
                               bidirectional=True, batch_first=True)
        self.linear  = nn.Linear(hidden_size * 2, output_size)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.linear(self.dropout(out))


# ─────────────────────────────────────────────
# 5. ATTENTION DECODER
# ─────────────────────────────────────────────
class Attention(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes, dropout=0.15):
        super().__init__()
        self.attention_cell = AttentionCell(input_size, hidden_size, num_classes)
        self.hidden_size    = hidden_size
        self.num_classes    = num_classes
        self.generator      = nn.Linear(hidden_size, num_classes)
        self.dropout        = nn.Dropout(p=dropout)

    def _char_to_onehot(self, input_char, onehot_dim):
        b      = input_char.size(0)
        onehot = torch.zeros(b, onehot_dim, device=input_char.device)
        onehot.scatter_(1, input_char.unsqueeze(1), 1)
        return onehot

    def forward(self, batch_H, text, is_train=True, batch_max_length=25):
        B         = batch_H.size(0)
        num_steps = batch_max_length + 1
        hiddens   = torch.zeros(B, num_steps, self.hidden_size,
                                 device=batch_H.device)
        hidden    = (torch.zeros(B, self.hidden_size, device=batch_H.device),
                     torch.zeros(B, self.hidden_size, device=batch_H.device))

        if is_train:
            for i in range(num_steps):
                oh         = self._char_to_onehot(text[:, i], self.num_classes)
                hidden, _  = self.attention_cell(hidden, batch_H, oh)
                hiddens[:, i, :] = hidden[0]
            return self.generator(self.dropout(hiddens))
        else:
            targets = torch.zeros(B, dtype=torch.long, device=batch_H.device)
            probs   = torch.zeros(B, num_steps, self.num_classes,
                                   device=batch_H.device)
            for i in range(num_steps):
                oh         = self._char_to_onehot(targets, self.num_classes)
                hidden, _  = self.attention_cell(hidden, batch_H, oh)
                step       = self.generator(hidden[0])
                probs[:, i, :] = step
                targets    = step.argmax(1)
            return probs


class AttentionCell(nn.Module):
    def __init__(self, input_size, hidden_size, num_embeddings):
        super().__init__()
        self.i2h   = nn.Linear(input_size,  hidden_size, bias=False)
        self.h2h   = nn.Linear(hidden_size, hidden_size)
        self.score = nn.Linear(hidden_size, 1, bias=False)
        self.rnn   = nn.LSTMCell(input_size + num_embeddings, hidden_size)

    def forward(self, prev_hidden, batch_H, char_onehot):
        e       = self.score(torch.tanh(
                      self.i2h(batch_H) +
                      self.h2h(prev_hidden[0]).unsqueeze(1)))
        alpha   = F.softmax(e, dim=1)
        context = torch.bmm(alpha.permute(0, 2, 1), batch_H).squeeze(1)
        return self.rnn(torch.cat([context, char_onehot], 1), prev_hidden), alpha


# ─────────────────────────────────────────────────────────────────────────────
# 6. FULL HYBRID MODEL
#    TPS → ResNet → GatedCNN(N layers) → BiLSTM → Attention
# ─────────────────────────────────────────────────────────────────────────────
class HybridTextRecognizer(nn.Module):
    def __init__(self, num_classes, input_channel=1, imgH=32, imgW=100,
                 hidden_size=256, batch_max_length=25, num_fiducial=20,
                 num_gated_layers=6, dropout=0.15):
        super().__init__()
        self.batch_max_length = batch_max_length
        self.num_classes      = num_classes

        self.Transformation   = TPSSpatialTransformerNetwork(
            F=num_fiducial, I_size=(imgH, imgW),
            I_r_size=(imgH, imgW), I_channel_num=input_channel)

        self.FeatureExtraction = ResNet_FeatureExtractor(input_channel, 512)
        self.AdaptiveAvgPool   = nn.AdaptiveAvgPool2d((None, 1))

        # num_gated_layers passed explicitly — must match checkpoint
        self.GatedCNN          = GatedCNNSequenceModule(
            512, hidden_size,
            num_layers=num_gated_layers,
            dropout=dropout)

        self.SequenceModeling  = nn.Sequential(
            BidirectionalLSTM(hidden_size, hidden_size, hidden_size, dropout),
            BidirectionalLSTM(hidden_size, hidden_size, hidden_size, dropout),
        )
        self.Prediction        = Attention(
            hidden_size, hidden_size, num_classes, dropout)

        self._init_weights()

    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'bias' in name:
                nn.init.constant_(param, 0)
            elif param.dim() > 1:
                if 'rnn' in name or 'lstm' in name.lower():
                    nn.init.orthogonal_(param)
                else:
                    nn.init.kaiming_normal_(param)

    def forward(self, x, text, is_train=True):
        x = self.Transformation(x)
        v = self.FeatureExtraction(x)
        v = self.AdaptiveAvgPool(v.permute(0, 3, 1, 2)).squeeze(3)
        g = self.GatedCNN(v)
        c = self.SequenceModeling(g)
        return self.Prediction(c.contiguous(), text, is_train,
                                self.batch_max_length)


def build_model(num_classes, config=None):
    cfg = {
        'input_channel'   : 1,
        'imgH'            : 32,
        'imgW'            : 100,
        'hidden_size'     : 256,
        'batch_max_length': 25,
        'num_fiducial'    : 20,
        'num_gated_layers': 6,    # override with 8 if that's what was trained
        'dropout'         : 0.15,
    }
    if config:
        cfg.update(config)
    return HybridTextRecognizer(num_classes=num_classes, **cfg)