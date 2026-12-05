"""CRNN: convolution blocks extract local features, then a BiLSTM models how they change over time."""
import torch
import torch.nn as nn

from src.models.cnn import conv_block


class CRNN(nn.Module):
    """
    3 conv blocks (channels 32, 64, 64) that shrink frequency 128 -> 4 and time T -> T/8
    (1292 -> 161 steps). At each time step the feature map is flattened (64 channels x 4
    frequency bands = 256 values), keeping frequency position, and a bidirectional LSTM
    reads that sequence. Its final forward and backward hidden states are classified.
    ~389k parameters with the defaults (1 layer, hidden 112).

    Input (B, 1, 128, T) -> logits (B, n_classes).
    """

    def __init__(self, n_classes=8, n_mels=128, channels=(32, 64, 64),
                 pools=((2, 2), (4, 2), (4, 2)), hidden=112, layers=1, dropout=0.3):
        super().__init__()
        blocks, c_in, n_freq = [], 1, n_mels
        for c, p in zip(channels, pools):
            blocks.append(conv_block(c_in, c, pool=p))
            c_in, n_freq = c, n_freq // p[0]
        self.features = nn.Sequential(*blocks)
        self.lstm = nn.LSTM(c_in * n_freq, hidden, num_layers=layers, batch_first=True, bidirectional=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, n_classes))

    def forward(self, x):
        f = self.features(x)                     # (B, C, F', T')
        B, C, Fr, T = f.shape
        seq = f.permute(0, 3, 1, 2).reshape(B, T, C * Fr)  # one C*F' vector per time step
        _, (h, _) = self.lstm(seq)
        z = torch.cat([h[-2], h[-1]], dim=1)     # top layer: forward, backward
        return self.head(z)
