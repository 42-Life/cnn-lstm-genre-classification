"""BiLSTM: treats the log-mel spectrogram as a sequence of frames (128 mel values each)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BiLSTM(nn.Module):
    """
    Frames are first averaged in groups of `time_pool` (1292 -> 323 steps for a 30 s clip),
    because an LSTM trains slowly and poorly on ~1,300 steps. Then a stacked bidirectional
    LSTM reads the sequence, and the top layer's final forward and backward hidden states
    are concatenated and classified. ~398k parameters with the defaults (2 layers, hidden 96).

    pooling="last" uses the final hidden states (as in the proposal); pooling="mean"
    averages the outputs over all time steps instead (fallback if "last" trains badly).

    Input (B, 1, 128, T) -> logits (B, n_classes).
    """

    def __init__(self, n_classes=8, n_mels=128, hidden=96, layers=2, time_pool=4,
                 dropout=0.3, bidirectional=True, pooling="last"):
        super().__init__()
        if pooling not in ("last", "mean"):
            raise ValueError(f"pooling must be 'last' or 'mean', got {pooling!r}")
        self.time_pool = time_pool
        self.pooling = pooling
        self.directions = 2 if bidirectional else 1
        self.lstm = nn.LSTM(n_mels, hidden, num_layers=layers, batch_first=True,
                            bidirectional=bidirectional, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden * self.directions, n_classes))

    def forward(self, x):
        x = x.squeeze(1)                                   # (B, 128, T)
        if self.time_pool > 1:
            x = F.avg_pool1d(x, self.time_pool, ceil_mode=True)
        x = x.transpose(1, 2)                              # (B, T', 128): one step per frame group
        out, (h, _) = self.lstm(x)
        if self.pooling == "mean":
            z = out.mean(dim=1)
        else:
            z = torch.cat([h[-d] for d in range(self.directions, 0, -1)], dim=1)  # top layer: fwd, bwd
        return self.head(z)
