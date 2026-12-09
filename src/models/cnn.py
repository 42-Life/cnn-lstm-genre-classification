"""CNN: treats the log-mel spectrogram as a single-channel image."""
import torch.nn as nn


# Used assistive AI to generate code for the standard conv -> batch norm -> ReLU -> max pool block; verified it is what we wanted before applying.
def conv_block(c_in, c_out, pool=(2, 2)):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(pool),
    )


class CNN(nn.Module):
    """
    4 x [conv 3x3 -> batch norm -> ReLU -> max pool 2x2] (channels 32, 64, 128, 256), then
    the feature map is averaged over TIME ONLY and flattened (256 channels x 8 frequency
    bands), followed by dropout and a linear layer. ~405k parameters. Works for any clip
    length T.

    Averaging over time only (not over frequency) keeps track of where in the spectrum a
    pattern appears (bass vs treble), which matters for genre. Convolutions alone cannot
    tell frequency positions apart once frequency is averaged away.

    pool="all" rebuilds the original design for comparison: the feature map is averaged over
    frequency AND time (global average pooling), so only 256 values reach the linear layer.

    Input (B, 1, 128, T) -> logits (B, n_classes).
    """

    def __init__(self, n_classes=8, n_mels=128, channels=(32, 64, 128, 256), dropout=0.3, pool="time"):
        super().__init__()
        if pool not in ("time", "all"):
            raise ValueError(f"pool must be 'time' or 'all', got {pool!r}")
        self.pool = pool
        layers, c_in = [], 1
        for c in channels:
            layers.append(conv_block(c_in, c))
            c_in = c
        self.features = nn.Sequential(*layers)
        n_freq = n_mels // 2 ** len(channels) if pool == "time" else 1
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(c_in * n_freq, n_classes))

    def forward(self, x):
        f = self.features(x)          # (B, C, F', T')
        if self.pool == "all":
            return self.head(f.mean(dim=(2, 3)))  # average over frequency and time -> (B, C)
        return self.head(f.mean(dim=3))  # average over time -> (B, C, F')
