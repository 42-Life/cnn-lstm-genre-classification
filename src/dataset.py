"""
Loading cached spectrograms and turning them into model inputs.

The arrays from preprocess.py are loaded into RAM once (train is ~2.1 GB as float16).
Everything per-batch (normalization, cropping, augmentation) happens on the GPU in
BatchTransform, which is much faster than doing it clip by clip on the CPU. Every model
gets exactly the same transform, so preprocessing and augmentation are identical across
architectures.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.utils import FULL_FRAMES


# Used assistive AI to generate code for loading a cached split from .npy files; verified it is what we wanted before applying.
def load_split(data_dir, name):
    """Return (x, y, ids) tensors for a split: train, val, test or gtzan."""
    d = Path(data_dir)
    x = torch.from_numpy(np.load(d / f"{name}_x.npy"))          # (N, 128, T) float16 dB
    y = torch.from_numpy(np.load(d / f"{name}_y.npy")).long()   # (N,)
    ids = torch.from_numpy(np.load(d / f"{name}_ids.npy")).long()
    if len(x) != len(y):
        raise ValueError(f"{name}: {len(x)} clips but {len(y)} labels")
    return x, y, ids


# Used assistive AI to generate code for loading the saved normalization stats; verified it is what we wanted before applying.
def load_stats(data_dir):
    s = np.load(Path(data_dir) / "stats.npz")
    return torch.from_numpy(s["mean"]).float(), torch.from_numpy(s["std"]).float()


# Used assistive AI to generate code for building the DataLoader; verified it is what we wanted before applying.
def make_loader(x, y, batch_size, shuffle, device, seed=0):
    g = torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=shuffle, generator=g,
                      num_workers=0, pin_memory=(device.type == "cuda"), drop_last=False)


class BatchTransform(nn.Module):
    """
    (B, 128, T) float16 dB on the device  ->  (B, 1, 128, frames) float32, normalized.

    In train mode (module.train()) with augment=True, each clip gets:
      1. random gain: +/- gain_db added to the whole clip (dB, so gain is addition).
         This only means something because preprocess.py used a fixed dB reference.
      2. a random crop of `frames` frames (if shorter than the clip)
      3. SpecAugment: `freq_masks` frequency bands of up to `freq_width` mel bins and
         `time_masks` time spans of up to `time_frac` of the clip, set to 0 (= the mean
         after normalization).
    In eval mode: no augmentation, centre crop.
    """

    def __init__(self, mean, std, frames=FULL_FRAMES, augment=True, gain_db=6.0,
                 freq_masks=2, freq_width=15, time_masks=2, time_frac=0.05):
        super().__init__()
        self.register_buffer("mean", mean.view(1, -1, 1))
        self.register_buffer("std", std.view(1, -1, 1))
        self.frames = frames
        self.augment = augment
        self.gain_db = gain_db
        self.freq_masks, self.freq_width = freq_masks, freq_width
        self.time_masks, self.time_frac = time_masks, time_frac

    def _crop(self, x):
        B, F, T = x.shape
        if self.frames >= T:
            return x
        if self.training:
            starts = torch.randint(0, T - self.frames + 1, (B,), device=x.device)
        else:
            starts = torch.full((B,), (T - self.frames) // 2, device=x.device)
        idx = starts[:, None] + torch.arange(self.frames, device=x.device)[None, :]  # (B, frames)
        return x.gather(2, idx[:, None, :].expand(B, F, self.frames))

    @staticmethod
    def _mask(x, dim, n_masks, max_width):
        """Zero out n_masks random spans (each up to max_width long) along dim 1 or 2, per clip."""
        B, size = x.shape[0], x.shape[dim]
        pos = torch.arange(size, device=x.device)[None, :]
        for _ in range(n_masks):
            width = torch.randint(0, max_width + 1, (B, 1), device=x.device)
            start = (torch.rand(B, 1, device=x.device) * (size - width + 1)).long()
            m = (pos >= start) & (pos < start + width)                # (B, size)
            x = x.masked_fill(m[:, :, None] if dim == 1 else m[:, None, :], 0.0)
        return x

    def forward(self, x):
        x = x.float()
        aug = self.training and self.augment
        if aug and self.gain_db > 0:
            x = x + (torch.rand(x.shape[0], 1, 1, device=x.device) * 2 - 1) * self.gain_db
        x = (x - self.mean) / self.std
        x = self._crop(x)
        if aug:
            x = self._mask(x, 1, self.freq_masks, self.freq_width)
            x = self._mask(x, 2, self.time_masks, max(1, int(self.time_frac * x.shape[2])))
        return x.unsqueeze(1)
