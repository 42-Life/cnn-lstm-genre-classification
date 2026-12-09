"""Small helpers shared by train.py, evaluate.py and plots.py."""
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch

# Must match src/preprocess.py
SR = 22050
HOP = 512
FULL_FRAMES = 1292  # 30 s


# Used assistive AI to generate code for seeding all random number generators; verified it is what we wanted before applying.
def set_seed(seed):
    """Seed every RNG we use. cudnn.benchmark trades bit-exact reproducibility for speed."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


# Used assistive AI to generate code for picking the GPU / MPS / CPU device; verified it is what we wanted before applying.
def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# Used assistive AI to generate code for counting trainable parameters; verified it is what we wanted before applying.
def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def crop_frames(seconds):
    """Number of spectrogram frames in a clip of this length (30 s -> 1292). None means the full clip."""
    if seconds is None:
        return FULL_FRAMES
    return min(FULL_FRAMES, int(seconds * SR / HOP) + 1)


def load_genres(data_dir=None, genres_file="genres.json"):
    """Genre names in label order. Prefers <data_dir>/genres.json (fake data), else the repo's genres.json."""
    candidates = [Path(data_dir) / "genres.json"] if data_dir else []
    candidates.append(Path(genres_file))
    for p in candidates:
        if p.exists() and p.stat().st_size > 0:
            return json.loads(p.read_text())
    raise SystemExit(f"No genres.json found (looked in {[str(c) for c in candidates]}). "
                     "Run 'python -m src.preprocess --dataset fma' first.")


# Used assistive AI to generate code for the JSON save / load helpers; verified it is what we wanted before applying.
def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, default=float))


def load_json(path):
    return json.loads(Path(path).read_text())


# Used assistive AI to generate code for appending a row to a CSV log; verified it is what we wanted before applying.
def append_csv_row(path, row):
    """Append a dict as a CSV row, writing the header if the file is new."""
    path = Path(path)
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
