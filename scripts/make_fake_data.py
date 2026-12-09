"""
Write a small fake dataset in exactly the format src/preprocess.py produces, for testing
the training / evaluation code without downloading any audio.

Usage (from the repo root):
    python scripts/make_fake_data.py                    # writes data/fake/
    python scripts/make_fake_data.py --n_train 256 --frames 646

Each fake genre gets a slightly louder band of mel bins at random moments, so a working
model should beat chance (12.5%) on this data. Random noise alone could only show that
the code runs, not that it learns.
"""
import argparse
import json
from pathlib import Path

import numpy as np

N_MELS = 128
GENRES = ["Electronic", "Experimental", "Folk", "Hip-Hop",
          "Instrumental", "International", "Pop", "Rock"]
GTZAN_GENRES = ["Hip-Hop", "Pop", "Rock"]


def fake_clips(labels, frames, rng):
    """(N, 128, frames) float16 in dB, roughly like real log-mel values (-100 to 0)."""
    x = rng.normal(-50, 10, size=(len(labels), N_MELS, frames)).astype(np.float32)
    band = N_MELS // len(GENRES)
    for i, c in enumerate(labels):
        on = rng.random(frames) < 0.3                       # signature present ~30% of the time
        x[i, c * band:(c + 1) * band, on] += 12
    return np.clip(x, -100, 0).astype(np.float16)


def write_split(out_dir, name, labels, frames, rng, id_start):
    x = fake_clips(labels, frames, rng)
    np.save(out_dir / f"{name}_x.npy", x)
    np.save(out_dir / f"{name}_y.npy", np.asarray(labels, dtype=np.int64))
    np.save(out_dir / f"{name}_ids.npy", np.arange(id_start, id_start + len(labels), dtype=np.int64))
    return x


def main():
    # Used assistive AI to generate code for the command-line argument parsing; verified it is what we wanted before applying.
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", default="data/fake")
    ap.add_argument("--n_train", type=int, default=128)
    ap.add_argument("--n_eval", type=int, default=32, help="clips in each of val and test")
    ap.add_argument("--n_gtzan", type=int, default=24)
    ap.add_argument("--frames", type=int, default=1292)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_genres = len(GENRES)

    def balanced(n):
        return list(rng.permutation(np.arange(n) % n_genres))

    train_x = write_split(out, "train", balanced(args.n_train), args.frames, rng, 0)
    write_split(out, "val", balanced(args.n_eval), args.frames, rng, 100_000)
    write_split(out, "test", balanced(args.n_eval), args.frames, rng, 200_000)
    gtzan_labels = [GENRES.index(GTZAN_GENRES[i % 3]) for i in range(args.n_gtzan)]
    write_split(out, "gtzan", gtzan_labels, args.frames, rng, 0)

    x = train_x.astype(np.float64)
    np.savez(out / "stats.npz", mean=x.mean(axis=(0, 2)).astype(np.float32),
             std=np.maximum(x.std(axis=(0, 2)), 1e-6).astype(np.float32))
    (out / "genres.json").write_text(json.dumps(GENRES, indent=2))
    print(f"Wrote fake data to {out}: train={args.n_train}, val/test={args.n_eval}, "
          f"gtzan={args.n_gtzan}, frames={args.frames}")


if __name__ == "__main__":
    main()
