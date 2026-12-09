"""
Train one model on the cached FMA spectrograms.

Usage (from the repo root):
    python -m src.train --model cnn  --data_dir data/spectrograms
    python -m src.train --model lstm --data_dir data/spectrograms --crop_seconds 10
    python -m src.train --model crnn --data_dir data/fake --epochs 3          # quick local test
    python -m src.train --model cnn  --train_fraction 0.25                    # data-size study

Every model uses the same settings unless you override them: AdamW (lr 1e-3, weight decay
1e-4), batch size 32, ReduceLROnPlateau on validation loss (factor 0.5, patience 3),
gradient clipping at 5, early stopping after 10 epochs without a validation-loss
improvement, the same augmentation, and mixed precision on CUDA.

Each run gets a folder, runs/{model}_{seconds}s_seed{seed} by default, containing:
    config.json   every setting + parameter count
    history.csv   one row per epoch
    best.pt       weights from the epoch with the lowest validation loss (used for evaluation)
    last.pt       full training state, saved every epoch
    summary.json  written when training ends

Resuming: rerun the exact same command. If last.pt exists, training continues from it, so a
Colab disconnect costs at most one epoch. A finished run is skipped (use --overwrite to redo it).
"""
import argparse
import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.dataset import BatchTransform, load_split, load_stats, make_loader
from src.evaluate import basic_metrics, predict
from src.models import build_model
from src.utils import (append_csv_row, count_params, crop_frames, get_device, load_genres,
                       load_json, save_json, set_seed)

# Settings that must match for a resumed run to be the same experiment
RESUME_KEYS = ["model", "model_kwargs", "crop_seconds", "seed", "batch_size", "lr", "weight_decay",
               "augment", "train_fraction"]
RESUME_DEFAULTS = {"train_fraction": 1.0}   # runs started before a setting existed used this value


def parse_args(argv=None):
    # Used assistive AI to generate code for the command-line argument parsing; verified it is what we wanted before applying.
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["cnn", "lstm", "crnn"])
    ap.add_argument("--data_dir", default="data/spectrograms")
    ap.add_argument("--genres_file", default="genres.json")
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--run_name", default=None, help="default: {model}_{seconds}s_seed{seed}")
    ap.add_argument("--model_kwargs", type=json.loads, default={},
                    help='JSON passed to the model, e.g. \'{"hidden": 128, "layers": 3}\'')
    ap.add_argument("--crop_seconds", type=float, default=None, help="train/eval on crops this long (default: full 30 s)")
    ap.add_argument("--train_fraction", type=float, default=1.0,
                    help="train on this share of the training clips, the same share of every genre "
                         "(the subset is fixed, so every model and seed sees the same clips)")
    ap.add_argument("--epochs", type=int, default=60, help="maximum epochs")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=10, help="early stopping patience (epochs)")
    ap.add_argument("--lr_patience", type=int, default=3)
    ap.add_argument("--lr_factor", type=float, default=0.5)
    ap.add_argument("--clip_grad", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_augment", dest="augment", action="store_false")
    ap.add_argument("--no_amp", dest="amp", action="store_false", help="disable mixed precision (CUDA only)")
    ap.add_argument("--overwrite", action="store_true", help="delete an existing run folder and start over")
    return ap.parse_args(argv)


def default_run_name(a):
    secs = f"{a.crop_seconds:g}" if a.crop_seconds else "30"
    frac = f"_frac{round(100 * a.train_fraction)}" if a.train_fraction < 1 else ""
    return f"{a.model}_{secs}s{frac}_seed{a.seed}"


def balanced_subset(y, fraction, seed=0):
    """Indices of `fraction` of the clips of every class, chosen with a fixed seed."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    keep = [rng.permutation(np.flatnonzero(y == c))[:max(1, round(fraction * np.sum(y == c)))]
            for c in np.unique(y)]
    return torch.from_numpy(np.sort(np.concatenate(keep)))


# Used assistive AI to generate code for atomic checkpoint saving (write a temp file, then rename); verified it is what we wanted before applying.
def atomic_save(obj, path):
    """Write to a temp file, then rename, so a disconnect mid-save never corrupts a checkpoint."""
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train(args):
    run_dir = Path(args.runs_dir) / (args.run_name or default_run_name(args))
    if args.overwrite and run_dir.exists():
        shutil.rmtree(run_dir)
    if (run_dir / "summary.json").exists():
        print(f"{run_dir} already finished; skipping (use --overwrite to retrain).")
        return load_json(run_dir / "summary.json")
    run_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    amp = args.amp and device.type == "cuda"
    set_seed(args.seed)
    genres = load_genres(args.data_dir, args.genres_file)
    n_classes = len(genres)

    # ---- data ----
    x_tr, y_tr, _ = load_split(args.data_dir, "train")
    if not 0 < args.train_fraction <= 1:
        raise SystemExit("--train_fraction must be in (0, 1]")
    if args.train_fraction < 1:
        keep = balanced_subset(y_tr.numpy(), args.train_fraction)
        x_tr, y_tr = x_tr[keep], y_tr[keep]
    x_va, y_va, _ = load_split(args.data_dir, "val")
    mean, std = load_stats(args.data_dir)
    frames = crop_frames(args.crop_seconds)
    transform = BatchTransform(mean, std, frames=frames, augment=args.augment).to(device)
    train_loader = make_loader(x_tr, y_tr, args.batch_size, True, device, args.seed)
    val_loader = make_loader(x_va, y_va, 2 * args.batch_size, False, device)

    # ---- model and optimizer ----
    model = build_model(args.model, n_classes=n_classes, **args.model_kwargs).to(device)
    # Used assistive AI to generate code for the AdamW optimizer, ReduceLROnPlateau scheduler, gradient scaler and loss setup; verified it is what we wanted before applying.
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=args.lr_factor,
                                                       patience=args.lr_patience)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    loss_fn = nn.CrossEntropyLoss()

    config = {**vars(args), "run_dir": str(run_dir), "params": count_params(model), "frames": frames,
              "n_train": len(y_tr), "n_val": len(y_va), "genres": genres, "device": device.type, "amp": amp}

    # ---- resume ----
    start_epoch, best_loss, best_epoch, bad_epochs = 1, float("inf"), 0, 0
    if (run_dir / "last.pt").exists():
        old = load_json(run_dir / "config.json")
        diff = {k: (old.get(k, RESUME_DEFAULTS.get(k)), config[k]) for k in RESUME_KEYS
                if old.get(k, RESUME_DEFAULTS.get(k)) != config[k]}
        if diff:
            raise SystemExit(f"{run_dir} was started with different settings {diff}. "
                             "Use --overwrite or a different --run_name.")
        # Used assistive AI to generate code for restoring model / optimizer / scheduler / scaler state from a checkpoint; verified it is what we wanted before applying.
        state = torch.load(run_dir / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = state["epoch"] + 1
        best_loss, best_epoch, bad_epochs = state["best_loss"], state["best_epoch"], state["bad_epochs"]
        print(f"Resuming {run_dir.name} from epoch {start_epoch} (best val loss {best_loss:.4f} at epoch {best_epoch})")
    save_json(config, run_dir / "config.json")

    print(f"{run_dir.name}: {args.model}, {config['params']:,} params, {frames} frames, "
          f"{len(y_tr)} train / {len(y_va)} val clips, device={device.type}, amp={amp}")

    stopped_early = False
    epoch = start_epoch - 1
    for epoch in range(start_epoch, args.epochs + 1):
        # Re-seed per epoch so a resumed run sees the same shuffling and augmentation
        train_loader.generator.manual_seed(args.seed * 1000 + epoch)
        torch.manual_seed(args.seed * 1000 + epoch)

        # Used assistive AI to generate code for the standard mixed-precision training loop (autocast, gradient scaling, gradient clipping, running loss / accuracy); verified it is what we wanted before applying.
        model.train()
        transform.train()
        t0 = time.time()
        total_loss, correct, seen = 0.0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(transform(xb))
                loss = loss_fn(logits.float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            scaler.step(opt)
            scaler.update()
            total_loss += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            seen += len(yb)
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_secs = time.time() - t0

        val_logits, val_y = predict(model, transform, val_loader, device, amp)
        val = basic_metrics(val_logits, val_y, n_classes)
        sched.step(val["loss"])

        # Used assistive AI to generate code for best-checkpoint saving and early-stopping bookkeeping; verified it is what we wanted before applying.
        improved = val["loss"] < best_loss - 1e-4
        if improved:
            best_loss, best_epoch, bad_epochs = val["loss"], epoch, 0
            atomic_save({"model": model.state_dict(), "epoch": epoch, "val": val}, run_dir / "best.pt")
        else:
            bad_epochs += 1

        row = {"epoch": epoch, "train_loss": total_loss / seen, "train_acc": correct / seen,
               "val_loss": val["loss"], "val_acc": val["acc"], "val_macro_f1": val["macro_f1"],
               "lr": opt.param_groups[0]["lr"], "train_secs": round(train_secs, 2)}
        append_csv_row(run_dir / "history.csv", row)
        atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                     "scaler": scaler.state_dict(), "epoch": epoch, "best_loss": best_loss,
                     "best_epoch": best_epoch, "bad_epochs": bad_epochs}, run_dir / "last.pt")
        print(f"epoch {epoch:3d}  train loss {row['train_loss']:.4f} acc {row['train_acc']:.3f}  |  "
              f"val loss {val['loss']:.4f} acc {val['acc']:.3f} F1 {val['macro_f1']:.3f}  |  "
              f"{train_secs:.1f}s{'  *best' if improved else ''}")

        if bad_epochs >= args.patience:
            stopped_early = True
            print(f"Early stopping: no val-loss improvement for {args.patience} epochs.")
            break

    # ---- summary ----
    with open(run_dir / "history.csv") as f:
        hist = list(csv.DictReader(f))
    best_row = next(r for r in hist if int(r["epoch"]) == best_epoch)
    secs = [float(r["train_secs"]) for r in hist]
    summary = {"run": run_dir.name, "model": args.model, "params": config["params"],
               "crop_seconds": args.crop_seconds or 30, "seed": args.seed, "epochs_run": len(hist),
               "best_epoch": best_epoch, "best_val_loss": best_loss,
               "best_val_acc": float(best_row["val_acc"]), "best_val_macro_f1": float(best_row["val_macro_f1"]),
               "mean_secs_per_epoch": sum(secs) / len(secs), "total_train_secs": sum(secs),
               "stopped_early": stopped_early}
    save_json(summary, run_dir / "summary.json")
    print(f"Done. Best epoch {best_epoch}: val loss {best_loss:.4f}, acc {summary['best_val_acc']:.3f}, "
          f"macro-F1 {summary['best_val_macro_f1']:.3f}. {summary['mean_secs_per_epoch']:.1f}s/epoch.")
    return summary


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)  # show each epoch immediately, even when output goes to a file or Colab
    train(parse_args())
