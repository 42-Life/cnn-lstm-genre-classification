"""
Evaluate trained runs on the FMA test split and the GTZAN cross-dataset test.

Usage (from the repo root):
    python -m src.evaluate --run_dir runs/cnn_30s_seed0 --data_dir data/spectrograms
    python -m src.evaluate --all runs --data_dir data/spectrograms            # every run -> results/summary.csv
    python -m src.evaluate --all runs --data_dir data/spectrograms --eval_crop_seconds 10
        # test 30 s models on 10 s centre crops (cheap clip-length study, no retraining)

For each run this loads best.pt (lowest validation loss) and writes, inside the run folder:
    metrics.json         (or metrics_eval{S}s.json with --eval_crop_seconds)
    preds_test.npz       ids, labels, logits on the FMA test split
    preds_gtzan.npz      the same for GTZAN

GTZAN only shares Hip-Hop, Pop and Rock with FMA. We report:
    gtzan3_*   predictions restricted to those 3 classes (argmax over their 3 logits)
    fma3_*     the same restriction on FMA test clips of those 3 genres (fair comparison;
               the gap between fma3 and gtzan3 measures the effect of the dataset shift)
    gtzan8_acc unrestricted 8-way accuracy, and gtzan_where: a 3 x 8 table of where GTZAN
               clips actually land among all 8 FMA genres
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src.dataset import BatchTransform, load_split, load_stats, make_loader
from src.models import build_model
from src.utils import (append_csv_row, count_params, crop_frames, get_device, load_genres,
                       load_json, save_json)

OVERLAP = ["Hip-Hop", "Pop", "Rock"]


# Used assistive AI to generate code for the batched prediction loop; verified it is what we wanted before applying.
@torch.no_grad()
def predict(model, transform, loader, device, amp=False):
    """Logits (N, C) float32 and labels (N,) on the CPU. Puts model and transform in eval mode."""
    model.eval()
    transform.eval()
    all_logits, all_y = [], []
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(transform(xb))
        all_logits.append(logits.float().cpu())
        all_y.append(yb)
    return torch.cat(all_logits), torch.cat(all_y)


# Used assistive AI to generate code for loss / accuracy / macro-F1 with sklearn; verified it is what we wanted before applying.
def basic_metrics(logits, y, n_classes):
    pred = logits.argmax(1).numpy()
    yt = y.numpy()
    return {
        "loss": F.cross_entropy(logits, y).item(),
        "acc": accuracy_score(yt, pred),
        "macro_f1": f1_score(yt, pred, labels=list(range(n_classes)), average="macro", zero_division=0),
    }


def restricted_metrics(logits, y, class_idx):
    """Accuracy / macro-F1 when only the classes in class_idx are allowed (clips of other genres are skipped)."""
    class_idx = list(class_idx)
    keep = np.isin(y.numpy(), class_idx)
    if keep.sum() == 0:
        return {"acc": float("nan"), "macro_f1": float("nan"), "n": 0}, None
    sub = logits[keep][:, class_idx]
    pred = np.asarray(class_idx)[sub.argmax(1).numpy()]
    yt = y.numpy()[keep]
    cm = confusion_matrix(yt, pred, labels=class_idx)
    return {"acc": accuracy_score(yt, pred),
            "macro_f1": f1_score(yt, pred, labels=class_idx, average="macro", zero_division=0),
            "n": int(keep.sum())}, cm


# Used assistive AI to generate code for loading a trained model from its checkpoint; verified it is what we wanted before applying.
def load_run_model(run_dir, n_classes, device):
    cfg = load_json(Path(run_dir) / "config.json")
    model = build_model(cfg["model"], n_classes=n_classes, **cfg.get("model_kwargs", {}))
    ckpt = torch.load(Path(run_dir) / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    return model.to(device), cfg, ckpt


def evaluate_run(run_dir, data_dir, eval_crop_seconds=None, batch_size=64, device=None, genres_file="genres.json"):
    run_dir = Path(run_dir)
    device = device or get_device()
    genres = load_genres(data_dir, genres_file)
    n_classes = len(genres)
    model, cfg, ckpt = load_run_model(run_dir, n_classes, device)
    seconds = eval_crop_seconds if eval_crop_seconds is not None else cfg.get("crop_seconds")
    mean, std = load_stats(data_dir)
    transform = BatchTransform(mean, std, frames=crop_frames(seconds), augment=False).to(device).eval()
    amp = device.type == "cuda"
    overlap_idx = [genres.index(g) for g in OVERLAP]

    # ---- FMA test split ----
    x, y, ids = load_split(data_dir, "test")
    logits, y = predict(model, transform, make_loader(x, y, batch_size, False, device), device, amp)
    pred = logits.argmax(1).numpy()
    m = {"run": run_dir.name, "model": cfg["model"], "train_seconds": cfg.get("crop_seconds") or 30,
         "eval_seconds": seconds or 30, "seed": cfg["seed"], "params": count_params(model),
         "best_epoch": ckpt.get("epoch")}
    test = basic_metrics(logits, y, n_classes)
    m.update({f"test_{k}": v for k, v in test.items()})
    fma3, fma3_cm = restricted_metrics(logits, y, overlap_idx)
    m.update({"fma3_acc": fma3["acc"], "fma3_macro_f1": fma3["macro_f1"]})
    details = {
        "genres": genres,
        "test_report": classification_report(y.numpy(), pred, labels=list(range(n_classes)),
                                             target_names=genres, output_dict=True, zero_division=0),
        "test_confusion": confusion_matrix(y.numpy(), pred, labels=list(range(n_classes))).tolist(),
        "fma3_confusion": fma3_cm.tolist() if fma3_cm is not None else None,
    }
    suffix = "" if eval_crop_seconds is None else f"_eval{eval_crop_seconds:g}s"
    np.savez(run_dir / f"preds_test{suffix}.npz", ids=ids.numpy(), y=y.numpy(), logits=logits.numpy())

    # ---- GTZAN cross-dataset test ----
    if (Path(data_dir) / "gtzan_x.npy").exists():
        gx, gy, gids = load_split(data_dir, "gtzan")
        glogits, gy = predict(model, transform, make_loader(gx, gy, batch_size, False, device), device, amp)
        g3, g3_cm = restricted_metrics(glogits, gy, overlap_idx)
        gpred8 = glogits.argmax(1).numpy()
        where = np.zeros((len(OVERLAP), n_classes), dtype=int)
        for row, c in enumerate(overlap_idx):
            where[row] = np.bincount(gpred8[gy.numpy() == c], minlength=n_classes)
        m.update({"gtzan3_acc": g3["acc"], "gtzan3_macro_f1": g3["macro_f1"],
                  "gtzan8_acc": accuracy_score(gy.numpy(), gpred8), "gtzan_n": g3["n"]})
        details.update({"gtzan3_confusion": g3_cm.tolist() if g3_cm is not None else None,
                        "gtzan_where": where.tolist()})
        np.savez(run_dir / f"preds_gtzan{suffix}.npz", ids=gids.numpy(), y=gy.numpy(), logits=glogits.numpy())

    save_json({"summary": m, **details}, run_dir / f"metrics{suffix}.json")
    return m


def main():
    # Used assistive AI to generate code for the command-line argument parsing; verified it is what we wanted before applying.
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run_dir", nargs="+", help="one or more run folders")
    src.add_argument("--all", metavar="RUNS_DIR", help="evaluate every run folder in RUNS_DIR that has best.pt")
    ap.add_argument("--data_dir", default="data/spectrograms")
    ap.add_argument("--genres_file", default="genres.json")
    ap.add_argument("--eval_crop_seconds", type=float, default=None)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--out", default="results/summary.csv", help="CSV that gets one row per run (rewritten)")
    args = ap.parse_args()

    run_dirs = args.run_dir or sorted(p.parent for p in Path(args.all).glob("*/best.pt"))
    if not run_dirs:
        raise SystemExit("No runs with best.pt found.")
    out = Path(args.out)
    if args.eval_crop_seconds is not None and args.out == ap.get_default("out"):
        out = out.with_name(f"summary_eval{args.eval_crop_seconds:g}s.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)

    device = get_device()
    for rd in run_dirs:
        m = evaluate_run(rd, args.data_dir, args.eval_crop_seconds, args.batch_size, device, args.genres_file)
        append_csv_row(out, m)
        line = f"{m['run']:28s} test acc {m['test_acc']:.3f}  macro-F1 {m['test_macro_f1']:.3f}  FMA-3 acc {m['fma3_acc']:.3f}"
        if "gtzan3_acc" in m:
            line += f"  GTZAN-3 acc {m['gtzan3_acc']:.3f}"
        print(line)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
