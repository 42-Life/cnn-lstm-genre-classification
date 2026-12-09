"""
Extra figures that go beyond src/plots.py. They answer the questions the first set leaves open:
is a difference between models bigger than noise, which confusions are stable across seeds,
where exactly does GTZAN generalization fail, and why.

Usage (from the repo root, after src.evaluate):
    python -m src.plots_extra                                   # every figure it has data for
    python -m src.plots_extra --only model_differences headline_ci
    python -m src.plots_extra --data_dir data/spectrograms      # also the two spectrogram figures

Reads (no retraining needed):
    runs/{model}_30s_seed{N}/  preds_test.npz, preds_gtzan.npz, history.csv, summary.json
    results/summary.csv, results/summary_eval{S}s.csv
    data/spectrograms/         train_x/y.npy, gtzan_x/y.npy      (domain_shift, examples only)
    genres.json
Writes PNGs (200 dpi) to results/figures/ and results/pairwise_differences.csv.
Figures whose data does not exist are skipped with a message.

Statistics note: bootstrap intervals resample the TEST CLIPS (same resample for every model, so
comparisons are paired) and average over seeds. They capture test-sample noise. Seed-to-seed
training noise is shown separately as individual seed marks, because 3 seeds are too few for
a reliable interval on it.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# Reuse the look, colours and helpers of plots.py so every figure matches.
from src.plots import BLUES, COLORS, GRID, INK, INK2, LABELS, MODELS, read_csv, save  # noqa: E402

OVERLAP = ["Hip-Hop", "Pop", "Rock"]       # the genres FMA and GTZAN share
FMA_COLOR, GTZAN_COLOR = INK, "#c2185b"    # dataset colours (distinct from the model colours)
CHARTS = ["headline_ci", "model_differences", "confusion_mean", "per_genre_f1_mean",
          "generalization_per_genre", "clip_length_zoom", "training_seeds", "efficiency",
          "domain_shift", "examples", "data_size"]


# ---------------------------------------------------------------------------
# Loading and small metrics helpers
# ---------------------------------------------------------------------------
def find_runs(runs_dir):
    """{model: [run_dir, ...]} for the standard 30 s runs that have saved predictions, ordered by seed."""
    out = {}
    for m in MODELS:
        dirs = sorted(Path(runs_dir).glob(f"{m}_30s_seed*"), key=lambda p: int(p.name.split("seed")[-1]))
        dirs = [d for d in dirs if (d / "preds_test.npz").exists()]
        if dirs:
            out[m] = dirs
    return out


def load_preds(run_dir, kind):
    """(ids, y, logits) for 'test' (FMA) or 'gtzan'. Returns None if the file is missing."""
    p = Path(run_dir) / f"preds_{kind}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    return z["ids"], z["y"].astype(np.int64), z["logits"]


def load_all(runs, kind):
    """{model: [(ids, y, logits) per seed]}; None if any run lacks the file or the clip order differs."""
    out = {m: [load_preds(d, kind) for d in dirs] for m, dirs in runs.items()}
    if any(p is None for v in out.values() for p in v):
        return None
    ref = next(iter(out.values()))[0][0]
    for v in out.values():
        for ids, _, _ in v:
            if not np.array_equal(ids, ref):
                raise SystemExit(f"Runs were not evaluated on the same {kind} clips; cannot compare them.")
    return out


def predict_classes(logits, genres, restrict):
    """Predicted class index. restrict=True: argmax over only Hip-Hop/Pop/Rock (3-way), as in evaluate.py."""
    if not restrict:
        return logits.argmax(1)
    idx = np.array([genres.index(g) for g in OVERLAP])
    return idx[logits[:, idx].argmax(1)]


def correctness(data, genres, restrict):
    """{model: (n_seeds, n_clips) bool array} of whether each clip was classified correctly."""
    return {m: np.stack([predict_classes(lg, genres, restrict) == y for _, y, lg in per_seed])
            for m, per_seed in data.items()}


# Used assistive AI to generate code for per-class F1 from a confusion matrix; verified it is what we wanted before applying.
def f1_per_class(y, pred, n_classes):
    cm = np.bincount(y * n_classes + pred, minlength=n_classes ** 2).reshape(n_classes, n_classes).astype(float)
    tp = np.diag(cm)
    prec, rec = tp / np.maximum(cm.sum(0), 1), tp / np.maximum(cm.sum(1), 1)
    return np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)


# Used assistive AI to generate code for the row-normalized confusion matrix; verified it is what we wanted before applying.
def rownorm_confusion(y, pred, n_classes):
    cm = np.bincount(y * n_classes + pred, minlength=n_classes ** 2).reshape(n_classes, n_classes).astype(float)
    return cm / np.maximum(cm.sum(1, keepdims=True), 1)


# Used assistive AI to generate code for bootstrap resample indices; verified it is what we wanted before applying.
def boot_indices(n, n_boot, seed=0):
    """Clip indices for n_boot bootstrap resamples. The SAME indices are used for every model (paired)."""
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


# Used assistive AI to generate code for dot-plot axis styling; verified it is what we wanted before applying.
def style_dotplot(ax):
    ax.grid(False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)


# ---------------------------------------------------------------------------
# 1. Headline accuracy with confidence intervals and chance level
# ---------------------------------------------------------------------------
def fig_headline_ci(runs, genres, out_dir, n_boot):
    """Accuracy per model with a 95% bootstrap interval over test clips, FMA and GTZAN side by side.

    Replaces headline_metrics.png: it shows the uncertainty that matters (test-sample noise), marks
    chance, shows each seed, and puts the cross-dataset result next to the in-domain one.
    """
    panels = [("test", False, "FMA test set, 8 genres", 1 / len(genres)),
              ("gtzan", True, "GTZAN, 3 genres (Hip-Hop / Pop / Rock)", 1 / 3)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.1))
    drawn = False
    for ax, (kind, restrict, title, chance) in zip(axes, panels):
        data = load_all(runs, kind)
        if data is None:
            ax.set_visible(False)
            continue
        drawn = True
        corr = correctness(data, genres, restrict)
        idx = boot_indices(next(iter(corr.values())).shape[1], n_boot)
        lows, highs = [], []
        for row, m in enumerate(corr):
            frac = corr[m].mean(0)                      # per clip: fraction of seeds that got it right
            boots = frac[idx].mean(1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            lows.append(lo); highs.append(hi)
            ax.plot([lo, hi], [row, row], color=COLORS[m], lw=4, solid_capstyle="round", alpha=0.45)
            seeds = corr[m].mean(1)
            ax.plot(seeds, [row] * len(seeds), "|", ms=11, mew=1.5, color=COLORS[m])
            ax.plot(frac.mean(), row, "o", ms=10, color=COLORS[m], mec="white", mew=2, zorder=3)
            ax.text(hi + 0.012, row, f"{frac.mean():.3f}", va="center", fontsize=9, color=INK)
        ax.axvline(chance, color=INK2, ls="--", lw=1)
        ax.text(chance + 0.006, len(corr) - 0.55, f"chance {chance:.1%}", color=INK2, fontsize=8, ha="left")
        ax.set_yticks(range(len(corr)), [LABELS[m] for m in corr])
        ax.set_ylim(len(corr) - 0.4, -0.8)
        ax.set_xlim(max(0, min(lows + [chance]) - 0.06), max(highs) + 0.09)
        ax.set_xlabel("Accuracy")
        ax.set_title(title, loc="left")
        style_dotplot(ax)
    if not drawn:
        plt.close(fig)
        return
    fig.text(0.01, -0.06, "Dot = mean of seeds; thick bar = 95% bootstrap interval over test clips; "
             "tick marks = individual seeds.", color=INK2, fontsize=8)
    fig.tight_layout()
    save(fig, out_dir, "headline_accuracy_ci.png")


# ---------------------------------------------------------------------------
# 2. Paired differences between models (is the gap real?)
# ---------------------------------------------------------------------------
def fig_model_differences(runs, genres, out_dir, results_dir, n_boot):
    """Forest plot of accuracy differences between each pair of models, with paired bootstrap intervals.

    An interval that excludes zero (filled marker) means the gap is larger than test-sample noise.
    The numbers are also written to results/pairwise_differences.csv.
    """
    # Key comparison first; each pair is written "better-expected minus worse-expected" so most gaps read as positive
    pairs = [(a, b) for a, b in [("cnn", "crnn"), ("cnn", "lstm"), ("crnn", "lstm")] if a in runs and b in runs]
    if not pairs:
        return
    panels = [("test", False, "FMA test (8 genres)"), ("gtzan", True, "GTZAN (3 genres)")]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 2.9))
    rows_out = []
    for ax, (kind, restrict, title) in zip(axes, panels):
        data = load_all(runs, kind)
        if data is None:
            ax.set_visible(False)
            continue
        corr = correctness(data, genres, restrict)
        idx = boot_indices(next(iter(corr.values())).shape[1], n_boot)
        for row, (a, b) in enumerate(pairs):
            d = corr[a].mean(0) - corr[b].mean(0)
            lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
            mean = d.mean()
            sig = lo > 0 or hi < 0
            ax.plot([100 * lo, 100 * hi], [row, row], color=INK, lw=2.5, solid_capstyle="round")
            ax.plot(100 * mean, row, "o", ms=10, mec=INK, mew=2, mfc=INK if sig else "white", zorder=3)
            ax.text(100 * hi + 0.8, row, f"{100 * mean:+.1f}", va="center", fontsize=9)
            rows_out.append([title, a, b, mean, lo, hi, sig])
        ax.axvline(0, color=INK2, lw=1)
        ax.set_yticks(range(len(pairs)), [f"{LABELS[a]} − {LABELS[b]}" for a, b in pairs])
        ax.set_ylim(len(pairs) - 0.5, -0.5)
        ax.set_xlabel("Accuracy difference (percentage points)")
        ax.set_title(title, loc="left")
        style_dotplot(ax)
    fig.text(0.01, -0.07, "Filled marker: 95% paired-bootstrap interval excludes 0. Hollow: gap is within test-sample noise.",
             color=INK2, fontsize=8)
    fig.tight_layout()
    save(fig, out_dir, "model_differences.png")
    with open(results_dir / "pairwise_differences.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "model_a", "model_b", "acc_diff_a_minus_b", "ci95_low", "ci95_high", "excludes_zero"])
        w.writerows(rows_out)
    print(f"  wrote {results_dir / 'pairwise_differences.csv'}")


# ---------------------------------------------------------------------------
# 3. Confusion matrices and per-genre F1 averaged over seeds
# ---------------------------------------------------------------------------
# Used assistive AI to generate code for drawing an annotated heatmap; verified it is what we wanted before applying.
def draw_matrix(ax, mat, rows, cols, show_rows):
    ax.imshow(mat, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if mat[i, j] >= 0.005:
                ax.text(j, i, f"{100 * mat[i, j]:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if mat[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(rows)), rows if show_rows else [""] * len(rows), fontsize=8)
    ax.grid(False)


def fig_confusion_mean(runs, genres, out_dir):
    """FMA confusion matrices averaged over all seeds (confusion_fma.png shows seed 0 only)."""
    data = load_all(runs, "test")
    if data is None:
        return
    n = len(genres)
    fig, axes = plt.subplots(1, len(data), figsize=(4.6 * len(data), 5.2), squeeze=False)
    for ax, (m, per_seed) in zip(axes[0], data.items()):
        mat = np.mean([rownorm_confusion(y, lg.argmax(1), n) for _, y, lg in per_seed], axis=0)
        draw_matrix(ax, mat, genres, genres, ax is axes[0][0])
        ax.set_title(f"{LABELS[m]}  (mean accuracy {np.mean([np.diag(rownorm_confusion(y, lg.argmax(1), n)).mean() for _, y, lg in per_seed]):.2f})",
                     loc="left", color=INK, fontsize=10)
        ax.set_xlabel("Predicted")
    axes[0][0].set_ylabel("True genre")
    fig.suptitle(f"FMA test set, averaged over {len(next(iter(data.values())))} seeds  (% of each true genre, rows sum to 100)",
                 x=0.01, y=1.0, ha="left", fontsize=11)
    save(fig, out_dir, "confusion_fma_mean.png")


def fig_per_genre_f1_mean(runs, genres, out_dir):
    """Per-genre F1: bars are the mean over seeds, dots are the individual seeds; genres sorted easiest first."""
    data = load_all(runs, "test")
    if data is None:
        return
    n = len(genres)
    f1 = {m: np.array([f1_per_class(y, lg.argmax(1), n) for _, y, lg in ps]) for m, ps in data.items()}  # (seeds, genres)
    order = np.argsort(-np.mean([f.mean(0) for f in f1.values()], axis=0))
    width = 0.8 / len(f1)
    x = np.arange(n)
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for i, (m, f) in enumerate(f1.items()):
        pos = x + (i - (len(f1) - 1) / 2) * width
        ax.bar(pos, f.mean(0)[order], width, color=COLORS[m], edgecolor="white", linewidth=1.5, label=LABELS[m])
        for s in range(f.shape[0]):
            ax.plot(pos, f[s][order], "o", ms=3, color=INK, alpha=0.55, zorder=3)
    ax.set_xticks(x, [genres[i] for i in order])
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1")
    ax.set_title("F1 per genre, FMA test set (bars: mean of seeds, dots: each seed)", loc="left")
    ax.legend(ncol=len(f1), loc="upper left", bbox_to_anchor=(0, -0.1))
    save(fig, out_dir, "per_genre_f1_mean.png")


# ---------------------------------------------------------------------------
# 4. Per-genre generalization to GTZAN
# ---------------------------------------------------------------------------
def fig_generalization_per_genre(runs, genres, out_dir):
    """For Hip-Hop, Pop and Rock: share of clips classified correctly (3-way) on FMA vs GTZAN, per model.

    generalization.png shows only the overall drop; this shows which genre causes it.
    """
    test, gt = load_all(runs, "test"), load_all(runs, "gtzan")
    if test is None or gt is None:
        return
    idx = [genres.index(g) for g in OVERLAP]

    def recalls(per_seed):
        out = []
        for _, y, lg in per_seed:
            pred = predict_classes(lg, genres, True)
            out.append([np.mean(pred[y == c] == c) for c in idx])
        return np.array(out)                              # (seeds, 3)

    fig, axes = plt.subplots(1, len(test), figsize=(4.2 * len(test), 3.6), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], test):
        for off, per_seed, hatch, edge in [(-0.2, test[m], None, COLORS[m]), (0.2, gt[m], "////", COLORS[m])]:
            r = recalls(per_seed)
            pos = np.arange(3) + off
            ax.bar(pos, r.mean(0), 0.38, color=COLORS[m] if hatch is None else "white", edgecolor=edge,
                   hatch=hatch, linewidth=1.5)
            for s in range(r.shape[0]):
                ax.plot(pos, r[s], "o", ms=3, color=INK, alpha=0.55, zorder=3)
            for p, v in zip(pos, r.mean(0)):
                ax.text(p, v + 0.03, f"{v:.2f}", ha="center", fontsize=8)
        ax.set_xticks(range(3), OVERLAP)
        ax.set_ylim(0, 1.1)
        ax.set_title(LABELS[m], loc="left", color=INK)
    axes[0][0].set_ylabel("Share classified correctly (3-way)")
    fig.legend(handles=[Patch(facecolor=INK2, edgecolor="white", label="FMA test"),
                        Patch(facecolor="white", edgecolor=INK2, hatch="////", label="GTZAN")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06), frameon=False)
    fig.suptitle("Which genre loses accuracy on the unseen dataset?  (bars: mean of seeds, dots: each seed)",
                 x=0.01, y=1.03, ha="left", fontsize=11)
    save(fig, out_dir, "generalization_per_genre.png")


# ---------------------------------------------------------------------------
# 5. Clip-length robustness, absolute and relative
# ---------------------------------------------------------------------------
def fig_clip_length_zoom(results_dir, out_dir):
    """Macro-F1 of the 30 s models on shorter test crops: absolute (honest axis) and relative to each model's 30 s score.

    Replaces clip_length.png. The right panel is what makes the models comparable, because the models
    start at different levels. Shaded band = min to max over seeds.
    """
    summary = results_dir / "summary.csv"
    if not summary.exists():
        return
    table = {}                                            # model -> seconds -> {seed: macro-F1}

    def add(r):
        if r["train_seconds"] == 30 and r["run"] == f"{r['model']}_30s_seed{r['seed']}":
            table.setdefault(r["model"], {}).setdefault(int(r["eval_seconds"]), {})[r["seed"]] = r["test_macro_f1"]

    for r in read_csv(summary):
        if r["eval_seconds"] == 30:
            add(r)
    for p in sorted(results_dir.glob("summary_eval*s.csv")):
        for r in read_csv(p):
            add(r)
    table = {m: t for m, t in table.items() if len(t) > 1}
    if not table:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7))
    for m in MODELS:
        if m not in table:
            continue
        secs = sorted(table[m])
        seeds = sorted(set.intersection(*[set(table[m][s]) for s in secs]))
        vals = np.array([[table[m][s][k] for k in seeds] for s in secs])        # (lengths, seeds)
        rel = 100 * vals / vals[secs.index(30)]
        for ax, v in zip(axes, (vals, rel)):
            ax.fill_between(secs, v.min(1), v.max(1), color=COLORS[m], alpha=0.15, lw=0)
            ax.plot(secs, v.mean(1), "o-", color=COLORS[m], ms=7, mec="white", mew=2, label=LABELS[m])
    for ax in axes:
        ax.set_xticks([5, 10, 15, 30])
        ax.set_xlabel("Test clip length (seconds, centre crop)")
    axes[0].set_ylim(0, 0.65)
    axes[0].set_ylabel("Test macro-F1")
    axes[0].set_title("Absolute", loc="left")
    axes[1].axhline(100, color=INK2, lw=1, ls="--")
    axes[1].set_ylabel("% of the model's own 30 s macro-F1")
    axes[1].set_title("Relative to 30 s (zoomed axis)", loc="left")
    axes[1].legend(loc="lower right")
    fig.suptitle("Robustness to shorter test clips (models trained on 30 s clips, not retrained)",
                 x=0.01, y=1.03, ha="left", fontsize=11)
    save(fig, out_dir, "clip_length_robustness.png")


# ---------------------------------------------------------------------------
# 6. Training curves for every seed, with the overfitting gap
# ---------------------------------------------------------------------------
def fig_training_seeds(runs, out_dir):
    """Validation loss, validation-minus-training loss, and validation macro-F1 for every seed of every model."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for m, dirs in runs.items():
        for k, d in enumerate(dirs):
            if not (d / "history.csv").exists():
                continue
            h = read_csv(d / "history.csv")
            ep = np.array([r["epoch"] for r in h])
            tl, vl = np.array([r["train_loss"] for r in h]), np.array([r["val_loss"] for r in h])
            kw = dict(color=COLORS[m], alpha=0.7, lw=1.4, label=LABELS[m] if k == 0 else None)
            axes[0].plot(ep, vl, **kw)
            axes[0].plot(ep[vl.argmin()], vl.min(), "o", ms=5, color=COLORS[m], mec="white", mew=1.5)
            axes[1].plot(ep, vl - tl, **kw)
            axes[2].plot(ep, [r["val_macro_f1"] for r in h], **kw)
    for ax, t in zip(axes, ["Validation loss", "Validation loss minus training loss", "Validation macro-F1"]):
        ax.set_title(t, loc="left")
        ax.set_xlabel("Epoch")
    axes[1].axhline(0, color=INK2, lw=1)
    axes[2].set_ylim(0, 1)
    axes[0].legend(loc="upper right")
    fig.text(0.01, -0.05, "One line per seed; dots mark each seed's best epoch. Training loss is measured with dropout and "
             "augmentation on, so the true gap is larger than shown.", color=INK2, fontsize=8)
    save(fig, out_dir, "training_curves_seeds.png")


# ---------------------------------------------------------------------------
# 7. Accuracy versus training cost
# ---------------------------------------------------------------------------
def fig_efficiency(runs, genres, out_dir):
    """Macro-F1 against total training time per run (log scale). Parameter counts are matched; compute is not."""
    data = load_all(runs, "test")
    if data is None:
        return
    n = len(genres)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for m, per_seed in data.items():
        f1 = [f1_per_class(y, lg.argmax(1), n).mean() for _, y, lg in per_seed]
        mins = [json.loads((d / "summary.json").read_text())["total_train_secs"] / 60
                for d in runs[m] if (d / "summary.json").exists()]
        if not mins:
            continue
        ax.errorbar(np.mean(mins), np.mean(f1), xerr=np.std(mins), yerr=np.std(f1, ddof=1) if len(f1) > 1 else None,
                    fmt="o", ms=11, color=COLORS[m], mec="white", mew=2, ecolor=INK2, capsize=3)
        # CNN and CRNN sit almost on top of each other, so put one label above its dot and one below
        dy, va = {"cnn": (10, "bottom"), "crnn": (-10, "top")}.get(m, (-4, "top"))
        ax.annotate(f"{LABELS[m]}\n{np.mean(mins):.0f} min / run", (np.mean(mins), np.mean(f1)),
                    xytext=(-12 if m in ("cnn", "crnn") else 10, dy), textcoords="offset points", fontsize=9,
                    color=INK, va=va, ha="right" if m in ("cnn", "crnn") else "left")
    ax.set_xscale("log")
    ax.set_ylim(0, 0.7)
    ax.set_xlabel("Total training time per run (minutes, log scale)")
    ax.set_ylabel("FMA test macro-F1")
    ax.set_title("Accuracy vs. training cost (all models ≈ 390-405k parameters)", loc="left")
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.text(0.99, 0.02, "Time depends on the GPU and on early stopping.", transform=ax.transAxes,
            ha="right", color=INK2, fontsize=8)
    save(fig, out_dir, "efficiency_tradeoff.png")


# ---------------------------------------------------------------------------
# 8. Why GTZAN is hard: the same genre sounds different in the two datasets
# ---------------------------------------------------------------------------
def fig_domain_shift(data_dir, genres, out_dir, n_per=200):
    """Typical spectrum (median over time, mean over clips) of Hip-Hop, Pop and Rock in FMA train vs GTZAN.

    A systematic gap between the lines (overall loudness, treble roll-off) is evidence that part of the
    cross-dataset drop is a shift in recording and mastering, not a failure of the models.
    Median over time is used so zero-padded (silent) frames in short FMA clips do not distort the curve.
    """
    d = Path(data_dir)
    if not all((d / f).exists() for f in ["train_x.npy", "train_y.npy", "gtzan_x.npy", "gtzan_y.npy"]):
        print("  skipped domain_shift: train/gtzan arrays not found in", d)
        return
    sources = [("FMA train", np.load(d / "train_x.npy", mmap_mode="r"), np.load(d / "train_y.npy"), FMA_COLOR, "-"),
               ("GTZAN", np.load(d / "gtzan_x.npy", mmap_mode="r"), np.load(d / "gtzan_y.npy"), GTZAN_COLOR, "--")]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5), sharey=True)
    for ax, g in zip(axes, OVERLAP):
        c, means = genres.index(g), {}
        for name, x, y, color, ls in sources:
            idx = np.flatnonzero(y == c)
            if len(idx) > n_per:
                idx = np.sort(rng.choice(idx, n_per, replace=False))
            spec = np.median(np.asarray(x[idx], dtype=np.float32), axis=2)       # (clips, 128)
            mu, sd = spec.mean(0), spec.std(0)
            means[name] = mu
            ax.plot(mu, ls, color=color, label=f"{name} (n={len(idx)})")
            ax.fill_between(range(len(mu)), mu - sd, mu + sd, color=color, alpha=0.12, lw=0)
        diff = (means["GTZAN"] - means["FMA train"]).mean()
        ax.set_title(f"{g}   (GTZAN − FMA: {diff:+.1f} dB on average)", loc="left", fontsize=10)
        ax.set_xlabel("Mel bin (low → high frequency)")
    axes[0].set_ylabel("Level (dB)")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle("The same genres sound different in the two datasets  (line: mean over clips, band: ±1 std across clips)",
                 x=0.01, y=1.04, ha="left", fontsize=11)
    save(fig, out_dir, "domain_shift_spectra.png")


# ---------------------------------------------------------------------------
# 9. Representative example spectrograms on a shared colour scale
# ---------------------------------------------------------------------------
def fig_examples(data_dir, genres, out_dir, n_pool=100):
    """One clip per genre: the one with median loudness among a random pool (not hand-picked), shared colour scale."""
    d = Path(data_dir)
    if not (d / "train_x.npy").exists():
        print("  skipped examples: train_x.npy not found in", d)
        return
    x, y = np.load(d / "train_x.npy", mmap_mode="r"), np.load(d / "train_y.npy")
    rng, picks = np.random.default_rng(0), []
    for c in range(len(genres)):
        idx = np.flatnonzero(y == c)
        pool = np.sort(rng.choice(idx, min(n_pool, len(idx)), replace=False))
        loud = np.asarray(x[pool], dtype=np.float32).mean(axis=(1, 2))
        picks.append(pool[np.argsort(loud)[len(pool) // 2]])
    clips = [np.asarray(x[i], dtype=np.float32) for i in picks]
    vmin, vmax = np.percentile(np.concatenate([c.ravel() for c in clips]), [1, 99.5])
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.4), sharex=True, sharey=True)
    for ax, g, clip in zip(axes.flat, genres, clips):
        im = ax.imshow(clip, origin="lower", aspect="auto", cmap="magma", vmin=vmin, vmax=vmax, extent=[0, 30, 0, 128])
        ax.set_title(g, loc="left", fontsize=10)
        ax.grid(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Mel bin")
    for ax in axes[1]:
        ax.set_xlabel("Time (s)")
    fig.colorbar(im, ax=axes, shrink=0.8, label="dB (absolute scale, as the models see it before normalization)")
    fig.suptitle("One representative training clip per genre (median loudness within a random sample)", x=0.01, ha="left", fontsize=11)
    save(fig, out_dir, "example_spectrograms_representative.png")


# ---------------------------------------------------------------------------
# 10. Training-set size
# ---------------------------------------------------------------------------
def fig_data_size(results_dir, out_dir):
    """Accuracy against the number of training clips (25%, 50%, 100% of FMA small), FMA test and GTZAN.

    The 25% and 50% runs (results/summary_datasize.csv) have one seed. At 100% the dot is the mean of the
    standard 30 s runs and the whisker spans their seeds; the hollow ring marks seed 0 alone.
    """
    small, full = results_dir / "summary_datasize.csv", results_dir / "summary.csv"
    if not small.exists() or not full.exists():
        print("  skipped data_size: summary_datasize.csv or summary.csv not found")
        return
    pts = {}                                              # model -> {fraction: [rows]}
    for r in read_csv(small):
        if "_frac" in r["run"]:
            frac = int(r["run"].split("_frac")[1].split("_")[0]) / 100
            pts.setdefault(r["model"], {}).setdefault(frac, []).append(r)
    for r in read_csv(full):
        if r["eval_seconds"] == 30 and r["run"] == f"{r['model']}_30s_seed{r['seed']}":
            pts.setdefault(r["model"], {}).setdefault(1.0, []).append(r)
    pts = {m: v for m, v in pts.items() if len(v) > 1}
    if not pts:
        return
    n_full = 6394
    panels = [("test_acc", "FMA test, 8 genres", 1 / 8), ("gtzan3_acc", "GTZAN, 3 genres (unseen dataset)", 1 / 3)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, (key, title, chance) in zip(axes, panels):
        for m in MODELS:
            if m not in pts:
                continue
            fr = sorted(pts[m])
            x = [round(f * n_full) for f in fr]
            vals = [[r[key] for r in pts[m][f]] for f in fr]
            mean = [np.mean(v) for v in vals]
            ax.plot(x, mean, "o-", color=COLORS[m], ms=8, mec="white", mew=2, lw=2, label=LABELS[m], zorder=3)
            for xi, v in zip(x, vals):
                if len(v) > 1:
                    ax.plot([xi, xi], [min(v), max(v)], color=COLORS[m], lw=2, alpha=0.5)
            seed0 = [r[key] for r in pts[m].get(1.0, []) if r["seed"] == 0]
            if seed0:
                ax.plot(x[-1], seed0[0], "o", ms=9, mfc="none", mec=COLORS[m], mew=1.5, zorder=4)
            dy = {"cnn": 7, "crnn": -7}.get(m, 0)       # CNN and CRNN end close together on FMA
            ax.annotate(f"{mean[-1]:.3f}", (x[-1], mean[-1]), xytext=(10, dy), textcoords="offset points",
                        va="center", fontsize=9, color=INK)
        ax.axhline(chance, color=INK2, ls="--", lw=1)
        ax.text(1599, chance + 0.01, f"chance {chance:.1%}", color=INK2, fontsize=8)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1599, 3198, 6394], ["25%\n1,599 clips", "50%\n3,198 clips", "100%\n6,394 clips"])
        ax.minorticks_off()
        ax.set_xlim(1300, 8600)
        ax.set_ylim(0, 0.8)
        ax.set_ylabel("Accuracy")
        ax.set_title(title, loc="left")
        ax.grid(True, color=GRID, linewidth=0.6)
    axes[0].legend(loc="lower right")
    fig.suptitle("Accuracy vs. training-set size (training clips; validation and test sets unchanged)",
                 x=0.01, y=1.03, ha="left", fontsize=11)
    fig.text(0.01, -0.06, "25% and 50%: one seed each. 100%: mean of 3 seeds (whisker = seed range, ring = seed 0).",
             color=INK2, fontsize=8)
    save(fig, out_dir, "data_size.png")


# ---------------------------------------------------------------------------
def main():
    # Used assistive AI to generate code for the command-line argument parsing; verified it is what we wanted before applying.
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--data_dir", default="data/spectrograms", help="only needed for domain_shift and examples")
    ap.add_argument("--genres_file", default="genres.json")
    ap.add_argument("--only", nargs="+", choices=CHARTS, help="make just these figures")
    ap.add_argument("--n_boot", type=int, default=2000, help="bootstrap resamples")
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    out_dir = results_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    genres = json.loads(Path(args.genres_file).read_text())
    runs = find_runs(args.runs_dir)
    want = set(args.only or CHARTS)
    need_runs = want - {"clip_length_zoom", "domain_shift", "examples", "data_size"}
    if need_runs and not runs:
        print(f"No runs with preds_test.npz found in {args.runs_dir}; skipping the figures that need them.")
        want -= need_runs

    if "headline_ci" in want:
        fig_headline_ci(runs, genres, out_dir, args.n_boot)
    if "model_differences" in want:
        fig_model_differences(runs, genres, out_dir, results_dir, args.n_boot)
    if "confusion_mean" in want:
        fig_confusion_mean(runs, genres, out_dir)
    if "per_genre_f1_mean" in want:
        fig_per_genre_f1_mean(runs, genres, out_dir)
    if "generalization_per_genre" in want:
        fig_generalization_per_genre(runs, genres, out_dir)
    if "clip_length_zoom" in want:
        fig_clip_length_zoom(results_dir, out_dir)
    if "training_seeds" in want:
        fig_training_seeds(runs, out_dir)
    if "efficiency" in want:
        fig_efficiency(runs, genres, out_dir)
    if "domain_shift" in want:
        fig_domain_shift(args.data_dir, genres, out_dir)
    if "examples" in want:
        fig_examples(args.data_dir, genres, out_dir)
    if "data_size" in want:
        fig_data_size(results_dir, out_dir)


if __name__ == "__main__":
    main()
