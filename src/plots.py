"""
Make every figure and the results table for the paper and slides.

Usage (from the repo root, after src.evaluate):
    python -m src.plots --runs_dir runs --results_dir results

Reads runs/*/history.csv, runs/*/summary.json, runs/*/metrics.json and
results/summary*.csv. Writes PNGs (200 dpi) to results/figures/ and
results/results_table.md. Figures whose data does not exist yet are skipped.

The headline figures use the 30 s runs. If a model has several seeds, bars show the mean
with error bars (std); curves and confusion matrices use the lowest seed.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# One fixed colour per model, used in every figure (colourblind-checked).
MODELS = ["cnn", "lstm", "crnn"]
LABELS = {"cnn": "CNN", "lstm": "BiLSTM", "crnn": "CRNN"}
COLORS = {"cnn": "#257de0", "lstm": "#f47230", "crnn": "#00b894"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 200,
    "savefig.bbox": "tight", "figure.facecolor": "white", "axes.facecolor": "white",
    "lines.linewidth": 2,
})


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
# Used assistive AI to generate code for reading the results CSV with numeric conversion (read_csv, _num); verified it is what we wanted before applying.
def read_csv(path):
    with open(path) as f:
        return [{k: _num(v) for k, v in row.items()} for row in csv.DictReader(f)]


def _num(v):
    try:
        f = float(v)
        return int(f) if f.is_integer() and "." not in v and "e" not in v.lower() else f
    except (TypeError, ValueError):
        return v


def is_standard_run(r):
    """Runs with the default name {model}_{seconds}s_seed{seed}. Runs given a custom --run_name
    (tuning experiments, tests) are left out of the comparison figures."""
    return r["run"] == f"{r['model']}_{r['train_seconds']:g}s_seed{r['seed']}"


def headline_rows(summary):
    """Standard 30 s runs evaluated at 30 s, grouped by model."""
    rows = [r for r in summary if is_standard_run(r) and r["train_seconds"] == 30 and r["eval_seconds"] == 30]
    return {m: sorted([r for r in rows if r["model"] == m], key=lambda r: r["seed"]) for m in MODELS}


def present(groups):
    return [m for m in MODELS if groups.get(m)]


# Used assistive AI to generate code for the mean / standard deviation helper; verified it is what we wanted before applying.
def mean_std(rows, key):
    v = np.array([r[key] for r in rows], dtype=float)
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)


# Used assistive AI to generate code for saving and closing figures; verified it is what we wanted before applying.
def save(fig, out_dir, name):
    path = out_dir / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {path}")


# Used assistive AI to generate code for value labels on bar charts; verified it is what we wanted before applying.
def bar_labels(ax, bars, values, errs=None, fmt="{:.2f}"):
    errs = errs if errs is not None else [0] * len(values)
    for b, v, e in zip(bars, values, errs):
        ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, b.get_height() + (e or 0)),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                    fontsize=8, color=INK)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
# Used assistive AI to generate code for plotting the training curves; verified it is what we wanted before applying.
def fig_training_curves(groups, runs_dir, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    panels = [("train_loss", "Training loss"), ("val_loss", "Validation loss"), ("val_macro_f1", "Validation macro-F1")]
    for m in present(groups):
        hist = read_csv(runs_dir / groups[m][0]["run"] / "history.csv")
        ep = [h["epoch"] for h in hist]
        best = groups[m][0]["best_epoch"]
        for ax, (key, _) in zip(axes, panels):
            ax.plot(ep, [h[key] for h in hist], color=COLORS[m], label=LABELS[m])
            b = next((h for h in hist if h["epoch"] == best), None)
            if b is not None and key != "train_loss":
                ax.plot(best, b[key], "o", ms=7, color=COLORS[m], mec="white", mew=2)
    for ax, (_, title) in zip(axes, panels):
        ax.set_title(title, loc="left")
        ax.set_xlabel("Epoch")
    axes[2].set_ylim(0, 1)
    axes[0].legend(loc="upper right")
    fig.text(0.01, -0.04, "Dots mark the epoch with the lowest validation loss (the checkpoint used for testing).",
             color=INK2, fontsize=8)
    save(fig, out_dir, "training_curves.png")


# Used assistive AI to generate code for the grouped bar chart of test metrics; verified it is what we wanted before applying.
def fig_headline(groups, out_dir):
    ms = present(groups)
    metrics = [("test_acc", "Accuracy"), ("test_macro_f1", "Macro-F1")]
    width = 0.8 / len(ms)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    x = np.arange(len(metrics))
    for i, m in enumerate(ms):
        stats = [mean_std(groups[m], k) for k, _ in metrics]
        means = [s[0] for s in stats]
        errs = [s[1] for s in stats] if len(groups[m]) > 1 else None
        bars = ax.bar(x + (i - (len(ms) - 1) / 2) * width, means, width, yerr=errs, color=COLORS[m],
                      edgecolor="white", linewidth=1.5, label=LABELS[m], capsize=3, ecolor=INK2)
        bar_labels(ax, bars, means, errs)
    ax.set_xticks(x, [t for _, t in metrics])
    ax.set_ylim(0, 1.05)
    ax.set_title("FMA test set (8 genres)", loc="left")
    ax.legend(ncol=len(ms), loc="upper left", bbox_to_anchor=(0, -0.08))
    save(fig, out_dir, "headline_metrics.png")


# Used assistive AI to generate code for the confusion-matrix heatmaps; verified it is what we wanted before applying.
def fig_confusions(groups, runs_dir, out_dir, key, name, title, row_labels=None, col_labels=None):
    ms = [m for m in present(groups) if (runs_dir / groups[m][0]["run"] / "metrics.json").exists()]
    mats = []
    for m in ms:
        met = json.loads((runs_dir / groups[m][0]["run"] / "metrics.json").read_text())
        if met.get(key) is None:
            return
        mats.append(np.array(met[key], dtype=float))
        genres = met["genres"]
    if not mats:
        return
    cols = col_labels or genres
    rows = row_labels or genres
    fig, axes = plt.subplots(1, len(ms), figsize=(4.6 * len(ms), 0.45 * len(rows) + 2.2), squeeze=False)
    for ax, m, cm in zip(axes[0], ms, mats):
        norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(norm, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
        for i in range(norm.shape[0]):
            for j in range(norm.shape[1]):
                if cm[i, j] > 0:
                    ax.text(j, i, f"{100 * norm[i, j]:.0f}", ha="center", va="center", fontsize=7,
                            color="white" if norm[i, j] > 0.55 else INK)
        ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(rows)), rows if ax is axes[0][0] else [""] * len(rows), fontsize=8)
        ax.grid(False)
        ax.set_title(LABELS[m], loc="left", color=INK)
        ax.set_xlabel("Predicted")
    axes[0][0].set_ylabel("True genre")
    fig.suptitle(title + "  (% of each true genre, rows sum to 100)", x=0.01, y=1.06 if len(rows) < 5 else 1.0,
                 ha="left", fontsize=11)
    save(fig, out_dir, name)


def fig_per_genre_f1(groups, runs_dir, out_dir):
    ms = present(groups)
    reports = {}
    for m in ms:
        p = runs_dir / groups[m][0]["run"] / "metrics.json"
        if p.exists():
            reports[m] = json.loads(p.read_text())
    if not reports:
        return
    genres = next(iter(reports.values()))["genres"]
    width = 0.8 / len(reports)
    fig, ax = plt.subplots(figsize=(11, 3.8))
    x = np.arange(len(genres))
    for i, m in enumerate(reports):
        f1 = [reports[m]["test_report"][g]["f1-score"] for g in genres]
        ax.bar(x + (i - (len(reports) - 1) / 2) * width, f1, width, color=COLORS[m], edgecolor="white",
               linewidth=1.5, label=LABELS[m])
    ax.set_xticks(x, genres)
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1")
    ax.set_title("F1 per genre, FMA test set", loc="left")
    ax.legend(ncol=len(reports), loc="upper left", bbox_to_anchor=(0, -0.1))
    save(fig, out_dir, "per_genre_f1.png")


def fig_generalization(groups, out_dir):
    ms = [m for m in present(groups) if "gtzan3_acc" in groups[m][0] and groups[m][0]["gtzan3_acc"] != ""]
    if not ms:
        return
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    x = np.arange(len(ms))
    w = 0.36
    for i, m in enumerate(ms):
        (f, fe), (g, ge) = mean_std(groups[m], "fma3_acc"), mean_std(groups[m], "gtzan3_acc")
        many = len(groups[m]) > 1
        b1 = ax.bar(i - w / 2, f, w, yerr=fe if many else None, color=COLORS[m], edgecolor="white",
                    linewidth=1.5, capsize=3, ecolor=INK2)
        b2 = ax.bar(i + w / 2, g, w, yerr=ge if many else None, color="white", edgecolor=COLORS[m],
                    hatch="////", linewidth=1.5, capsize=3, ecolor=INK2)
        bar_labels(ax, list(b1) + list(b2), [f, g], [fe, ge] if many else None)
    ax.set_xticks(x, [LABELS[m] for m in ms])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Accuracy (Hip-Hop / Pop / Rock only)")
    ax.set_title("Same 3 genres: FMA test vs GTZAN", loc="left")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=INK2, edgecolor="white", label="FMA test (trained-on dataset)"),
                       Patch(facecolor="white", edgecolor=INK2, hatch="////", label="GTZAN (unseen dataset)")],
              loc="upper left", bbox_to_anchor=(0, -0.08), ncol=2)
    save(fig, out_dir, "generalization.png")


def fig_clip_length(summary, results_dir, out_dir):
    """Macro-F1 vs clip length: retrained runs (solid) and 30 s models tested on crops (dashed)."""
    lines = {}
    for r in summary:                                   # retrained at each length
        if is_standard_run(r) and r["train_seconds"] == r["eval_seconds"]:
            lines.setdefault(("retrained", r["model"]), {}).setdefault(r["train_seconds"], []).append(r["test_macro_f1"])
    for p in sorted(results_dir.glob("summary_eval*s.csv")):  # 30 s models, cropped at test time
        for r in read_csv(p):
            if is_standard_run(r) and r["train_seconds"] == 30:
                lines.setdefault(("cropped", r["model"]), {}).setdefault(r["eval_seconds"], []).append(r["test_macro_f1"])
    for r in summary:
        if is_standard_run(r) and r["train_seconds"] == 30 and r["eval_seconds"] == 30:
            if ("cropped", r["model"]) in lines:
                lines[("cropped", r["model"])].setdefault(30, []).append(r["test_macro_f1"])
    lines = {k: v for k, v in lines.items() if len(v) > 1}
    if not lines:
        return
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for (kind, m), pts in sorted(lines.items(), key=lambda kv: (kv[0][0], MODELS.index(kv[0][1]))):
        secs = sorted(pts)
        ys = [np.mean(pts[s]) for s in secs]
        ax.plot(secs, ys, ls="-" if kind == "retrained" else "--", marker="o", ms=7, mec="white", mew=2,
                color=COLORS[m], label=f"{LABELS[m]} ({'trained at that length' if kind == 'retrained' else '30 s model, cropped at test'})")
    ax.set_xlabel("Clip length (seconds)")
    ax.set_ylabel("Test macro-F1")
    ax.set_xticks([5, 10, 15, 30])
    ax.set_ylim(0, 1)
    ax.set_title("How much does each model need to hear?", loc="left")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    save(fig, out_dir, "clip_length.png")


def results_table(groups, runs_dir, results_dir):
    ms = present(groups)
    if not ms:
        return
    def cell(m, key, fmt="{:.3f}"):
        mu, sd = mean_std(groups[m], key)
        return fmt.format(mu) + (f" ± {sd:.3f}" if len(groups[m]) > 1 else "")
    lines = ["| Model | Params | s / epoch | Epochs (best) | Test acc | Test macro-F1 | FMA-3 acc | GTZAN-3 acc | Gap |",
             "|---|---|---|---|---|---|---|---|---|"]
    for m in ms:
        r0 = groups[m][0]
        s = json.loads((runs_dir / r0["run"] / "summary.json").read_text())
        has_g = r0.get("gtzan3_acc", "") != ""
        gap = mean_std(groups[m], "fma3_acc")[0] - mean_std(groups[m], "gtzan3_acc")[0] if has_g else None
        lines.append(f"| {LABELS[m]} | {r0['params']:,} | {s['mean_secs_per_epoch']:.1f} | "
                     f"{s['epochs_run']} ({s['best_epoch']}) | {cell(m, 'test_acc')} | {cell(m, 'test_macro_f1')} | "
                     f"{cell(m, 'fma3_acc')} | {cell(m, 'gtzan3_acc') if has_g else '-'} | "
                     f"{f'{gap:.3f}' if gap is not None else '-'} |")
    seeds = max(len(groups[m]) for m in ms)
    lines.append("")
    lines.append(f"30 s clips. {'Mean ± std over ' + str(seeds) + ' seeds. ' if seeds > 1 else ''}"
                 "FMA-3 / GTZAN-3: accuracy on Hip-Hop, Pop and Rock only, with predictions restricted to those "
                 "3 classes. Gap = FMA-3 minus GTZAN-3 (drop caused by the dataset shift). s / epoch and epochs "
                 "are from the first seed.")
    path = results_dir / "results_table.md"
    path.write_text("\n".join(lines) + "\n")
    print(f"  wrote {path}")


def main():
    # Used assistive AI to generate code for the command-line argument parsing; verified it is what we wanted before applying.
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--results_dir", default="results")
    args = ap.parse_args()
    runs_dir, results_dir = Path(args.runs_dir), Path(args.results_dir)
    out_dir = results_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = results_dir / "summary.csv"
    if not summary_path.exists():
        raise SystemExit(f"{summary_path} not found. Run 'python -m src.evaluate --all {runs_dir}' first.")
    summary = read_csv(summary_path)
    groups = headline_rows(summary)
    if not present(groups):
        raise SystemExit("No 30 s runs in summary.csv.")

    fig_training_curves(groups, runs_dir, out_dir)
    fig_headline(groups, out_dir)
    fig_confusions(groups, runs_dir, out_dir, "test_confusion", "confusion_fma.png", "FMA test set")
    fig_per_genre_f1(groups, runs_dir, out_dir)
    fig_generalization(groups, out_dir)
    fig_confusions(groups, runs_dir, out_dir, "gtzan_where", "gtzan_predictions.png",
                   "Where GTZAN clips land among all 8 FMA genres", row_labels=["Hip-Hop", "Pop", "Rock"])
    fig_clip_length(summary, results_dir, out_dir)
    results_table(groups, runs_dir, results_dir)


if __name__ == "__main__":
    main()
