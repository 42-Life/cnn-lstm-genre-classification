# Music Genre Classification: CNN vs. BiLSTM vs. CRNN

We compare three architectures on log-mel spectrograms to see which classifies music genre best, and which generalizes best to a dataset it has not seen.

- **CNN:** treats the spectrogram as a single-channel image.
- **BiLSTM:** treats the spectrogram as a sequence of frames (128 mel values per frame).
- **CRNN:** conv blocks extract local features, then a BiLSTM models how they change over time.

**Core question:** Does treating a spectrogram as an image or as a sequence work better, and does combining them beat both?

| | Dataset | Details |
|---|---|---|
| Train / val / test | [fma_small](https://github.com/mdeff/fma) | 8,000 clips, 8 balanced genres, official split (6,400 / 800 / 800) |
| Cross-dataset test | [GTZAN](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification) | Only the 3 overlapping genres (Hip-Hop, Pop, Rock), 300 clips |

**Controls:** same splits, same preprocessing, roughly matched parameter counts, same optimizer / scheduler / batch size / early-stopping rule, same augmentation (SpecAugment time + frequency masking, random gain), fixed seeds.

> Code lives in `src/`; notebooks are thin wrappers. Edit locally, push, then `git pull` in Colab. Do not edit code inside Colab.

---

## Setup

### 1. Environment

```bash
git clone https://github.com/42-Life/cnn-lstm-genre-classification.git
cd cnn-lstm-genre-classification
pip install -r requirements.txt
```

You also need `ffmpeg` for MP3 decoding.
On Colab: `apt-get install -y ffmpeg`.

### 2. Get the data (not stored in git)

**FMA** (from the [FMA repo](https://github.com/mdeff/fma)):

```bash
mkdir -p data/raw && cd data/raw
curl -O https://os.unil.cloud.switch.ch/fma/fma_small.zip
curl -O https://os.unil.cloud.switch.ch/fma/fma_metadata.zip
unzip -q fma_small.zip
unzip -q fma_metadata.zip
```

**GTZAN** (Kaggle; requires a Kaggle API token in `~/.kaggle/kaggle.json`, never commit it):

```bash
kaggle datasets download -d andradaolteanu/gtzan-dataset-music-genre-classification
unzip -q gtzan-dataset-music-genre-classification.zip -d gtzan
```

**On Colab:** unzip to local disk (`/content/data/raw`), *not* Drive. Only write processed outputs to Drive.

---

## Running the pipeline

On Colab, open `notebooks/00_colab_runner.ipynb` and run the cells in order. It does every step
below, saves everything that matters to Google Drive, and every step can be resumed after a
disconnect. The commands, run from the repo root:

```bash
# 1. Spectrograms (resumable). --limit 200 first for a smoke test (writes to *_smoke).
python -m src.preprocess --dataset fma
python -m src.preprocess --dataset gtzan

# 2. Train each model (resumable; rerun the same command after a disconnect)
python -m src.train --model cnn
python -m src.train --model lstm
python -m src.train --model crnn

# 3. Evaluate every run on the FMA test split and GTZAN -> results/summary.csv
python -m src.evaluate --all runs

# 4. Figures and results table -> results/figures/, results/results_table.md
python -m src.plots
```

Optional clip-length study: `--crop_seconds 15` (or 10, 5) on `src.train` retrains on shorter
clips; `--eval_crop_seconds 10` on `src.evaluate` tests the 30 s models on shorter crops instead.

### Testing without the dataset

`scripts/make_fake_data.py` writes a small fake dataset in the same format as `preprocess.py`,
so the training and evaluation code can be tested on a laptop in a couple of minutes:

```bash
python scripts/make_fake_data.py
python -m src.train --model cnn --data_dir data/fake --runs_dir runs_test --epochs 3
python -m src.evaluate --all runs_test --data_dir data/fake --out results_test/summary.csv
```

## Code layout

| File | What it does |
|---|---|
| `src/preprocess.py` | Audio → cached log-mel spectrograms (128 × 1292 per 30 s clip) |
| `src/dataset.py` | Loads the cached arrays; per-batch normalization, cropping and augmentation on the GPU |
| `src/models/` | `cnn.py`, `lstm.py`, `crnn.py` (~390–405k parameters each) and the `build_model` factory |
| `src/train.py` | One training loop for every model: AdamW, LR schedule, early stopping, checkpoints, resume |
| `src/evaluate.py` | Accuracy, macro-F1, per-genre report, confusion matrices, GTZAN 3-genre test |
| `src/plots.py` | Every figure and the results table |
| `src/utils.py` | Seeds, device, parameter counts, small file helpers |

## Results

_To be filled in after the final runs (see `results/results_table.md`)._

