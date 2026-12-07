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

All numbers are the mean ± standard deviation over 3 training seeds (0, 1, 2), using 30 s clips. Per-run numbers are in `results/summary.csv`.

| Model | Params | Test acc | Test macro-F1 | FMA-3 acc | GTZAN-3 acc | Drop on GTZAN |
|---|---|---|---|---|---|---|
| **CNN** | 405,192 | **52.7 ± 1.2%** | **0.524 ± 0.010** | **78.3 ± 1.2%** | **60.8 ± 2.5%** | **−17.6** |
| CRNN | 389,384 | 51.2 ± 0.9% | 0.511 ± 0.006 | 76.7 ± 2.7% | 55.0 ± 0.9% | −21.7 |
| BiLSTM | 397,832 | 37.4 ± 0.2% | 0.365 ± 0.003 | 66.6 ± 3.0% | 39.8 ± 2.8% | −26.8 |

Test = the FMA small test split (800 clips, 8 genres; chance = 12.5%). FMA-3 and GTZAN-3 cover only Hip-Hop, Pop and Rock, with predictions restricted to those 3 classes (chance = 33%). GTZAN-3 uses 300 clips.

### Findings

- **Convolution is what matters.** The CNN and CRNN beat the BiLSTM by about 15 points at the same parameter budget.
- **Adding an LSTM on top of the CNN did not help.** The CNN matched or beat the CRNN on the FMA test set (2 of 3 seeds) and beat it on GTZAN in all 3 seeds. With seed 0 alone, the CRNN looked slightly ahead, so the extra seeds changed the conclusion.
- **Every model drops 18–27 points on GTZAN.** Part of what each model learns is specific to FMA. The CNN drops the least.
- **Genres:** Hip-Hop (CNN F1 0.80) and Electronic (0.70) are the easiest. Folk (0.28) and Experimental (0.32) are the hardest. On GTZAN, Pop is the most confused genre: the CNN labels 40% of GTZAN Pop clips as Hip-Hop.
- **Clip length (evaluation only):** with the 30 s models tested on shorter crops, macro-F1 at 5 s falls by about 3 points for the CNN, 8 for the CRNN and 2 for the BiLSTM.
- **Training-set size (25%, 50%, 100% of the training clips; `data_size.png`):** FMA test accuracy rises from 44.9% to 52.7% for the CNN and from 44.9% to 51.2% for the CRNN, and is still climbing at 100%, so both are data-limited. The BiLSTM barely changes (34.4%, 32.3%, 37.4%), so the CNN-to-BiLSTM gap widens with more data rather than narrowing. More FMA data does not improve GTZAN accuracy (CNN about 61% at every size). The 25% and 50% runs use one seed each (`results/summary_datasize.csv`).
- **Pooling design (CNN, 1 seed; `results/summary_poolall.csv`):** the original CNN design, which averages over frequency as well as time, scored 55.4% on the FMA test set (macro-F1 0.545) and 61.7% on GTZAN-3, against 52.7% and 60.8% for the final design (time-only averaging, 3 seeds). Keeping frequency position helped on our synthetic development data but was not an improvement on real data. Retrain with `python -m src.train --model cnn --run_name cnn_poolall_30s_seed0 --model_kwargs '{"pool": "all"}'`.
- **Overfitting is mild for the CNN and CRNN.** Training and validation accuracy stay close, and validation loss levels off rather than rising. The BiLSTM overfits after about 10–18 epochs, which early stopping handles.
- **Cost:** on a MacBook M3, one BiLSTM run takes about 6 minutes; a CNN or CRNN run takes about 1.5–2 hours.

### Figures

| | |
|---|---|
| ![FMA test accuracy and macro-F1](results/figures/headline_metrics.png) | ![FMA vs GTZAN on 3 genres](results/figures/generalization.png) |
| ![Per-genre F1](results/figures/per_genre_f1.png) | ![Where GTZAN clips are predicted](results/figures/gtzan_predictions.png) |
| ![Training curves](results/figures/training_curves.png) | ![Clip length](results/figures/clip_length.png) |

More figures in `results/figures/`: training-set size (`data_size.png`), statistical comparison of the models (`model_differences.png`), per-genre generalization (`generalization_per_genre.png`), the spectrum of each genre in FMA vs GTZAN (`domain_shift_spectra.png`), FMA confusion matrices (`confusion_fma.png`, `confusion_fma_mean.png`), example spectrograms (`example_spectrograms.png`, `example_spectrograms_representative.png`) and the mean spectrum per genre (`mean_spectrum_by_genre.png`). `src/plots_extra.py` draws the extra figures.

### Limitations

- The cross-dataset test covers only the 3 genres both datasets share, with 300 GTZAN clips.
- The models are small (about 400k parameters) and trained from scratch, without pretraining.
- 3 seeds per model separate the large gaps from noise. The CNN-vs-CRNN gap on the FMA test set is about one standard deviation, so it is borderline.

