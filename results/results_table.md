| Model | Params | s / epoch | Epochs (best) | Test acc | Test macro-F1 | FMA-3 acc | GTZAN-3 acc | Gap |
|---|---|---|---|---|---|---|---|---|
| CNN | 405,192 | 157.9 | 40 (30) | 0.514 | 0.514 | 0.780 | 0.583 | 0.197 |
| BiLSTM | 397,832 | 13.3 | 28 (18) | 0.371 | 0.364 | 0.700 | 0.430 | 0.270 |
| CRNN | 389,384 | 119.1 | 45 (35) | 0.522 | 0.518 | 0.797 | 0.553 | 0.243 |

30 s clips. FMA-3 / GTZAN-3: accuracy on Hip-Hop, Pop and Rock only, with predictions restricted to those 3 classes. Gap = FMA-3 minus GTZAN-3 (drop caused by the dataset shift). s / epoch and epochs are from the first seed.
