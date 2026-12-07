| Model | Params | s / epoch | Epochs (best) | Test acc | Test macro-F1 | FMA-3 acc | GTZAN-3 acc | Gap |
|---|---|---|---|---|---|---|---|---|
| CNN | 405,192 | 157.9 | 40 (30) | 0.527 ± 0.012 | 0.524 ± 0.010 | 0.783 ± 0.012 | 0.608 ± 0.025 | 0.176 |
| BiLSTM | 397,832 | 13.3 | 28 (18) | 0.374 ± 0.002 | 0.365 ± 0.003 | 0.666 ± 0.030 | 0.398 ± 0.028 | 0.268 |
| CRNN | 389,384 | 119.1 | 45 (35) | 0.512 ± 0.009 | 0.511 ± 0.006 | 0.767 ± 0.027 | 0.550 ± 0.009 | 0.217 |

30 s clips. Mean ± std over 3 seeds. FMA-3 / GTZAN-3: accuracy on Hip-Hop, Pop and Rock only, with predictions restricted to those 3 classes. Gap = FMA-3 minus GTZAN-3 (drop caused by the dataset shift). s / epoch and epochs are from the first seed.
