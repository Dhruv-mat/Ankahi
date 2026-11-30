# Honest check: how optimistic are the v2 numbers?

The v2 recipe was chosen on the same 5-fold CV that reported it. `eval/nested_check.py` re-runs the selection **nested**: for each outer fold, the sweep's candidate configs are compared on the other four folds only, and the winner is scored on the held-out fold. Same cached predictions, no retraining. WER strict, pooled; Δ vs v1 with paired sentence-bootstrap 95 % CI.

| lang | estimate | top-1 WER | best-of-3 WER | Δ top-1 vs v1 [95 % CI] |
|---|---|---|---|---|
| hi | v1 (live before) | 52.5 % | 43.2 % | - |
| hi | naive CV, best single config | 42.1 % | 38.2 % | -10.4 [-18.2, -3.7] |
| hi | naive CV, v2 (3-seed average) = headline | 39.9 % | 38.2 % | -12.6 [-19.9, -6.2] |
| hi | **nested**, selected single config | 45.9 % | 40.4 % | -6.6 [-12.1, -1.6] |
| hi | **nested**, selected config (+avg when it is the winner) | 44.8 % | 38.8 % | -7.6 [-13.2, -2.3] |
| hi | (configs chosen per outer fold) | lr_x2, aug, lr_x2, fresh_r32_L24, lr_x2 | | |
| en | v1 (live before) | 48.1 % | 37.6 % | - |
| en | naive CV, best single config | 34.3 % | 28.1 % | -13.8 [-23.1, -4.8] |
| en | naive CV, v2 (3-seed average) = headline | 33.8 % | 26.2 % | -14.3 [-23.9, -5.7] |
| en | **nested**, selected single config | 34.3 % | 28.1 % | -13.8 [-23.1, -4.8] |
| en | **nested**, selected config (+avg when it is the winner) | 33.8 % | 26.2 % | -14.3 [-23.9, -5.7] |
| en | (configs chosen per outer fold) | aug, aug, aug, aug, aug | | |

## Fresh held-out split (never used for training or selection)
The user's held-out Personalise takes (`data/personal/lora_manifest.csv` split=test), production adapters, WER strict:

| lang | n | base | v1 | v2 (live) |
|---|---|---|---|---|
| hi | 7 | 62.9 % | 48.6 % | 48.6 % |
| en | 8 | 51.1 % | 40.4 % | 46.8 % |

Too small to separate v1 from v2 (a few words); both personal models beat the base model.

## Out-of-sample check of the recipe choice: TORGO
The v2 recipe (augmentation + 3-seed average) was chosen on the user's data. Applied unchanged to 8 real dysarthric
speakers it is better than the v1 recipe on **8 of 8** speakers (point estimates; CI excludes 0 for M01 −8.8 and M05
−3.8 pts) and better than the base model on 8 of 8 ([torgo-v2.md](torgo-v2.md)). The recipe choice generalises; the
size of the gain on the user's own data is best read from the nested numbers above.

## Less optimistic numbers to quote next to the CV headline
| lang | CV headline (v2) | nested-CV | held-out (n=7/8) |
|---|---|---|---|
| hi | 39.9 % | **44.8 %** | 48.6 % |
| en | 33.8 % | **33.8 %** | 46.8 % |
