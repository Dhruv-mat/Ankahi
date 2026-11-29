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
