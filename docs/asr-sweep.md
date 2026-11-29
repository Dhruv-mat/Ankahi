# Overnight accuracy push: augmentation, sweep, multi-seed + averaging (5-fold CV vs v1)

Generated 2026-11-30 00:31 by `eval/cv_sweep.py`. Real Personalise takes only (acted mumbling by the user), same sentence-disjoint folds as v1 (`eval/cv_folds.json`), guarded decoder, n-best 5. WER strict pooled over out-of-fold takes; best-of-3 = oracle over the top 3 hypotheses (what patient-pick shows). CI = paired sentence bootstrap (10k) of candidate minus v1. **Selection used the same CV, so the best numbers are optimistic**; promotion requires the top-1 CI to exclude 0.

## Phase: sweep

| lang | config | N takes | top-1 WER | best-of-3 WER | Δ top-1 vs v1 [95 % CI] | Δ best-of-3 vs v1 [95 % CI] | v1 top-1 / best-of-3 |
|---|---|---|---|---|---|---|---|
| hi | xl | 35 | 50.3 % | 47.0 % | -2.2 [-10.7, +5.8] | +3.8 [-4.7, +11.2] | 52.5 / 43.2 % |
| hi | aug | 35 | 43.7 % | 38.2 % | -8.7 [-16.2, -2.7] | -4.9 [-12.7, +1.7] | 52.5 / 43.2 % |
| hi | lr_half | 35 | 49.2 % | 44.3 % | -3.3 [-12.2, +5.4] | +1.1 [-7.3, +8.6] | 52.5 / 43.2 % |
| hi | lr_x2 | 35 | 42.1 % | 38.2 % | -10.4 [-18.2, -3.7] | -4.9 [-13.1, +1.7] | 52.5 / 43.2 % |
| hi | fresh_r8 | 35 | 53.0 % | 45.4 % | +0.5 [-6.6, +8.0] | +2.2 [-5.2, +9.9] | 52.5 / 43.2 % |
| hi | fresh_r16 | 35 | 53.0 % | 45.9 % | +0.5 [-5.7, +6.6] | +2.7 [-4.1, +9.3] | 52.5 / 43.2 % |
| hi | fresh_r32 | 35 | 49.7 % | 42.1 % | -2.7 [-10.6, +5.3] | -1.1 [-8.0, +5.6] | 52.5 / 43.2 % |
| hi | fresh_r32_L6 | 35 | 56.8 % | 49.2 % | +4.4 [-4.4, +13.0] | +6.0 [-2.7, +14.1] | 52.5 / 43.2 % |
| hi | fresh_r32_L24 | 35 | 43.2 % | 37.2 % | -9.3 [-16.2, -3.1] | -6.0 [-14.2, +1.7] | 52.5 / 43.2 % |
| en | aug | 35 | 34.3 % | 28.1 % | -13.8 [-23.1, -4.8] | -9.5 [-18.2, -1.9] | 48.1 / 37.6 % |
| en | r8 | 35 | 38.6 % | 28.6 % | -9.5 [-19.5, -0.5] | -9.0 [-17.9, -1.0] | 48.1 / 37.6 % |
| en | r32 | 35 | 36.7 % | 29.0 % | -11.4 [-21.7, -1.9] | -8.6 [-17.8, -0.0] | 48.1 / 37.6 % |
| en | lr_half | 35 | 44.8 % | 39.5 % | -3.3 [-11.1, +4.3] | +1.9 [-4.2, +8.2] | 48.1 / 37.6 % |
| en | lr_x2 | 35 | 35.7 % | 26.2 % | -12.4 [-21.1, -3.8] | -11.4 [-20.0, -4.1] | 48.1 / 37.6 % |
| en | L8 | 35 | 40.0 % | 34.8 % | -8.1 [-17.5, +0.9] | -2.9 [-10.6, +4.4] | 48.1 / 37.6 % |
| en | L32 | 35 | 40.0 % | 32.9 % | -8.1 [-19.4, +2.8] | -4.8 [-16.5, +6.5] | 48.1 / 37.6 % |

## Phase: seeds

| lang | config | N takes | top-1 WER | best-of-3 WER | Δ top-1 vs v1 [95 % CI] | Δ best-of-3 vs v1 [95 % CI] | v1 top-1 / best-of-3 |
|---|---|---|---|---|---|---|---|
| hi | hi_seed1 | 35 | 40.4 % | 37.2 % | -12.0 [-19.7, -4.7] | -6.0 [-13.3, +0.0] | 52.5 / 43.2 % |
| hi | hi_seed2 | 35 | 44.8 % | 39.3 % | -7.6 [-15.5, -1.1] | -3.8 [-12.3, +3.5] | 52.5 / 43.2 % |
| hi | hi_avg3 | 35 | 39.9 % | 38.2 % | -12.6 [-19.9, -6.2] | -4.9 [-12.4, +1.1] | 52.5 / 43.2 % |
| en | en_seed1 | 35 | 30.9 % | 24.8 % | -17.1 [-26.7, -8.1] | -12.9 [-21.5, -5.2] | 48.1 / 37.6 % |
| en | en_seed2 | 35 | 41.9 % | 32.4 % | -6.2 [-16.1, +3.8] | -5.2 [-14.8, +4.2] | 48.1 / 37.6 % |
| en | en_avg3 | 35 | 33.8 % | 26.2 % | -14.3 [-23.9, -5.7] | -11.4 [-19.9, -3.9] | 48.1 / 37.6 % |

## Recommendation

- **hi**: best = seeds/hi_avg3: top-1 39.9 % vs v1 52.5 % (Δ -12.6, CI [-19.9, -6.2]); best-of-3 38.2 % vs 43.2 %. PROMOTE (CI excludes 0)
- **en**: best = seeds/en_seed1: top-1 30.9 % vs v1 48.1 % (Δ -17.1, CI [-26.7, -8.1]); best-of-3 24.8 % vs 37.6 %. PROMOTE (CI excludes 0)

