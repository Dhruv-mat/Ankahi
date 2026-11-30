# Top-3 near-duplicate filter (item 2 fix from the error analysis)

`eval/dedup_check.py`. Best-of-3 WER strict = the right sentence is one of the 3 options the patient can tap. Current = exact de-duplication; new = also drop options within a small character edit distance of one already shown. Top-1 is identical by construction.

| set | N | top-1 | best-of-3 current | best-of-3 new | lists changed |
|---|---|---|---|---|---|
| torgo_v2 | 1062 | 28.3 % | 22.2 % | 24.8 % | 509 |
| cv_hi | 35 | 39.9 % | 38.2 % | 38.2 % | 23 |
| heldout_hi | 7 | 48.6 % | 37.1 % | 37.1 % | 4 |
| normal_hi | 10 | 4.8 % | 3.2 % | 4.8 % | 10 |
| cv_en | 35 | 33.8 % | 26.2 % | 27.1 % | 23 |
| heldout_en | 8 | 46.8 % | 40.4 % | 42.5 % | 6 |
| normal_en | 10 | 0.0 % | 0.0 % | 0.0 % | 9 |

**Decision: not adopted.** The near-duplicate filter makes best-of-3 worse (TORGO 22.2 → 24.8 %, user en CV 26.2 → 27.1 %,
held-out en 40.4 → 42.5 %, normal hi 3.2 → 4.8 %): the "near-duplicates" often differ exactly in the misrecognised word,
so they are useful options. `top_candidates` stays as is. (Sanity: this independent re-decode reproduces the v2 CV top-1
numbers exactly: hi 39.9 %, en 33.8 %.)
