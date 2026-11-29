# Quality bar on held-out user data (independent evaluator, 2026-11-29)

Command: `PYTHONIOENCODING=utf-8 py -3.11 -m uv run python -m eval.quality_bar` (renders into docs/results.md "Quality bar (held-out user data)", docs/results.json `quality_bar`, docs/charts/phrasebank_quality.png; `eval.run_all` re-renders the section from logs/quality_bar.json). Raw: logs/quality_bar.json, logs/quality_bar_router.jsonl (ids, tiers, timings, flags; no transcripts). All clips are one speaker (the author) and simulated (mumbled); n is small.

## Verdicts
| Bar item | Result | Verdict |
|---|---|---|
| Phrase bank top-1 >= 75 % and top-3 >= 90 % (fused, LOPO-CV, 44 queries, 22 phrases) | top-1 77.3 % (34/44, Wilson 63-87), top-3 84.1 % (37/44, Wilson 71-92) | **FAIL** (top-3 misses by 6 pts; top-1 passes on the point estimate only, lower bound 63 %). Audio DTW alone: 75.0 % / 84.1 %. |
| Personal LoRA beats base by a clear margin | hi dWER -0.143 CI [-0.47, +0.13] (n=7); en -0.106 CI [-0.42, +0.10] (n=8); pooled -0.122 CI [-0.34, +0.05], 6 better / 3 worse / 6 same, sign test p=0.51 | **FAIL as "clear"; directionally positive** (all CIs include 0). My recompute matches logs/personal_ablation.json exactly (6 rows, max diff 0.0). |
| No filler / hallucinated loops; noise -> "Didn't catch that" | 111 routed utterances: final sentence flagged 0; 4 candidate-list entries contain "thank you"/"thanks" absent from the reference; silence/noise 13/14 give tier none, 1/14 (`breathing_like_-30dB_hi`) gives text (tier correct, conf 0.65, needs_confirm) | **FAIL** (strictly: 1 non-"Didn't catch that" on noise; 0 filler/loop in the shown sentence) |
| Latency < 3 s | lighter-load run: total p50 1153 / p95 2492 ms (asr 530/1376, match 200/224, correct 801/971). Contended run (shared GPU, Vaani LoRA training running): p50 2818 / p95 8157 ms | **PASS only when the GPU is not shared**; FAIL under contention. Language switch adds 5-11 s. |

## What was checked
- Phrase-bank mouth framing: 44/44 videos, 8064 frames, face/mouth in frame 98.5 % (per clip min 0.81, median 1.0); old videos were 0-9 %. Framing is fixed, but visual matching is still at chance: visual-only top-1 6.8 % / top-3 18.2 % (chance 4.5 / 13.6) for both mean-pool and DTW. Diagnostic (logs/quality_bar_visual_diag.json): same-phrase vs different-phrase mean cosine 0.820 vs 0.817, untrimmed DTW 11 % top-1, so it is the Auto-AVSR encoder on mumbled hi/en lips, not a pipeline bug. Fusion therefore adds nothing (LOPO fold params: w_max 0.1, same in every fold); fused 77.3 % vs audio 75.0 % is one query.
- Phrase-bank by-quality bins: audio quality does not explain errors (low q_a 80/87 %, mid 79/86 %, high 67/80 % top-1/top-3 for audio DTW; n=15/14/15).
- Router gate (z>=2, margin>=0.3) accepted 19/44 queries with 100 % precision; with a take-1 bank the router reproduced the phrase exactly for 15/22 and had it among the 3 candidates for 18/22.
- LoRA leakage: no normalised-text overlap between the 15 test references and train/phrase-bank/older-eval texts; test set identical to the engineer's. Caveats: same session/room as training; four hi adapters scored on the same 7 clips, best one is live (selection effect, the engineer states choice was on a validation carve-out).
- Router: user_id dhruv, production adapter flags; adapters seen DHRUV_HI_VAANI / DHRUV_EN. Tiers (97 speech clips): asr 36, correct 39, phrasebank+correct 21, none 1. Noise/silence: none 13, correct 1.

## Issues (file:line)
- ankahi/asr / router (no_speech gate): low-level modulated noise (breathing-like, -30 dBFS) passes the VAD and produces a non-empty sentence with confidence 0.65 and needs_confirm=True; router.py:121-130 only returns "none" when the corrector sets no_speech. Fix: reject when ASR no_speech_prob is high or avg logprob is low, or require confidence >= a floor before showing text.
- ankahi/correct/__init__.py:213-215: on an Ollama ReadTimeout the corrector silently retries with OpenAI (ANKAHI_CLOUD_RETRY default "1" when a key exists), sending n-best text derived from the user's recordings off the machine. This happened once in my first run (warm-up call) and 4 times in a second, aborted run before I set ANKAHI_CLOUD_RETRY=0 in eval/quality_bar.py. Not the Anthropic API. Recommend default "0" for personal data.
- Candidate lists can include "thank you"/"thanks" from the n-best (4/111); filter known Whisper phrases out of candidates not only the top-1.
- Ollama ReadTimeouts and 4-14 s ASR calls appear whenever the GPU is shared with training; the 3 s budget is not met then. One personal clip's ASR took 270 s while the training job started (GPU memory pressure).

## What would fix the FAILs
- Phrase-bank top-3: enrol more takes per phrase (2 -> 3-4) and add a style-diverse take; match-notes shows +14 pts top-1 with two enrolled styles. Visual channel: needs an encoder that works on non-English mumbled lips (or fine-tune) before it can contribute; until then drop it from fusion.
- LoRA: needs more held-out sentences (>= 40 clips) or a paired design with more people to get a CI below 0; current evidence is directional.
- Not done: Hindi indic/translit scoring columns (ankahi.asr.metrics.score_all) were not added for lack of turns; WER here uses the fixed strict normalisation.
