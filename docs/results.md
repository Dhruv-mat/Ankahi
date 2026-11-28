# Ankahi evaluation results

> **Synthetic, preliminary (FLEURS + simulated degradation; not real impaired speech).**
> Clean speech is read speech from Google FLEURS (test split, CC-BY-4.0); the four degraded
> conditions are signal-processing simulations, not recordings of people with speech impairments.
> Numbers here say how the pipeline copes with acoustic degradation, not how it performs for
> dysarthric, post-stroke or whispering users. Real clips will replace this section.

Generated 2026-11-28 21:39 by `uv run python -m eval.run_all` from `logs/synth_nbest.jsonl`.
Clips: 375 (64 FLEURS utterances x 5 conditions). Corrector: ok (ankahi.correct, backend=ollama, history=[], vocab=[]).

## Milestone sign-off (evaluator)

## Milestone sign-off (independent evaluator review, 2026-11-27)

Tests: `py -3.11 -m uv run pytest tests/test_asr.py tests/test_correct.py tests/test_tts.py tests/test_api.py -q` → **70 passed, 0 skipped** (GPU, live Ollama and real end-to-end tests included). `web: npm run build` → OK.

| Milestone | Verdict | Key caveats | Review file |
|---|---|---|---|
| M1 n-best ASR | Signed off with caveats (code done; real-clip eval pending) | real clips not recorded; synthetic hi table stale (N=1, run unfinished); no Tamil accuracy evidence; hi/ta latency ~3 s | [M1.md](reviews/M1.md) |
| M2 LLM correction | Signed off with caveats | corrected WER not yet measured; hand-set confidence misses one-letter meaning flips; Sarvam untested (no key) | [M2.md](reviews/M2.md) |
| M3 Voice + consent | Signed off with caveats | public test voices only (user's own voice pending); Tamil/IndicF5 blocked on HF gate; Hindi output not listen-checked | [M3.md](reviews/M3.md) |
| M4 App | Signed off with caveats (local demo) | **no API auth: fix before a public tunnel with a real voice**; browser click-through pending; no desktop-off fallback host; Sarvam mocked | [M4.md](reviews/M4.md) |
| M5 LoRA lite | pending (training in progress) | n/a | n/a |

## 1. Synthetic set: ASR top-1 vs oracle n-best vs LLM-corrected

Rates in %, corpus-level (sum of errors / sum of reference words or characters), lower is better.
Oracle = best of the 5 hypotheses per clip, chosen with the reference: an upper bound on what
re-ranking/selection could reach, not an achievable system number.
Normalisation (`ankahi.asr.metrics.normalize`): NFC, lowercase, punctuation removed, Hindi nukta
stripped, no transliteration. CER counts characters of the normalised text including spaces.

Conditions: `clean` (FLEURS as-is); `noisy_lowpass` (4th-order Butterworth LP 2.5 kHz + pink
noise, 5 dB SNR); `slow_slurred` (time-stretch 0.75x + LP 1.8 kHz, a crude dysarthria proxy with no
pitch flattening); `whisper` (spectral envelope x random-phase noise excitation, HP 300 Hz);
`severe` (whisper + white noise 10 dB SNR + 0.85x speed). SNR is relative to whole-clip power.

### hi (model: ai4bharat/indicwhisper-medium-hi)

| condition | N | ref words | top-1 WER | oracle WER | corrected WER | top-1 CER | oracle CER | corrected CER | empty top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 25 | 475 | 7.2 | 5.3 | 6.9 | 2.6 | 1.8 | 2.9 | 0 |
| noisy_lowpass | 25 | 475 | 22.3 | 18.9 | 21.9 | 11.7 | 9.2 | 11.4 | 0 |
| slow_slurred | 25 | 475 | 39.6 | 36.6 | 38.7 | 26.3 | 24.7 | 26.2 | 0 |
| whisper | 25 | 475 | 14.7 | 12.0 | 15.2 | 8.1 | 6.4 | 8.2 | 0 |
| severe | 25 | 475 | 76.4 | 67.4 | 70.9 | 53.0 | 47.4 | 50.1 | 0 |

### en (model: openai/whisper-large-v3-turbo)

| condition | N | ref words | top-1 WER | oracle WER | corrected WER | top-1 CER | oracle CER | corrected CER | empty top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 25 | 516 | 6.0 | 3.9 | 8.5 | 2.8 | 1.7 | 5.7 | 0 |
| noisy_lowpass | 25 | 516 | 17.4 | 14.3 | 16.7 | 9.4 | 8.2 | 9.2 | 0 |
| slow_slurred | 25 | 516 | 22.3 | 19.0 | 21.3 | 12.2 | 10.5 | 11.8 | 0 |
| whisper | 25 | 516 | 7.6 | 4.5 | 10.1 | 3.4 | 2.2 | 5.6 | 0 |
| severe | 25 | 516 | 188.8 | 180.6 | 89.5 | 123.0 | 117.3 | 50.6 | 0 |

### ta (model: ai4bharat/indicwhisper-medium-ta)

| condition | N | ref words | top-1 WER | oracle WER | corrected WER | top-1 CER | oracle CER | corrected CER | empty top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 25 | 347 | 22.2 | 17.3 | 21.0 | 5.4 | 3.9 | 5.3 | 0 |
| noisy_lowpass | 25 | 347 | 43.5 | 37.8 | 41.5 | 14.3 | 12.2 | 14.3 | 0 |
| slow_slurred | 25 | 347 | 64.3 | 61.7 | 64.6 | 27.1 | 25.7 | 27.3 | 0 |
| whisper | 25 | 347 | 36.3 | 30.5 | 35.2 | 10.6 | 8.5 | 10.3 | 0 |
| severe | 25 | 347 | 90.8 | 90.2 | 90.5 | 54.6 | 53.1 | 54.5 | 0 |

N = 25 utterances per cell, so differences of a few points between cells are within noise.

### Correction behaviour (ankahi.correct, Ollama, history=[], vocab=[]; reference never passed)

| lang | condition | select | edit | fallback_top1 | needs_confirm | correct p50 ms | correct p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| hi | clean | 25 | 0 | 0 | 0 | 2572 | 3799 |
| hi | noisy_lowpass | 25 | 0 | 0 | 0 | 2583 | 3823 |
| hi | slow_slurred | 25 | 0 | 0 | 2 | 2538 | 3936 |
| hi | whisper | 25 | 0 | 0 | 0 | 2643 | 3736 |
| hi | severe | 22 | 3 | 0 | 3 | 2630 | 4094 |
| en | clean | 24 | 1 | 0 | 1 | 1702 | 2947 |
| en | noisy_lowpass | 25 | 0 | 0 | 0 | 1691 | 3136 |
| en | slow_slurred | 25 | 0 | 0 | 0 | 1737 | 3079 |
| en | whisper | 24 | 1 | 0 | 1 | 1753 | 2896 |
| en | severe | 21 | 3 | 1 | 4 | 2152 | 4272 |
| ta | clean | 25 | 0 | 0 | 0 | 2777 | 3725 |
| ta | noisy_lowpass | 25 | 0 | 0 | 0 | 2826 | 3662 |
| ta | slow_slurred | 25 | 0 | 0 | 1 | 2878 | 3732 |
| ta | whisper | 25 | 0 | 0 | 0 | 2841 | 3746 |
| ta | severe | 24 | 1 | 0 | 8 | 2954 | 3707 |

Correction latency measured with the GPU shared with other jobs.

## 2. ASR latency (synthetic set)

Wall time of the timed `asr` block per clip (model load excluded), RTX GPU **shared with other
agents' jobs (TTS, LLM) during this run**, so these are pessimistic and noisy.

| lang | condition | N | mean audio s | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|
| hi | clean | 25 | 8.2 | 2493 | 5194 |
| hi | noisy_lowpass | 25 | 8.2 | 2372 | 8169 |
| hi | slow_slurred | 25 | 11.0 | 2521 | 3741 |
| hi | whisper | 25 | 8.2 | 2648 | 5158 |
| hi | severe | 25 | 9.7 | 2592 | 18306 |
| en | clean | 25 | 8.8 | 212 | 341 |
| en | noisy_lowpass | 25 | 8.8 | 212 | 321 |
| en | slow_slurred | 25 | 11.7 | 210 | 320 |
| en | whisper | 25 | 8.8 | 248 | 544 |
| en | severe | 25 | 10.3 | 243 | 8510 |
| ta | clean | 25 | 9.4 | 3403 | 4744 |
| ta | noisy_lowpass | 25 | 9.4 | 3478 | 4972 |
| ta | slow_slurred | 25 | 12.6 | 3454 | 5295 |
| ta | whisper | 25 | 9.4 | 3216 | 4753 |
| ta | severe | 25 | 11.1 | 3430 | 4878 |

- hi: N=125, p50 2521 ms, p95 8129 ms
- en: N=125, p50 222 ms, p95 550 ms
- ta: N=125, p50 3418 ms, p95 4981 ms

## 3. Real user clips (eval/manifest.csv)

pending: top-1 / oracle / corrected WER+CER per language and condition on the user's own recordings.

## 4. TORGO: WER before vs after per-user LoRA

pending (logs/torgo_baseline.json and logs/torgo_lora.json not both present).

## 5. Voice: ECAPA speaker similarity (reference vs synthesised)

XTTS v2 cloning of two **public test voices** (LJSpeech en, FLEURS hi), not the user's voice.
Cosine similarity of speechbrain ECAPA embeddings (-1..1, higher = more similar speaker).

| comparison | value |
|---|---:|
| synthetic vs own reference (mean, N=20) | 0.420 |
| synthetic vs other speaker's reference (mean, N=20) | 0.061 |
| real reference A vs real reference B | 0.076 |

Source: logs/voice_recheck.json (recomputed from logs/tts_eval.json WAVs). All 20 scores recomputed independently; max |diff| vs logged = 0.0. Own > impostor in 20/20; lowest own score 0.108.
N = 20 synthesised sentences from 2 voices: indicative only. No same-speaker real-vs-real
baseline (a second real clip of the same speaker) is available, so the own-reference score cannot yet be placed on a
scale of 'how close to the real person'.

## 6. Latency per stage vs 3 s budget

Source: logs/timings.jsonl (per-stage records pooled over all runs so far: benchmarks, synthetic eval, smoke tests; not end-to-end, GPU shared).

| stage | N | p50 ms | p95 ms |
|---|---:|---:|---:|
| asr | 498 | 2291 | 4936 |
| correct | 609 | 2086 | 3804 |
| tts | 47 | 944 | 2072 |

No end-to-end `total` measurements yet, so the 3 s budget cannot be checked; stage
numbers above are pooled across heterogeneous runs.

## Attribution

Clean audio and reference transcripts: Google FLEURS (Conneau et al., 2022), CC-BY-4.0; clip
ids in `eval/synth_attribution.csv`. Selection: first 25 utterances per language in test-split
stream order with duration 3-12 s, repeated sentence ids skipped. 13 English source clips are
very low-level (RMS < -60 dBFS) and one Tamil clip clips at full scale; kept as-is in `clean`
(levels in `logs/synth_levels.csv`).
