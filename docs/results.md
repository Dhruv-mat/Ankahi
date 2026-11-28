# Ankahi evaluation results

> **Synthetic, preliminary (FLEURS + simulated degradation; not real impaired speech).**
> Clean speech is read speech from Google FLEURS (test split, CC-BY-4.0); the four degraded
> conditions are signal-processing simulations, not recordings of people with speech impairments.
> Numbers here say how the pipeline copes with acoustic degradation, not how it performs for
> dysarthric, post-stroke or whispering users. Real clips will replace this section.

Generated 2026-11-27 18:23 by `uv run python -m eval.run_all` from `logs/synth_nbest.jsonl`.
Clips: 130 (26 FLEURS utterances x 5 conditions). Corrector: pending (Ollama not reachable at http://localhost:11434/api/tags: URLError).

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
| clean | 1 | 24 | 0.0 | 0.0 | pending | 0.0 | 0.0 | pending | 0 |
| noisy_lowpass | 1 | 24 | 33.3 | 29.2 | pending | 17.4 | 16.5 | pending | 0 |
| slow_slurred | 1 | 24 | 37.5 | 29.2 | pending | 23.5 | 18.3 | pending | 0 |
| whisper | 1 | 24 | 8.3 | 4.2 | pending | 2.6 | 1.7 | pending | 0 |
| severe | 1 | 24 | 79.2 | 75.0 | pending | 56.5 | 53.9 | pending | 0 |

### en (model: openai/whisper-large-v3-turbo)

| condition | N | ref words | top-1 WER | oracle WER | corrected WER | top-1 CER | oracle CER | corrected CER | empty top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 25 | 516 | 6.0 | 3.9 | pending | 2.8 | 1.7 | pending | 0 |
| noisy_lowpass | 25 | 516 | 17.4 | 14.3 | pending | 9.4 | 8.2 | pending | 0 |
| slow_slurred | 25 | 516 | 22.3 | 19.0 | pending | 12.2 | 10.5 | pending | 0 |
| whisper | 25 | 516 | 6.6 | 4.5 | pending | 3.3 | 2.3 | pending | 0 |
| severe | 25 | 516 | 66.3 | 59.9 | pending | 41.7 | 38.5 | pending | 0 |

N = 25 utterances per cell, so differences of a few points between cells are within noise.

## 2. ASR latency (synthetic set)

Wall time of the timed `asr` block per clip (model load excluded), RTX GPU **shared with other
agents' jobs (TTS, LLM) during this run**, so these are pessimistic and noisy.

| lang | condition | N | mean audio s | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|
| hi | clean | 1 | 9.1 | 3310 | 3310 |
| hi | noisy_lowpass | 1 | 9.1 | 2608 | 2608 |
| hi | slow_slurred | 1 | 12.2 | 2629 | 2629 |
| hi | whisper | 1 | 9.1 | 2884 | 2884 |
| hi | severe | 1 | 10.7 | 2858 | 2858 |
| en | clean | 25 | 8.8 | 212 | 341 |
| en | noisy_lowpass | 25 | 8.8 | 212 | 321 |
| en | slow_slurred | 25 | 11.7 | 210 | 320 |
| en | whisper | 25 | 8.8 | 215 | 329 |
| en | severe | 25 | 10.3 | 225 | 353 |

- hi: N=5, p50 2858 ms, p95 3225 ms
- en: N=125, p50 216 ms, p95 341 ms

## 3. Real user clips (eval/manifest.csv)

pending: top-1 / oracle / corrected WER+CER per language and condition on the user's own recordings.

## 4. TORGO: WER before vs after per-user LoRA

pending

## 5. Voice: ECAPA speaker similarity (reference vs synthesised)

pending

## 6. End-to-end latency per stage vs 3 s budget

pending (VAD, ASR, correction, TTS, total; p50/p95).

## Attribution

Clean audio and reference transcripts: Google FLEURS (Conneau et al., 2022), CC-BY-4.0; clip
ids in `eval/synth_attribution.csv`. Selection: first 25 utterances per language in test-split
stream order with duration 3-12 s, repeated sentence ids skipped. 13 English source clips are
very low-level (RMS < -60 dBFS) and one Tamil clip clips at full scale; kept as-is in `clean`
(levels in `logs/synth_levels.csv`).
