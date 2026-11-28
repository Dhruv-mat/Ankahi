# Ankahi evaluation results

> **Synthetic, preliminary (FLEURS + simulated degradation; not real impaired speech).**
> Clean speech is read speech from Google FLEURS (test split, CC-BY-4.0); the four degraded
> conditions are signal-processing simulations, not recordings of people with speech impairments.
> Numbers here say how the pipeline copes with acoustic degradation, not how it performs for
> dysarthric, post-stroke or whispering users. Real clips will replace this section.

Generated 2026-11-29 01:22 by `uv run python -m eval.run_all` from `logs/synth_nbest.jsonl`.
Clips: 375 (64 FLEURS utterances x 5 conditions). Corrector: ok (ankahi.correct, backend=ollama, history=[], vocab=[]).

## Milestone sign-off (independent evaluator review, 2026-11-27; M2, M4, M5 updated 2026-11-28)

Tests: `py -3.11 -m uv run pytest -q` → **77 passed, 0 skipped** (full suite rerun by the evaluator on 2026-11-28, `logs/review_full_tests.log`; GPU, live Ollama and real end-to-end tests included). `web: npm run build` → OK.

| Milestone | Verdict | Key caveats | Review file |
|---|---|---|---|
| M1 n-best ASR | Signed off with caveats (code done; real-clip eval pending) | real clips not recorded; synthetic hi table stale (N=1, run unfinished); no Tamil accuracy evidence; hi/ta latency ~3 s | [M1.md](reviews/M1.md) |
| M2 LLM correction | Signed off with caveats | corrected WER now measured on 375 simulated clips: 54 clips improved, 16 worse, 305 unchanged; gains small (0.4-2 pts, within noise at N=25/cell), **worse on en clean (6.0 -> 8.5) and en whisper (7.6 -> 10.1)** because edit mode deleted a sentence on 1 clip each (both flagged needs_confirm); en severe 188.8 -> 89.5 is loop truncation, not accuracy; hand-set confidence misses one-letter meaning flips; Sarvam untested (no key) | [M2.md](reviews/M2.md) |
| M3 Voice + consent | Signed off with caveats | public test voices only (user's own voice pending); Tamil/IndicF5 blocked on HF gate; Hindi output not listen-checked | [M3.md](reviews/M3.md) |
| M4 App | Signed off with caveats (local demo + token-protected tunnel) | **API auth blocker closed** (22 bypass attempts incl. header spoofing, missing/wrong/case variants all refused; set `ANKAHI_API_TOKEN` before the tunnel); SarvamError -> 502 verified at both call sites but not covered by the test suite; browser click-through pending; no desktop-off fallback host; Sarvam mocked | [M4.md](reviews/M4.md) |
| M5 LoRA lite | **Signed off with caveats** | no leakage (0 test prompts/recordings/audio in train or val; all test prompts unseen). Unseen-prompt WER base -> LoRA: F03 697.6 -> 22.2 % (N=194), M01 2019.1 -> 46.0 % (N=154), F03 5-min adapter 25.3 % (CER 88.8 %, 12.3 % without 2 loop clips). Base WER is ~96 % insertion loops, so the gain on ordinary clips is smaller (exact match 42.8 -> 58.8 % F03, 13.6 -> 37.0 % M01); 2 speakers, same sessions in train and test; base path needs a repetition/length guard; fallback rule is weak | [M5.md](reviews/M5.md) |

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

### 1a. Headline: ours vs baselines (hi, en)

Rates in %, shown as WER / CER. `ours` = default pipeline (IndicWhisper for hi, whisper-large-v3-turbo for en),
N-best of 5 (oracle uses the reference), LLM-corrected = Gemma-3-12B via Ollama. The two baselines are top-1 only,
scored with the same normalisation and corpus-level weighting: **Whisper large-v3** (general multilingual, hi only,
`ankahi.asr.transcribe(model="large-v3")`, beam 5) and **Sarvam saaras:v4** (commercial cloud STT, called with the
exact 16 kHz WAV bytes, `language_code` hi-IN / en-IN). Sarvam cells are scored over the clips that returned a
transcript; failed clips are counted in the cell, not dropped silently. Neither baseline sees the
reference; the language code is supplied to both (as for ours).

#### hi

| condition | N | ours top-1 (WER / CER) | ours oracle-of-5 (WER / CER) | ours + LLM-corrected (WER / CER) | Whisper large-v3 top-1 (WER / CER) | Sarvam saaras:v4 top-1 (WER / CER) |
|---|---:|---:|---:|---:|---:|---:|
| clean | 25 | 7.2 / 2.6 | 5.3 / 1.8 | 6.9 / 2.9 | 25.1 / 8.1 | 5.5 / 1.8 |
| noisy_lowpass | 25 | 22.3 / 11.7 | 18.9 / 9.2 | 21.9 / 11.4 | 39.8 / 20.5 | 12.0 / 6.0 |
| slow_slurred | 25 | 39.6 / 26.3 | 36.6 / 24.7 | 38.7 / 26.2 | 49.9 / 26.5 | 11.8 / 7.0 |
| whisper | 25 | 14.7 / 8.1 | 12.0 / 6.4 | 15.2 / 8.2 | 41.1 / 23.7 | 7.6 / 3.6 |
| severe | 25 | 76.4 / 53.0 | 67.4 / 47.4 | 70.9 / 50.1 | 224.4 / 174.9 | 49.5 / 36.5 |

hi: on synthetic degradation (FLEURS + simulated, N = 25 clips per cell, not real impaired speech) top-1 WER clean to severe is 7.2 to 76.4 for ours, 25.1 to 224.4 for Whisper large-v3, and 5.5 to 49.5 for Sarvam saaras:v4 (a commercial API, 0 failed calls in these two cells); all are measured on the same synthetic clips, so none of this says how they do on real dysarthric or whispered speech.

#### en

| condition | N | ours top-1 (WER / CER) | ours oracle-of-5 (WER / CER) | ours + LLM-corrected (WER / CER) | Sarvam saaras:v4 top-1 (WER / CER) |
|---|---:|---:|---:|---:|---:|
| clean | 25 | 6.0 / 2.8 | 3.9 / 1.7 | 8.5 / 5.7 | 4.8 / 2.5 |
| noisy_lowpass | 25 | 17.4 / 9.4 | 14.3 / 8.2 | 16.7 / 9.2 | 14.3 / 9.2 |
| slow_slurred | 25 | 22.3 / 12.2 | 19.0 / 10.5 | 21.3 / 11.8 | 14.7 / 9.4 |
| whisper | 25 | 7.6 / 3.4 | 4.5 / 2.2 | 10.1 / 5.6 | 7.2 / 3.9 |
| severe | 25 | 188.8 / 123.0 | 180.6 / 117.3 | 89.5 / 50.6 | 47.7 / 31.6 |

en: on synthetic degradation (FLEURS + simulated, N = 25 clips per cell, not real impaired speech) top-1 WER clean to severe is 6.0 to 188.8 for ours, and 4.8 to 47.7 for Sarvam saaras:v4 (a commercial API, 0 failed calls in these two cells); all are measured on the same synthetic clips, so none of this says how they do on real dysarthric or whispered speech.

Sarvam STT round-trip latency (wall time of one successful HTTP call from this machine, includes upload and
network, excludes retries; sequential calls): hi: N=125, p50 409 ms, p95 512 ms; en: N=125, p50 420 ms, p95 660 ms.

### 1b. Detail: ours per language (top-1 / oracle / corrected, WER and CER separately)

#### hi (model: ai4bharat/indicwhisper-medium-hi)

| condition | N | ref words | top-1 WER | oracle WER | corrected WER | top-1 CER | oracle CER | corrected CER | empty top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 25 | 475 | 7.2 | 5.3 | 6.9 | 2.6 | 1.8 | 2.9 | 0 |
| noisy_lowpass | 25 | 475 | 22.3 | 18.9 | 21.9 | 11.7 | 9.2 | 11.4 | 0 |
| slow_slurred | 25 | 475 | 39.6 | 36.6 | 38.7 | 26.3 | 24.7 | 26.2 | 0 |
| whisper | 25 | 475 | 14.7 | 12.0 | 15.2 | 8.1 | 6.4 | 8.2 | 0 |
| severe | 25 | 475 | 76.4 | 67.4 | 70.9 | 53.0 | 47.4 | 50.1 | 0 |

#### en (model: openai/whisper-large-v3-turbo)

| condition | N | ref words | top-1 WER | oracle WER | corrected WER | top-1 CER | oracle CER | corrected CER | empty top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 25 | 516 | 6.0 | 3.9 | 8.5 | 2.8 | 1.7 | 5.7 | 0 |
| noisy_lowpass | 25 | 516 | 17.4 | 14.3 | 16.7 | 9.4 | 8.2 | 9.2 | 0 |
| slow_slurred | 25 | 516 | 22.3 | 19.0 | 21.3 | 12.2 | 10.5 | 11.8 | 0 |
| whisper | 25 | 516 | 7.6 | 4.5 | 10.1 | 3.4 | 2.2 | 5.6 | 0 |
| severe | 25 | 516 | 188.8 | 180.6 | 89.5 | 123.0 | 117.3 | 50.6 | 0 |

#### ta (model: ai4bharat/indicwhisper-medium-ta)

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

pending: eval/manifest.csv (or its clips under data/clips/) not present. Once it is, `eval.run_all` runs the
Sarvam and Whisper large-v3 baselines on it automatically (caches logs/real_*.jsonl).

## 4. TORGO (M5): WER before vs after per-user LoRA

Real dysarthric speech (TORGO, Rudzicz et al. 2012, academic licence), not simulated. Rates in %, corpus-level
(total edits / total reference words or characters). Independent audit: `eval/torgo_audit.py` -> `logs/torgo_audit.json`.
Decoding for base and LoRA is identical: ankahi.asr.transcribe(audio,'en',user_id=...), top-1 of n-best; beam search num_beams=10 (default max(8,2*n_best)), n_best=5, max_new_tokens=444, no repetition guard; identical for base and LoRA.

**Headline = prompts never seen in the speaker's training/validation data (`unseen`).** The per-speaker split is by
unique normalised prompt text, so every test prompt is unseen (the `seen` bucket is empty: N = 0 for all adapters).

### 4a. Headline: unseen-prompt WER/CER, base vs LoRA

| adapter (speaker, severity) | train min | N test (unseen) | base WER | LoRA WER | base CER | LoRA CER | N single-word | base / LoRA WER single | N multi-word | base / LoRA WER multi |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| F03 (F03, moderate) | 35.09 | 194 | 697.6 | 22.2 | 581.3 | 11.1 | 146 | 1963.7 / 45.2 | 48 | 97.4 / 11.4 |
| M01 (M01, severe) | 34.49 | 154 | 2019.1 | 46.0 | 1684.2 | 25.8 | 134 | 3882.8 / 61.9 | 20 | 209.4 / 30.4 |
| F03_5min (F03, moderate) | 4.99 | 194 | 697.6 | 25.3 | 581.3 | 88.8 | 146 | 1963.7 / 56.2 | 48 | 97.4 / 10.7 |

**Read the base column with care.** Base corpus WER is 700-2000 % because of Whisper insertion loops (a one-word prompt
decoded as 200-444 repeated words, no repetition guard); 96-97 % of base errors are insertions. LoRA removes them. The
loop-robust numbers below (per-utterance WER capped at 1, exact match, CER without char-level loops) show the
gain on ordinary clips, which is real but much smaller than the corpus WER suggests.

| adapter | base capped utt-WER | LoRA capped utt-WER | base exact match | LoRA exact match | base CER excl. char loops (N dropped) | LoRA CER excl. char loops (N dropped) | base WER w/ loop guard* | LoRA WER w/ loop guard* |
|---|---:|---:|---:|---:|---|---|---:|---:|
| F03 | 51.5 | 37.3 | 42.8 | 58.8 | 16.1 (12) | 11.1 (0) | 61.5 | 22.2 |
| M01 | 80.9 | 57.8 | 13.6 | 37.0 | 45.5 (24) | 25.8 (0) | 201.5 | 46.0 |
| F03_5min | 51.5 | 43.9 | 42.8 | 50.5 | 16.1 (12) | 12.3 (2) | 61.5 | 25.3 |

\* loop guard = hypothesis cut to ceil(3 x clip seconds) + 2 words and 20 x seconds + 10 characters (a cheap inference-time cap a
production system could use with no LoRA). Base is still far worse than LoRA with it, but far better than the raw number.
Char-loop = hypothesis longer than 10 x reference chars + 20 (catches spaceless loops such as `goatgoat...`, which jiwer counts as one word).
F03_5min: the LoRA CER of 88.8 % comes from the 2 test clips of prompt `no` (array + head mic) decoded as a ~900-char `goatgoat...` loop; excluding them (of 194 clips) the CER is 12.3 %. They are counted as hallucinations (no word overlap) below.
Numerals: the fixed metric does not map digits to words. Spelling out digits in the hypotheses changes corpus WER by at most 0.4 percentage points (of a 700-2000 % corpus WER) (base; 2 F03 and 1 M01 hypotheses contain digits) and 0 for LoRA (`wer_numerals_spelled` in the audit json): not material.

### 4b. Error types (unseen prompts, jiwer word alignment) and hallucinations

Hallucination = hypothesis has >= 2x the reference words or >= 3 extra words (`length`), or is non-empty and shares no word with the reference
(`any` = union). The no-overlap part also counts ordinary one-word misrecognitions (`sitting` -> `setting`), so `length` is the loop indicator.

| adapter | model | N | S | D | I | insertion share of errors | halluc (any) | halluc (length/loop) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| F03 | base | 194 | 116 | 2 | 3049 | 96.3 % | 94 (48.4 %) | 22 |
| F03 | LoRA | 194 | 86 | 1 | 14 | 13.9 % | 68 (35.0 %) | 3 |
| M01 | base | 154 | 173 | 6 | 5313 | 96.7 % | 115 (74.7 %) | 35 |
| M01 | LoRA | 154 | 118 | 5 | 2 | 1.6 % | 83 (53.9 %) | 0 |
| F03_5min | base | 194 | 116 | 2 | 3049 | 96.3 % | 94 (48.4 %) | 22 |
| F03_5min | LoRA | 194 | 101 | 0 | 14 | 12.2 % | 82 (42.3 %) | 4 |

Five worst base hallucinations (F03 test, by hypothesis length; hypothesis truncated):

| reference | base words | base hypothesis | LoRA (F03) hypothesis |
|---|---:|---|---|
| much | 444 | March March March March March March March March March March ... | march |
| alpha | 443 | Alpha. Alpha Alpha Alpha Alpha Alpha Alpha Alpha Alpha Alpha... | alpha |
| You can ride stagecoach | 267 | I'm gonna cry, I'm gonna cry, I'm gonna cry, I'm gonna cry, ... | You can run a stage course |
| foxtrot | 222 | F-F-F-F-F-F-F-F-F-F-F-F-F-F-F-F-F-F-F-F-F-F-F-F-F-F-F-F-F-F-... | foxtrot |
| pot | 222 | Pot. Pot. Pot. Pot. Pot. Pot. Pot. Pot. Pot. Pot. Pot. Pot. ... | pot |

### 4c. Seen-prompt bucket (NOT generalisation)

| adapter | N seen | base WER | LoRA WER |
|---|---:|---:|---:|
| F03 | 0 | n/a | n/a |
| M01 | 0 | n/a | n/a |
| F03_5min | 0 | n/a | n/a |

The seen bucket is empty by construction: no test prompt appears in train or validation, so there is no seen-prompt number to report.

### 4d. Leakage audit

| speaker | test utts / prompts | test prompt in train/val (raw / normalised utts) | same file / row / recording id / audio bytes on both sides | array-head pairs split across sides | test prompts with every word in train vocab | test prompts also in other speakers' data |
|---|---|---|---|---|---|---|
| F03 | 194 / 85 | 0 / 0 | 0 / 0 / 0 / 0 | 0 | 4 | 69 |
| M01 | 154 / 64 | 0 / 0 | 0 / 0 / 0 / 0 | 0 | 6 | 63 |

No text, recording or audio leakage was found. Caveats that remain (not leakage, but limits on what the numbers mean):
- Train and test come from the **same recording sessions and microphones** of one speaker, so the gain is within-session personalisation, not robustness to a new day or room.
- TORGO prompts are a small closed list, mostly single words (146/194 of F03 and 134/154 of M01 test utterances), shared across speakers (63-69 test prompts also occur in other speakers' data). Test prompts are unseen but the LoRA also learns the prompt style (short, no punctuation, stop after one word).
- N is small: 2 speakers (+ a 5-minute variant of one), 64-85 distinct test prompts, each recorded on two mics (utterances are not independent). No confidence intervals.
- The adapter fallback rule compares validation WER, which for base is dominated by loops (base val WER 1.86 / 17.75), so it is nearly always satisfied: a weak safeguard.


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
| asr | 1706 | 205 | 4765 |
| correct | 1074 | 1168 | 3690 |
| tts | 188 | 54 | 4830 |

No end-to-end `total` measurements yet, so the 3 s budget cannot be checked; stage
numbers above are pooled across heterogeneous runs.

## Attribution

Clean audio and reference transcripts: Google FLEURS (Conneau et al., 2022), CC-BY-4.0; clip
ids in `eval/synth_attribution.csv`. Selection: first 25 utterances per language in test-split
stream order with duration 3-12 s, repeated sentence ids skipped. 13 English source clips are
very low-level (RMS < -60 dBFS) and one Tamil clip clips at full scale; kept as-is in `clean`
(levels in `logs/synth_levels.csv`).
