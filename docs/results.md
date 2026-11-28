# Ankahi evaluation results

> **Synthetic, preliminary (FLEURS + simulated degradation; not real impaired speech).**
> Clean speech is read speech from Google FLEURS (test split, CC-BY-4.0); the four degraded
> conditions are signal-processing simulations, not recordings of people with speech impairments.
> Numbers here say how the pipeline copes with acoustic degradation, not how it performs for
> dysarthric, post-stroke or whispering users. Sections 1-2 are synthetic; section 3 is the author's own
> real recordings (60 clips, one speaker, whisper/slurred acted); section 4 is real dysarthric speech (TORGO).

Generated 2026-11-29 02:03 by `uv run python -m eval.run_all` from `logs/synth_nbest.jsonl`.
Clips: 375 (64 FLEURS utterances x 5 conditions). Corrector: ok (ankahi.correct, backend=ollama, history=[], vocab=[]).

## Milestone sign-off (independent evaluator review, 2026-11-27; M2, M4, M5 updated 2026-11-28; M1, M2 real-clip evidence 2026-11-29)

Tests: `py -3.11 -m uv run pytest -q` → **77 passed, 0 skipped** (full suite rerun by the evaluator on 2026-11-28, `logs/review_full_tests.log`; GPU, live Ollama and real end-to-end tests included). `web: npm run build` → OK.

| Milestone | Verdict | Key caveats | Review file |
|---|---|---|---|
| M1 n-best ASR | Signed off with caveats (real-clip eval done 2026-11-29) | **real clips now evaluated** (60 clips, one speaker, whisper/slurred acted, N=10 per cell). Normal speech fine (hi 4.8 %, en 1.6 % WER). Simulated impaired: hi top-1 30.6 (whisper) / 77.4 (slurred), best-of-5 25.8 / 67.7; en 16.4 / 1173.8, best-of-5 6.6 / 1159.0; Sarvam saaras:v4 beats us in hi (16.1 / 59.7) and en whisper (11.5). **3/10 en slurred clips are Whisper repetition loops** (no repetition guard, nbest.py:77-84), plus 1 fabricated sentence; large-v3 loops far more in hi (611 / 971 %); no Tamil accuracy evidence; hi/ta latency ~3 s | [M1.md](reviews/M1.md) |
| M2 LLM correction | Signed off with caveats | synthetic: 54 improved, 16 worse, 305 unchanged of 375, worse on en clean/whisper (edit mode deleted a sentence on 1 clip each). **Real clips (N=60, simulated impairment, one speaker): 6 improved, 1 worse, 53 unchanged; 11 flagged needs_confirm; hi whisper 30.6 -> 25.8, all other cells unchanged except en slurred 1173.8 -> 65.6, which is loop truncation to a stub, not recognition (excluding loops 32.4 -> 32.4).** Confirm gate flags the loops but also a correct clip and passes fluent wrong sentences; hi ASR + correction p50 3.1 s exceeds the 3 s budget; Sarvam correction untested | [M2.md](reviews/M2.md) |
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

*Note on Sarvam: Sarvam saaras:v4 is shown as an informal comparison only. Sarvam's Terms of Service (v2.0, §10.5(a)) restrict using its outputs to develop, train or test ML systems without written permission; we use Sarvam outputs solely to compare against Sarvam itself and never to train, tune or select our models.*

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

## 3. Real recordings (M1/M2)

> **Real recordings, one speaker (the author) simulating impaired speech; N=10 per cell.** 60 clips = 2 languages x 3 conditions x 10 sentences (`eval/manifest.csv`, `data/clips/`, scored as recorded, no trimming). `normal` is ordinary speech (not simulated); `whisper` and `slurred` are **simulated** by the speaker, so they are an acted proxy, not clinical speech. Same prompts in every condition. Rates in %, WER / CER, corpus-level, lower is better. The corrector never saw the reference or the condition.

Columns: `ours top-1` = default pipeline (IndicWhisper hi, whisper-large-v3-turbo en), `ours best-of-5` = oracle over the 5-best chosen with the reference (an upper bound, not a system number), `ours + LLM` = `ankahi.correct` (Gemma-3-12B, Ollama, history=[], vocab=[]). Baselines are top-1 only, with the language code supplied: Whisper large-v3 (hi only) and Sarvam saaras:v4 (commercial API).

*Note on Sarvam: Sarvam saaras:v4 is shown as an informal comparison only. Sarvam's Terms of Service (v2.0, §10.5(a)) restrict using its outputs to develop, train or test ML systems without written permission; we use Sarvam outputs solely to compare against Sarvam itself and never to train, tune or select our models.*

### hi

| condition | N | ours top-1 | ours best-of-5 (oracle) | ours + LLM | Whisper large-v3 | Sarvam saaras:v4 |
|---|---:|---:|---:|---:|---:|---:|
| normal | 10 | 4.8 / 1.9 | 3.2 / 1.1 | 4.8 / 1.9 | 11.3 / 5.3 | 3.2 / 1.1 |
| whisper (simulated) | 10 | 30.6 / 24.9 | 25.8 / 20.4 | 25.8 / 21.5 | 611.3 / 415.5 | 16.1 / 14.0 |
| slurred (simulated) | 10 | 77.4 / 57.7 | 67.7 / 47.9 | 77.4 / 55.1 | 971.0 / 776.6 | 59.7 / 50.2 |

hi: WER (normal / whisper / slurred) is 4.8 / 30.6 / 77.4 % for ours top-1, 3.2 / 25.8 / 67.7 % best-of-5, 4.8 / 25.8 / 77.4 % LLM-corrected, and Sarvam saaras:v4 normal 3.2 / whisper 16.1 / slurred 59.7 %, Whisper large-v3 11.3 / 611.3 / 971.0 %. Each cell is N = 10 clips (186 reference words over the three cells, so one wrong word is several points) from one speaker who acted the whisper and slurred conditions, so treat gaps of a few points as noise and this as a small feasibility check, not evidence about patients.

Three worst hi clips by ours top-1 WER (all conditions pooled):

| clip | reference | ours top-1 | corrected | Sarvam |
|---|---|---|---|---|
| hi/slurred/002.wav (7.1 s) | कृपया नर्स को बुलाइए। | रुपया नहर से बधाई है | कृपया नैश की बधाई है | रुपया नर्स को बुलाइए। |
| hi/whisper/008.wav (6.2 s) | मैं ठीक हूँ, चिंता मत करो। | धन्यवाद | धन्यवाद (needs_confirm) | बात करो। |
| hi/slurred/004.wav (7.6 s) | मुझे बाथरूम जाना है। | मुझे बात होनी चाहिए धन्यवाद | मुझसे बात हो रागर है | मुझे बाथरूम जाना है। |

### en

| condition | N | ours top-1 | ours best-of-5 (oracle) | ours + LLM | Sarvam saaras:v4 |
|---|---:|---:|---:|---:|---:|
| normal | 10 | 1.6 / 1.0 | 1.6 / 1.0 | 1.6 / 1.0 | 1.6 / 1.0 |
| whisper (simulated) | 10 | 16.4 / 9.4 | 6.6 / 4.2 | 16.4 / 9.4 | 11.5 / 7.0 |
| slurred (simulated) | 10 | 1173.8 / 982.6 | 1159.0 / 967.9 | 65.6 / 57.1 | 70.5 / 63.8 |

en: WER (normal / whisper / slurred) is 1.6 / 16.4 / 1173.8 % for ours top-1, 1.6 / 6.6 / 1159.0 % best-of-5, 1.6 / 16.4 / 65.6 % LLM-corrected, and Sarvam saaras:v4 normal 1.6 / whisper 11.5 / slurred 70.5 %. Each cell is N = 10 clips (183 reference words over the three cells, so one wrong word is several points) from one speaker who acted the whisper and slurred conditions, so treat gaps of a few points as noise and this as a small feasibility check, not evidence about patients.

Three worst en clips by ours top-1 WER (all conditions pooled):

| clip | reference | ours top-1 | corrected | Sarvam |
|---|---|---|---|---|
| en/slurred/003.wav (7.8 s) | I have pain in my chest. | Hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey, hey,  | Hey (needs_confirm) | Aaye haye haye haye haye. |
| en/slurred/009.wav (7.8 s) | Tell the doctor I'm having trouble breathing. | hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm hmm  | hmm (needs_confirm) | n/a |
| en/slurred/010.wav (7.8 s) | The food was really good today, thank you. | Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm. Hmm.  | Hmm. (needs_confirm) | Thank you. |

### Hallucination and insertion check (ours top-1, files as recorded)

Many takes run to the recorder cap (~8 s) and the normal takes end with about 2.5 s of silence, where Whisper tends to invent words. S / D / I = substitutions / deletions / insertions from the jiwer word alignment of the normalised text. 'Loop/hallucination' = top-1 has at least 2x the reference words or at least 3 extra words. Trailing silence = audio after the last 20 ms frame within 25 dB of the clip's loud level.

| lang | condition | N | mean audio s | trailing silence s (mean) | top-1 S / D / I | insertion share of word errors | clips with >=1 insertion | top-1 loop/hallucination |
|---|---|---:|---:|---:|---|---:|---:|---:|
| hi | normal | 10 | 6.7 | 2.5 | 3 / 0 / 0 | 0 % | 0 | 0 |
| hi | whisper | 10 | 7.3 | 0.0 | 7 / 11 / 1 | 5 % | 1 | 0 |
| hi | slurred | 10 | 6.3 | 2.9 | 38 / 7 / 3 | 6 % | 3 | 0 |
| en | normal | 10 | 6.5 | 2.6 | 1 / 0 / 0 | 0 % | 0 | 0 |
| en | whisper | 10 | 7.8 | 0.0 | 8 / 0 / 2 | 20 % | 2 | 0 |
| en | slurred | 10 | 7.5 | 2.8 | 31 / 3 / 682 | 95 % | 6 | 4 |

The trailing-silence column is only a rough description of the files: the `whisper` takes (and, at a 40 dB threshold, the slurred ones) have a steady background level close to the speech level, so they read 0.0 s although the takes also run to ~8 s; it cannot show whether the loops start in silence. Judging from the transcripts, the en slurred loops (`hey hey ...`, `hmm hmm ...`) are triggered by unintelligible vocalisation, not only by silence (Sarvam also returns `Aaye haye haye` for en slurred 003).

Whisper large-v3 (hi, same clips, top-1): normal S/D/I 6/1/0 (insertion share 0 %, 0 loop clips); whisper S/D/I 28/6/345 (insertion share 91 %, 2 loop clips); slurred S/D/I 53/1/548 (insertion share 91 %, 5 loop clips). Its WER above 100 % on whisper/slurred is repetition loops (`कर दो कर दो ...`), not recognition errors.

Same cells with the loop/hallucination clips left out (diagnostic only, N shrinks, WER %): en slurred N=6: top-1 32.4, best-of-5 23.5, corrected 32.4.

### Correction outcomes (per clip, WER of corrected vs ours top-1)

| lang | condition | N | improved | worsened | unchanged | needs_confirm | select / edit / fallback | correct p50 ms | correct p95 ms |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| hi | normal | 10 | 0 | 0 | 10 | 0 (0 %) | 10 / 0 / 0 | 2224 | 2384 |
| hi | whisper | 10 | 2 | 0 | 8 | 1 (10 %) | 10 / 0 / 0 | 2690 | 2970 |
| hi | slurred | 10 | 1 | 1 | 8 | 3 (30 %) | 10 / 0 / 0 | 2220 | 2331 |
| en | normal | 10 | 0 | 0 | 10 | 1 (10 %) | 10 / 0 / 0 | 1113 | 1299 |
| en | whisper | 10 | 0 | 0 | 10 | 1 (10 %) | 10 / 0 / 0 | 1164 | 1942 |
| en | slurred | 10 | 3 | 0 | 7 | 5 (50 %) | 7 / 3 / 0 | 1171 | 1641 |

### Latency on real clips (model load excluded; GPU shared with the live backend's Gemma)

| lang | stage | N | p50 ms | p95 ms |
|---|---|---:|---:|---:|
| hi | ASR n-best (5) | 30 | 835 | 1345 |
| hi | LLM correction | 30 | 2311 | 2818 |
| hi | ASR + correction | 30 | 3137 | 3834 |
| en | ASR n-best (5) | 30 | 132 | 2983 |
| en | LLM correction | 30 | 1129 | 1751 |
| en | ASR + correction | 30 | 1259 | 4690 |

Sarvam STT round trip (real clips): hi: N=30, p50 353 ms, p95 459 ms; en: N=30, p50 430 ms, p95 706 ms.

Budget: 3 s end to end including VAD, TTS and network; only these two stages are shown. The first clip per language after a model swap can include CUDA warm-up.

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
| asr | 1811 | 209 | 4790 |
| correct | 1169 | 1173 | 3661 |
| tts | 207 | 4 | 4832 |

No end-to-end `total` measurements yet, so the 3 s budget cannot be checked; stage
numbers above are pooled across heterogeneous runs.

## Attribution

Clean audio and reference transcripts: Google FLEURS (Conneau et al., 2022), CC-BY-4.0; clip
ids in `eval/synth_attribution.csv`. Selection: first 25 utterances per language in test-split
stream order with duration 3-12 s, repeated sentence ids skipped. 13 English source clips are
very low-level (RMS < -60 dBFS) and one Tamil clip clips at full scale; kept as-is in `clean`
(levels in `logs/synth_levels.csv`).
