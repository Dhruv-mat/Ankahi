# Ankahi evaluation results

> **Synthetic, preliminary (FLEURS + simulated degradation; not real impaired speech).**
> Clean speech is read speech from Google FLEURS (test split, CC-BY-4.0); the four degraded
> conditions are signal-processing simulations, not recordings of people with speech impairments.
> Numbers here say how the pipeline copes with acoustic degradation, not how it performs for
> dysarthric, post-stroke or whispering users. Sections 1-2 are synthetic; section 3 is the author's own
> real recordings (60 clips, one speaker, whisper/slurred acted); section 4 is real dysarthric speech (TORGO).

Generated 2026-11-29 10:52 by `uv run python -m eval.run_all` from `logs/synth_nbest.jsonl`.
Clips: 375 (64 FLEURS utterances x 5 conditions). Corrector: ok (ankahi.correct, backend=ollama, history=[], vocab=[]).

## Milestone sign-off (independent evaluator review, 2026-11-27; M2, M4, M5 updated 2026-11-28; M1, M2 real-clip evidence 2026-11-29; **post-guard re-evaluation of M1, M2, M5 on 2026-11-29; post-safety-fix check 2026-11-29**)

Tests: `py -3.11 -m uv run pytest -q` -> **77 passed, 0 skipped** (full suite rerun by the evaluator on 2026-11-28, `logs/review_full_tests.log`). The ASR guard commit ea50ccf reports 123 passing tests; the evaluator did not re-run the suite after it. `web: npm run build` -> OK (2026-11-28). All ASR, correction and TORGO numbers below were regenerated on 2026-11-29 with the guarded decoder (pre-guard caches archived in `logs/pre_guard/`; `docs/results.md` sections 1c, 3, 4e).

| Milestone | Verdict | Key caveats | Review file |
|---|---|---|---|
| M1 n-best ASR | Signed off with caveats (post-guard 2026-11-29) | **Real clips (60, one speaker, whisper/slurred acted, N=10 per cell), top-1 / best-of-5 WER %:** hi normal 4.8 / 3.2, whisper 30.6 / 25.8, slurred 77.4 / 67.7; en normal 1.6 / 1.6, whisper 16.4 / 6.6, slurred **65.6 / 54.1 (was 1173.8 / 1159.0 before the guard; the three loop clips are now one-word stubs `Hey,` / `hmm`, not recognition)**. hi and en normal/whisper cells unchanged by the guard. Whisper large-v3 hi 611 / 971 % -> 58 / 92 %. Repetition loops 4 -> 1 of 60 real clips (a spaceless `हूँहूँ...` the collapse cannot see) and 5 -> 1 of 375 synthetic; no truncation of normal speech seen (top-1 changed on 0 clips in the clean/noisy/slurred/whisper synthetic cells). Synthetic headline: only en severe (188.8 -> 50.4) and hi severe (76.4 -> 75.2) moved. Sarvam saaras:v4 still beats us in hi impaired speech (16.1 / 59.7) and en whisper (11.5); no Tamil real-clip evidence; hi/ta latency about 3 s; stale guard comment nbest.py:36-41 | [M1.md](reviews/M1.md) |
| M2 LLM correction | Signed off with caveats (post-guard 2026-11-29) | Real clips: corrected WER hi whisper 30.6 -> 25.8 (2 clips), hi slurred and all other cells unchanged, en slurred 65.6 -> 62.3 (1 clip); improved 4 / worse 1 / unchanged 55 of 60. Synthetic (N=375): 52 improved, 18 worse, 305 unchanged (was 54 / 16 / 305). The earlier "1173.8 -> 65.6" was loop truncation and is gone. **Post-safety-fix (LOOP_PENALTY + low-ASR-score rule): collapsed stubs are flagged again (en slurred 003/009/010 all `needs_confirm`; real needs_confirm 6 -> 9: en slurred 2 -> 5, all other cells unchanged, 0 flags on normal speech; WER unchanged on all 60 clips); remaining gap: spaceless char-level loops are not penalised. Corrections are not reproducible at temperature 0 (2/55 real clips differ between runs): treat 1-2 clip differences as noise.** Confirm gate also flags a correct clip and passes fluent wrong sentences; hi ASR + correction p50 2.8 s / p95 3.6 s exceeds the 3 s budget at p95; Sarvam correction untested | [M2.md](reviews/M2.md) |
| M3 Voice + consent | Signed off with caveats | public test voices only (user's own voice pending); Tamil/IndicF5 blocked on HF gate; Hindi output not listen-checked | [M3.md](reviews/M3.md) |
| M4 App | Signed off with caveats (local demo + token-protected tunnel) | **API auth blocker closed** (22 bypass attempts incl. header spoofing, missing/wrong/case variants all refused; set `ANKAHI_API_TOKEN` before the tunnel); SarvamError -> 502 verified at both call sites but not covered by the test suite; browser click-through pending; no desktop-off fallback host; Sarvam mocked | [M4.md](reviews/M4.md) |
| M5 LoRA lite | **Signed off with caveats (post-guard 2026-11-29)** | no leakage (0 test prompts/recordings/audio in train or val; seen bucket N = 0, every number is unseen-prompt). **Unseen-prompt WER, base with the guarded decoder -> LoRA: F03 29.3 -> 22.2 % (N=194), M01 98.9 -> 46.0 % (98.5 before the loop penalty) (N=154), F03 5-min adapter 29.3 -> 25.3 % (CER 17.0 -> 14.8 %).** The pre-guard "698 / 2019 %" base WER was loops (697.6 -> 29.3, 2019.1 -> 98.9 after the guard and loop penalty); the honest F03 gain is 7 points (exact match 45.9 -> 58.8 %), M01's stays large (exact match 13.6 -> 37.0 %). LoRA numbers unchanged by the guard. 1 spaceless `goatgoat...` char loop remains (F03 5-min), 4 letter-run loops on M01 base; 2 speakers, same sessions in train and test, no CIs; fallback rule weak | [M5.md](reviews/M5.md) |

**Sarvam caveat (unchanged):** Sarvam saaras:v4 results are an informal comparison only. Sarvam's Terms of Service (v2.0, section 10.5(a)) restrict using its outputs to develop, train or test ML systems without written permission; Sarvam outputs are used solely to compare against Sarvam itself and never to train, tune or select our models. The Sarvam caches were not regenerated by the guard re-run.

## M6 ablation: synthetic -> real LoRA (independent evaluator, 2026-11-29)

Scored on REAL TORGO test speech only (unseen prompts; seen bucket N = 0 for all runs), guarded post-penalty decoder, top-1; synthetic data was used only to pre-train the adapter `SYN`. Code `eval/ablation.py`, logs `logs/ablation.json`, `logs/ablation_hyps.json`, `logs/ablation_run.log`; table in `docs/results.md` ("Ablation: real-only vs synthetic→real LoRA"), key `ablation` in `docs/results.json`. Every decode asserted `ASRResult.adapter_id` == requested adapter (SYN, SYN_F03, SYN_M01, SYN_F03_5min). Base and real-only rows were reused from `logs/torgo_audit_hyps.json` (decoded 04:39, after the penalty commit 5f72e49; `ankahi/asr` has since changed only in the opt-in force flag).

| speaker (N) | base WER | SYN zero-shot | real-only | SYN->real | paired real-only vs SYN->real (better / worse / same; sign p; bootstrap) |
|---|---:|---:|---:|---:|---|
| F03 (194) | 29.3 | 39.4 | 22.2 | 28.2 | 16 / 40 / 138; p = 0.002; +6.0 pts [+1.9, +10.3] |
| M01 (154) | 98.9 | 95.6 | 46.0 | 52.9 | 12 / 23 / 119; p = 0.089; +7.0 pts [+1.5, +12.4], boot p 0.016 |
| F03_5min (194) | 29.3 | 39.4 | 25.3 | 28.6 | 20 / 29 / 145; p = 0.253; +3.3 pts [-0.8, +7.4] |

Verdict: **synthetic pre-training did NOT help; it hurt.** SYN alone is worse than base on F03 (39.4 vs 29.3) and ~equal on M01; SYN->real is worse than real-only on every speaker (+6.0, +7.0, +3.3 points WER) and on the held-out val loss (0.797 vs 0.695, 1.164 vs 0.999, 0.912 vs 0.755), significantly so for the two full-data adapters (bootstrap p 0.005 / 0.016; sign test p 0.002 / 0.089) and not significantly for the 5-minute case. The low-data hypothesis (synthetic helps most when real data is scarce) is not supported: SYN_F03_5min is also worse than F03_5min and, with its own fallback rule (`use_adapter=false`), would be disabled anyway; it is only scored here through `ANKAHI_ASR_FORCE_ADAPTERS=1`. Insertions rise slightly with SYN->real (F03 14 -> 21, 5-min 14 -> 22), consistent with the synthetic adapter pushing toward sentence-style output. Caveats: only 2 speakers (one 5-min run), one synthetic recipe (Parler-TTS, English, 78 min), one seed per run, no hyperparameter search on the second stage; paired tests treat utterances as independent although they come from few sessions. These do not rule out a better synthetic recipe, but do not justify shipping SYN pre-training. Recommendation: keep real-only per-user adapters.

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
| whisper | 25 | 14.7 / 8.1 | 12.0 / 6.4 | 15.2 / 8.2 | 31.8 / 12.8 | 7.6 / 3.6 |
| severe | 25 | 75.2 / 53.0 | 66.3 / 47.3 | 70.1 / 50.3 | 85.9 / 63.5 | 49.5 / 36.5 |

hi: on synthetic degradation (FLEURS + simulated, N = 25 clips per cell, not real impaired speech) top-1 WER clean to severe is 7.2 to 75.2 for ours, 25.1 to 85.9 for Whisper large-v3, and 5.5 to 49.5 for Sarvam saaras:v4 (a commercial API, 0 failed calls in these two cells); all are measured on the same synthetic clips, so none of this says how they do on real dysarthric or whispered speech.

#### en

| condition | N | ours top-1 (WER / CER) | ours oracle-of-5 (WER / CER) | ours + LLM-corrected (WER / CER) | Sarvam saaras:v4 top-1 (WER / CER) |
|---|---:|---:|---:|---:|---:|
| clean | 25 | 6.0 / 2.8 | 3.9 / 1.7 | 8.5 / 5.7 | 4.8 / 2.5 |
| noisy_lowpass | 25 | 17.4 / 9.4 | 14.3 / 8.2 | 16.9 / 9.3 | 14.3 / 9.2 |
| slow_slurred | 25 | 22.3 / 12.2 | 19.0 / 10.5 | 21.3 / 11.8 | 14.7 / 9.4 |
| whisper | 25 | 7.6 / 3.4 | 4.5 / 2.2 | 10.3 / 5.7 | 7.2 / 3.9 |
| severe | 25 | 50.4 / 31.7 | 44.4 / 28.0 | 49.4 / 31.4 | 47.7 / 31.6 |

en: on synthetic degradation (FLEURS + simulated, N = 25 clips per cell, not real impaired speech) top-1 WER clean to severe is 6.0 to 50.4 for ours, and 4.8 to 47.7 for Sarvam saaras:v4 (a commercial API, 0 failed calls in these two cells); all are measured on the same synthetic clips, so none of this says how they do on real dysarthric or whispered speech.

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
| severe | 25 | 475 | 75.2 | 66.3 | 70.1 | 53.0 | 47.3 | 50.3 | 0 |

#### en (model: openai/whisper-large-v3-turbo)

| condition | N | ref words | top-1 WER | oracle WER | corrected WER | top-1 CER | oracle CER | corrected CER | empty top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 25 | 516 | 6.0 | 3.9 | 8.5 | 2.8 | 1.7 | 5.7 | 0 |
| noisy_lowpass | 25 | 516 | 17.4 | 14.3 | 16.9 | 9.4 | 8.2 | 9.3 | 0 |
| slow_slurred | 25 | 516 | 22.3 | 19.0 | 21.3 | 12.2 | 10.5 | 11.8 | 0 |
| whisper | 25 | 516 | 7.6 | 4.5 | 10.3 | 3.4 | 2.2 | 5.7 | 0 |
| severe | 25 | 516 | 50.4 | 44.4 | 49.4 | 31.7 | 28.0 | 31.4 | 0 |

#### ta (model: ai4bharat/indicwhisper-medium-ta)

| condition | N | ref words | top-1 WER | oracle WER | corrected WER | top-1 CER | oracle CER | corrected CER | empty top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 25 | 347 | 22.2 | 17.3 | 20.7 | 5.4 | 3.9 | 5.3 | 0 |
| noisy_lowpass | 25 | 347 | 43.5 | 37.8 | 41.8 | 14.3 | 12.2 | 14.4 | 0 |
| slow_slurred | 25 | 347 | 64.3 | 61.7 | 64.6 | 27.1 | 25.7 | 27.3 | 0 |
| whisper | 25 | 347 | 36.3 | 30.5 | 35.2 | 10.6 | 8.5 | 10.3 | 0 |
| severe | 25 | 347 | 90.8 | 90.2 | 90.5 | 54.6 | 53.1 | 54.4 | 0 |

N = 25 utterances per cell, so differences of a few points between cells are within noise.

### 1c. Pre-guard vs guarded decoder (synthetic set)

Same 375 clips decoded before the repetition/length guard (commit ea50ccf; archived in `logs/pre_guard/`) and after it (fresh caches). Rates in %, corpus-level. `clips whose top-1 changed` counts exact top-1 string differences.

| lang | condition | N | clips whose top-1 changed | top-1 WER pre -> guarded | top-1 CER pre -> guarded | best-of-5 WER pre -> guarded | corrected WER pre -> guarded | top-1 loop clips pre -> guarded | Whisper large-v3 top-1 WER pre -> guarded (loop clips) |
|---|---|---:|---:|---|---|---|---|---|---|
| hi | clean | 25 | 0 | 7.2 -> 7.2 | 2.6 -> 2.6 | 5.3 -> 5.3 | 6.9 -> 6.9 | 0 -> 0 | 25.1 -> 25.1 (0 -> 0) |
| hi | noisy_lowpass | 25 | 0 | 22.3 -> 22.3 | 11.7 -> 11.7 | 18.9 -> 18.9 | 21.9 -> 21.9 | 0 -> 0 | 39.8 -> 39.8 (0 -> 0) |
| hi | slow_slurred | 25 | 0 | 39.6 -> 39.6 | 26.3 -> 26.3 | 36.6 -> 36.6 | 38.7 -> 38.7 | 2 -> 2 | 49.9 -> 49.9 (2 -> 2) |
| hi | whisper | 25 | 0 | 14.7 -> 14.7 | 8.1 -> 8.1 | 12.0 -> 12.0 | 15.2 -> 15.2 | 1 -> 1 | 41.1 -> 31.8 (2 -> 2) |
| hi | severe | 25 | 1 | 76.4 -> 75.2 | 53.0 -> 53.0 | 67.4 -> 66.3 | 70.9 -> 70.1 | 10 -> 9 | 224.4 -> 85.9 (13 -> 4) |
| en | clean | 25 | 0 | 6.0 -> 6.0 | 2.8 -> 2.8 | 3.9 -> 3.9 | 8.5 -> 8.5 | 0 -> 0 | - |
| en | noisy_lowpass | 25 | 0 | 17.4 -> 17.4 | 9.4 -> 9.4 | 14.3 -> 14.3 | 16.7 -> 16.9 | 1 -> 1 | - |
| en | slow_slurred | 25 | 0 | 22.3 -> 22.3 | 12.2 -> 12.2 | 19.0 -> 19.0 | 21.3 -> 21.3 | 2 -> 2 | - |
| en | whisper | 25 | 0 | 7.6 -> 7.6 | 3.4 -> 3.4 | 4.5 -> 4.5 | 10.1 -> 10.3 | 0 -> 0 | - |
| en | severe | 25 | 3 | 188.8 -> 50.4 | 123.0 -> 31.7 | 180.6 -> 44.4 | 89.5 -> 49.4 | 8 -> 5 | - |
| ta | clean | 25 | 0 | 22.2 -> 22.2 | 5.4 -> 5.4 | 17.3 -> 17.3 | 21.0 -> 20.7 | 0 -> 0 | - |
| ta | noisy_lowpass | 25 | 0 | 43.5 -> 43.5 | 14.3 -> 14.3 | 37.8 -> 37.8 | 41.5 -> 41.8 | 0 -> 0 | - |
| ta | slow_slurred | 25 | 0 | 64.3 -> 64.3 | 27.1 -> 27.1 | 61.7 -> 61.7 | 64.6 -> 64.6 | 1 -> 1 | - |
| ta | whisper | 25 | 0 | 36.3 -> 36.3 | 10.6 -> 10.6 | 30.5 -> 30.5 | 35.2 -> 35.2 | 1 -> 1 | - |
| ta | severe | 25 | 0 | 90.8 -> 90.8 | 54.6 -> 54.6 | 90.2 -> 90.2 | 90.5 -> 90.5 | 0 -> 0 | - |

Repetition loops that survive the guard (top-1, `eval/loop_scan.py` -> `logs/guard_remaining_loops.json`; repeat = a 1..8-word phrase x3 in a row or a spaceless repeated unit covering >= 60 % of the string; overlong = >= 2x reference words or >= 3 extra, which also catches short fabricated sentences), pre-guard -> guarded:

| set | repeat loops (ours) | overlong (ours) | repeat loops (Whisper large-v3 hi) | overlong (large-v3 hi) |
|---|---|---|---|---|
| synth (N=375) | 5 -> 1 | 26 -> 22 | 10 -> 0 (N=125) | 17 -> 8 |
| real (N=60) | 4 -> 1 | 4 -> 1 | 7 -> 0 (N=30) | 7 -> 0 |

### Correction behaviour (ankahi.correct, Ollama, history=[], vocab=[]; reference never passed)

| lang | condition | select | edit | fallback_top1 | needs_confirm | correct p50 ms | correct p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| hi | clean | 25 | 0 | 0 | 0 | 1363 | 1516 |
| hi | noisy_lowpass | 25 | 0 | 0 | 0 | 1365 | 1494 |
| hi | slow_slurred | 25 | 0 | 0 | 2 | 1360 | 1534 |
| hi | whisper | 25 | 0 | 0 | 0 | 1351 | 1497 |
| hi | severe | 21 | 4 | 0 | 3 | 1360 | 1557 |
| en | clean | 24 | 1 | 0 | 1 | 1343 | 1550 |
| en | noisy_lowpass | 25 | 0 | 0 | 0 | 1352 | 1634 |
| en | slow_slurred | 25 | 0 | 0 | 0 | 1337 | 1611 |
| en | whisper | 24 | 1 | 0 | 1 | 1356 | 1604 |
| en | severe | 24 | 1 | 0 | 1 | 1363 | 1679 |
| ta | clean | 25 | 0 | 0 | 0 | 1441 | 1779 |
| ta | noisy_lowpass | 25 | 0 | 0 | 0 | 1439 | 1769 |
| ta | slow_slurred | 25 | 0 | 0 | 1 | 1524 | 1802 |
| ta | whisper | 25 | 0 | 0 | 0 | 1460 | 1782 |
| ta | severe | 24 | 1 | 0 | 9 | 1485 | 1802 |

Correction latency measured with the GPU shared with other jobs.

## 2. ASR latency (synthetic set)

Wall time of the timed `asr` block per clip (model load excluded), RTX GPU **shared with other
agents' jobs (TTS, LLM) during this run**, so these are pessimistic and noisy.

| lang | condition | N | mean audio s | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|
| hi | clean | 25 | 8.2 | 2933 | 4060 |
| hi | noisy_lowpass | 25 | 8.2 | 2960 | 3956 |
| hi | slow_slurred | 25 | 11.0 | 3025 | 4092 |
| hi | whisper | 25 | 8.2 | 3069 | 4049 |
| hi | severe | 25 | 9.7 | 2984 | 4910 |
| en | clean | 25 | 8.8 | 208 | 369 |
| en | noisy_lowpass | 25 | 8.8 | 212 | 316 |
| en | slow_slurred | 25 | 11.7 | 218 | 354 |
| en | whisper | 25 | 8.8 | 206 | 328 |
| en | severe | 25 | 10.3 | 238 | 406 |
| ta | clean | 25 | 9.4 | 3186 | 4344 |
| ta | noisy_lowpass | 25 | 9.4 | 3176 | 4363 |
| ta | slow_slurred | 25 | 12.6 | 3294 | 4517 |
| ta | whisper | 25 | 9.4 | 3069 | 4324 |
| ta | severe | 25 | 11.1 | 3161 | 4465 |

- hi: N=125, p50 2984 ms, p95 4098 ms
- en: N=125, p50 212 ms, p95 359 ms
- ta: N=125, p50 3172 ms, p95 4447 ms

## 3. Real recordings (M1/M2)

> **Real recordings, one speaker (the author) simulating impaired speech; N=10 per cell.** 60 clips = 2 languages x 3 conditions x 10 sentences (`eval/manifest.csv`, `data/clips/`, scored as recorded, no trimming). `normal` is ordinary speech (not simulated); `whisper` and `slurred` are **simulated** by the speaker, so they are an acted proxy, not clinical speech. Same prompts in every condition. Rates in %, WER / CER, corpus-level, lower is better. The corrector never saw the reference or the condition.

Columns: `ours top-1` = default pipeline (IndicWhisper hi, whisper-large-v3-turbo en), `ours best-of-5` = oracle over the 5-best chosen with the reference (an upper bound, not a system number), `ours + LLM` = `ankahi.correct` (Gemma-3-12B, Ollama, history=[], vocab=[]). Baselines are top-1 only, with the language code supplied: Whisper large-v3 (hi only) and Sarvam saaras:v4 (commercial API).

*Note on Sarvam: Sarvam saaras:v4 is shown as an informal comparison only. Sarvam's Terms of Service (v2.0, §10.5(a)) restrict using its outputs to develop, train or test ML systems without written permission; we use Sarvam outputs solely to compare against Sarvam itself and never to train, tune or select our models.*

### hi

| condition | N | ours top-1 | ours best-of-5 (oracle) | ours + LLM | Whisper large-v3 | Sarvam saaras:v4 |
|---|---:|---:|---:|---:|---:|---:|
| normal | 10 | 4.8 / 1.9 | 3.2 / 1.1 | 4.8 / 1.9 | 11.3 / 5.3 | 3.2 / 1.1 |
| whisper (simulated) | 10 | 30.6 / 24.9 | 25.8 / 20.4 | 25.8 / 21.5 | 58.1 / 36.2 | 16.1 / 14.0 |
| slurred (simulated) | 10 | 77.4 / 57.7 | 67.7 / 47.9 | 77.4 / 54.7 | 91.9 / 74.0 | 59.7 / 50.2 |

hi: WER (normal / whisper / slurred) is 4.8 / 30.6 / 77.4 % for ours top-1, 3.2 / 25.8 / 67.7 % best-of-5, 4.8 / 25.8 / 77.4 % LLM-corrected, and Sarvam saaras:v4 normal 3.2 / whisper 16.1 / slurred 59.7 %, Whisper large-v3 11.3 / 58.1 / 91.9 %. Each cell is N = 10 clips (186 reference words over the three cells, so one wrong word is several points) from one speaker who acted the whisper and slurred conditions, so treat gaps of a few points as noise and this as a small feasibility check, not evidence about patients.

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
| slurred (simulated) | 10 | 65.6 / 57.1 | 54.1 / 44.6 | 62.3 / 51.6 | 70.5 / 63.8 |

en: WER (normal / whisper / slurred) is 1.6 / 16.4 / 65.6 % for ours top-1, 1.6 / 6.6 / 54.1 % best-of-5, 1.6 / 16.4 / 62.3 % LLM-corrected, and Sarvam saaras:v4 normal 1.6 / whisper 11.5 / slurred 70.5 %. Each cell is N = 10 clips (183 reference words over the three cells, so one wrong word is several points) from one speaker who acted the whisper and slurred conditions, so treat gaps of a few points as noise and this as a small feasibility check, not evidence about patients.

Three worst en clips by ours top-1 WER (all conditions pooled):

| clip | reference | ours top-1 | corrected | Sarvam |
|---|---|---|---|---|
| en/slurred/008.wav (7.6 s) | I'm okay, don't worry about me. | I don't know. I don't know how you want me. | I don't know. I don't know how you want me. (needs_confirm) | I'm on here. I'm on here. |
| en/slurred/010.wav (7.8 s) | The food was really good today, thank you. | hmm | Hmm. Thank you (needs_confirm) | Thank you. |
| en/slurred/009.wav (7.8 s) | Tell the doctor I'm having trouble breathing. | hmm | hmm (needs_confirm) | n/a |

### Hallucination and insertion check (ours top-1, files as recorded)

Many takes run to the recorder cap (~8 s) and the normal takes end with about 2.5 s of silence, where Whisper tends to invent words. S / D / I = substitutions / deletions / insertions from the jiwer word alignment of the normalised text. 'Loop/hallucination' = top-1 has at least 2x the reference words or at least 3 extra words. Trailing silence = audio after the last 20 ms frame within 25 dB of the clip's loud level.

| lang | condition | N | mean audio s | trailing silence s (mean) | top-1 S / D / I | insertion share of word errors | clips with >=1 insertion | top-1 loop/hallucination |
|---|---|---:|---:|---:|---|---:|---:|---:|
| hi | normal | 10 | 6.7 | 2.5 | 3 / 0 / 0 | 0 % | 0 | 0 |
| hi | whisper | 10 | 7.3 | 0.0 | 7 / 11 / 1 | 5 % | 1 | 0 |
| hi | slurred | 10 | 6.3 | 2.9 | 38 / 7 / 3 | 6 % | 3 | 0 |
| en | normal | 10 | 6.5 | 2.6 | 1 / 0 / 0 | 0 % | 0 | 0 |
| en | whisper | 10 | 7.8 | 0.0 | 8 / 0 / 2 | 20 % | 2 | 0 |
| en | slurred | 10 | 7.5 | 2.8 | 13 / 21 / 6 | 15 % | 3 | 1 |

The trailing-silence column is only a rough description of the files: the `whisper` takes (and, at a 40 dB threshold, the slurred ones) have a steady background level close to the speech level, so they read 0.0 s although the takes also run to ~8 s; it cannot show whether the loops start in silence. Judging from the transcripts, the en slurred loops that the decoder produced before the guard (`hey hey ...`, `hmm hmm ...`) are triggered by unintelligible vocalisation, not only by silence (Sarvam also returns `Aaye haye haye` for en slurred 003). With the guard the loop is cut to a one-word stub (`Hey,`, `hmm`): the output is shorter but still wrong, and the stub is no longer flagged `needs_confirm` by the corrector.

Whisper large-v3 (hi, same clips, top-1): normal S/D/I 6/1/0 (insertion share 0 %, 0 loop clips); whisper S/D/I 23/11/2 (insertion share 6 %, 0 loop clips); slurred S/D/I 36/18/3 (insertion share 5 %, 0 loop clips). No cell exceeds 100 % WER with the guard; the 611 / 971 % seen before the guard (whisper / slurred) were repetition loops (`कर दो कर दो ...`), see the pre-guard vs guarded table below.

Same cells with the loop/hallucination clips left out (diagnostic only, N shrinks, WER %): en slurred N=9: top-1 58.2, best-of-5 49.1, corrected 54.5.

### Correction outcomes (per clip, WER of corrected vs ours top-1)

| lang | condition | N | improved | worsened | unchanged | needs_confirm | select / edit / fallback | correct p50 ms | correct p95 ms |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| hi | normal | 10 | 0 | 0 | 10 | 0 (0 %) | 10 / 0 / 0 | 1089 | 1183 |
| hi | whisper | 10 | 2 | 0 | 8 | 1 (10 %) | 10 / 0 / 0 | 1084 | 1150 |
| hi | slurred | 10 | 1 | 1 | 8 | 3 (30 %) | 9 / 1 / 0 | 1108 | 1192 |
| en | normal | 10 | 0 | 0 | 10 | 0 (0 %) | 10 / 0 / 0 | 1092 | 1219 |
| en | whisper | 10 | 0 | 0 | 10 | 0 (0 %) | 10 / 0 / 0 | 1106 | 1174 |
| en | slurred | 10 | 1 | 0 | 9 | 5 (50 %) | 10 / 0 / 0 | 1097 | 1186 |

### Latency on real clips (model load excluded; GPU shared with the live backend's Gemma)

| lang | stage | N | p50 ms | p95 ms |
|---|---|---:|---:|---:|
| hi | ASR n-best (5) | 30 | 968 | 1548 |
| hi | LLM correction | 30 | 1098 | 1192 |
| hi | ASR + correction | 30 | 2073 | 2757 |
| en | ASR n-best (5) | 30 | 120 | 511 |
| en | LLM correction | 30 | 1101 | 1201 |
| en | ASR + correction | 30 | 1237 | 1607 |

Sarvam STT round trip (real clips): hi: N=30, p50 353 ms, p95 459 ms; en: N=30, p50 430 ms, p95 706 ms.

Budget: 3 s end to end including VAD, TTS and network; only these two stages are shown. The first clip per language after a model swap can include CUDA warm-up.

## Corrector comparison + patient-pick (real clips)

> Real recordings, one speaker (the author) simulating impaired speech; N=10 per language x condition, 60 clips. Same cached guarded n-best for every corrector; prompt v2 (constrained pick), no history, no vocab, no reference text.

> Cloud correctors (OpenAI, Sarvam) receive the transcript TEXT n-best (no audio, no reference). The Sarvam run is an informal comparison of Sarvam's own model (ToS 10.5(a)); its outputs are never used to train anything.

Gap closed = (top-1 WER - corrected WER) / (top-1 WER - oracle WER), corpus-level word errors; n/a when top-1 equals oracle. Improved/worsened = clips whose WER went down/up vs top-1. Latency is the corrector stage only.

### Overall and per language

| Corrector | Scope | N | top-1 WER | oracle WER | corrected WER | gap closed | CER top-1 / corr / oracle | improved / worsened | needs_confirm | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Gemma 3 12B (local) | overall | 60 | 32.8% | 26.6% | 30.1% | 43% | 25.2 / 22.9 / 19.7% | 6 / 2 | 17% | 768 | 939 |
| Gemma 3 12B (local) | hi/all | 30 | 37.6% | 32.3% | 36.0% | 30% | 28.2 / 26.2 / 23.1% | 4 / 2 | 13% | 777 | 938 |
| Gemma 3 12B (local) | en/all | 30 | 27.9% | 20.8% | 24.0% | 54% | 22.5 / 20.0 / 16.6% | 2 / 0 | 20% | 763 | 885 |
| gpt-5.6-luna (cloud) | overall | 60 | 32.8% | 26.6% | 30.9% | 30% | 25.2 / 23.8 / 19.7% | 3 / 0 | 27% | 990 | 1350 |
| gpt-5.6-luna (cloud) | hi/all | 30 | 37.6% | 32.3% | 36.6% | 20% | 28.2 / 27.2 / 23.1% | 1 / 0 | 30% | 946 | 1288 |
| gpt-5.6-luna (cloud) | en/all | 30 | 27.9% | 20.8% | 25.1% | 38% | 22.5 / 20.7 / 16.6% | 2 / 0 | 23% | 1027 | 1444 |
| sarvam-105b (cloud) | overall | 60 | 32.8% | 26.6% | 30.6% | 35% | 25.2 / 22.7 / 19.7% | 5 / 0 | 18% | 231 | 311 |
| sarvam-105b (cloud) | hi/all | 30 | 37.6% | 32.3% | 36.6% | 20% | 28.2 / 25.8 / 23.1% | 2 / 0 | 20% | 238 | 306 |
| sarvam-105b (cloud) | en/all | 30 | 27.9% | 20.8% | 24.6% | 46% | 22.5 / 19.9 / 16.6% | 3 / 0 | 17% | 230 | 337 |
| gpt-6-luna (cloud) | overall | 60 | 32.8% | 26.6% | 30.9% | 30% | 25.2 / 23.9 / 19.7% | 4 / 0 | 33% | 982 | 1232 |
| gpt-6-luna (cloud) | hi/all | 30 | 37.6% | 32.3% | 35.5% | 40% | 28.2 / 26.8 / 23.1% | 3 / 0 | 40% | 996 | 1254 |
| gpt-6-luna (cloud) | en/all | 30 | 27.9% | 20.8% | 26.2% | 23% | 22.5 / 21.3 / 16.6% | 1 / 0 | 27% | 978 | 1169 |

### Per language x condition

| Lang | Condition | N | top-1 WER | oracle WER | Gemma 3 12B (local) | gpt-5.6-luna (cloud) | sarvam-105b (cloud) | gpt-6-luna (cloud) |
|---|---|---|---|---|---|---|---|---|
| hi | normal | 10 | 4.8% | 3.2% | 6.5% (-100%; +0/-1; conf 0%) | 4.8% (0%; +0/-0; conf 0%) | 4.8% (0%; +0/-0; conf 0%) | 4.8% (0%; +0/-0; conf 0%) |
| hi | whisper | 10 | 30.6% | 25.8% | 25.8% (100%; +2/-0; conf 0%) | 27.4% (67%; +1/-0; conf 20%) | 30.6% (0%; +0/-0; conf 0%) | 25.8% (100%; +2/-0; conf 20%) |
| hi | slurred | 10 | 77.4% | 67.7% | 75.8% (17%; +2/-1; conf 40%) | 77.4% (0%; +0/-0; conf 70%) | 74.2% (33%; +2/-0; conf 60%) | 75.8% (17%; +1/-0; conf 100%) |
| en | normal | 10 | 1.6% | 1.6% | 1.6% (n/a; +0/-0; conf 0%) | 1.6% (n/a; +0/-0; conf 0%) | 1.6% (n/a; +0/-0; conf 0%) | 1.6% (n/a; +0/-0; conf 10%) |
| en | whisper | 10 | 16.4% | 6.6% | 8.2% (83%; +1/-0; conf 0%) | 16.4% (0%; +0/-0; conf 10%) | 16.4% (0%; +0/-0; conf 0%) | 16.4% (0%; +0/-0; conf 10%) |
| en | slurred | 10 | 65.6% | 54.1% | 62.3% (29%; +1/-0; conf 60%) | 57.4% (71%; +2/-0; conf 60%) | 55.7% (86%; +3/-0; conf 50%) | 60.7% (43%; +1/-0; conf 60%) |

Cell format: corrected WER (gap closed; +improved/-worsened clips; needs_confirm rate).

### Patient-pick mode (top_candidates, k=3)

Top-1 accuracy = the corrector's sentence is exactly right after normalisation (WER 0). Top-3 accuracy = any of the 3 candidates shown to the user is exactly right. `<=1` = at most one word error. ASR = raw top-1 exact rate, for reference.

| Corrector | Scope | N | ASR top-1 exact | top-1 acc | top-3 acc | top-1 <=1 word | top-3 <=1 word |
|---|---|---|---|---|---|---|---|
| Gemma 3 12B (local) | hi/normal | 10 | 70% | 70% | 80% | 90% | 100% |
| Gemma 3 12B (local) | hi/whisper | 10 | 40% | 40% | 40% | 60% | 60% |
| Gemma 3 12B (local) | hi/slurred | 10 | 0% | 0% | 0% | 20% | 20% |
| Gemma 3 12B (local) | hi/all | 30 | 37% | 37% | 40% | 57% | 60% |
| Gemma 3 12B (local) | en/normal | 10 | 90% | 90% | 90% | 100% | 100% |
| Gemma 3 12B (local) | en/whisper | 10 | 70% | 80% | 80% | 80% | 80% |
| Gemma 3 12B (local) | en/slurred | 10 | 20% | 20% | 30% | 20% | 30% |
| Gemma 3 12B (local) | en/all | 30 | 60% | 63% | 67% | 67% | 70% |
| Gemma 3 12B (local) | overall | 60 | 48% | 50% | 53% | 62% | 65% |
| gpt-5.6-luna (cloud) | hi/normal | 10 | 70% | 70% | 80% | 100% | 100% |
| gpt-5.6-luna (cloud) | hi/whisper | 10 | 40% | 40% | 40% | 50% | 60% |
| gpt-5.6-luna (cloud) | hi/slurred | 10 | 0% | 0% | 0% | 20% | 20% |
| gpt-5.6-luna (cloud) | hi/all | 30 | 37% | 37% | 40% | 57% | 60% |
| gpt-5.6-luna (cloud) | en/normal | 10 | 90% | 90% | 90% | 100% | 100% |
| gpt-5.6-luna (cloud) | en/whisper | 10 | 70% | 70% | 80% | 70% | 80% |
| gpt-5.6-luna (cloud) | en/slurred | 10 | 20% | 30% | 30% | 30% | 30% |
| gpt-5.6-luna (cloud) | en/all | 30 | 60% | 63% | 67% | 67% | 70% |
| gpt-5.6-luna (cloud) | overall | 60 | 48% | 50% | 53% | 62% | 65% |
| sarvam-105b (cloud) | hi/normal | 10 | 70% | 70% | 80% | 100% | 100% |
| sarvam-105b (cloud) | hi/whisper | 10 | 40% | 40% | 40% | 50% | 60% |
| sarvam-105b (cloud) | hi/slurred | 10 | 0% | 0% | 0% | 20% | 20% |
| sarvam-105b (cloud) | hi/all | 30 | 37% | 37% | 40% | 57% | 60% |
| sarvam-105b (cloud) | en/normal | 10 | 90% | 90% | 90% | 100% | 100% |
| sarvam-105b (cloud) | en/whisper | 10 | 70% | 70% | 80% | 70% | 80% |
| sarvam-105b (cloud) | en/slurred | 10 | 20% | 20% | 30% | 30% | 30% |
| sarvam-105b (cloud) | en/all | 30 | 60% | 60% | 67% | 67% | 70% |
| sarvam-105b (cloud) | overall | 60 | 48% | 48% | 53% | 62% | 65% |
| gpt-6-luna (cloud) | hi/normal | 10 | 70% | 70% | 80% | 100% | 100% |
| gpt-6-luna (cloud) | hi/whisper | 10 | 40% | 40% | 40% | 60% | 60% |
| gpt-6-luna (cloud) | hi/slurred | 10 | 0% | 0% | 0% | 20% | 20% |
| gpt-6-luna (cloud) | hi/all | 30 | 37% | 37% | 40% | 60% | 60% |
| gpt-6-luna (cloud) | en/normal | 10 | 90% | 90% | 90% | 100% | 100% |
| gpt-6-luna (cloud) | en/whisper | 10 | 70% | 70% | 80% | 70% | 80% |
| gpt-6-luna (cloud) | en/slurred | 10 | 20% | 30% | 30% | 30% | 30% |
| gpt-6-luna (cloud) | en/all | 30 | 60% | 63% | 67% | 67% | 70% |
| gpt-6-luna (cloud) | overall | 60 | 48% | 50% | 53% | 63% | 65% |

**Recommendation:** keep Gemma 3 12B (local) as the default: best overall gap closed (43% vs 30% gpt-5.6-luna, 30% gpt-6-luna, 35% sarvam-105b) at ~0.8 s p50, free and with no transcript leaving the machine; sarvam-105b (35%, ~0.23 s) is the cloud fallback when the desktop is off. Differences are 2-3 clips on N=60 and are not statistically significant; no corrector closes more than about half of the gap.

### Pre-guard vs guarded decoder (real clips)

Same 60 clips decoded before the repetition/length guard (commit ea50ccf; archived in `logs/pre_guard/`) and after it (fresh caches). WER/CER in %, corpus-level; `loop clips` = top-1 with >= 2x the reference words or >= 3 extra words. Sarvam is unaffected by the guard and is not repeated here.

| lang | condition | N | clips whose top-1 changed | top-1 WER pre -> guarded | top-1 CER pre -> guarded | best-of-5 WER pre -> guarded | corrected WER pre -> guarded | top-1 loop clips pre -> guarded | Whisper large-v3 top-1 WER pre -> guarded (loop clips) |
|---|---|---:|---:|---|---|---|---|---|---|
| hi | normal | 10 | 0 | 4.8 -> 4.8 | 1.9 -> 1.9 | 3.2 -> 3.2 | 4.8 -> 4.8 | 0 -> 0 | 11.3 -> 11.3 (0 -> 0) |
| hi | whisper | 10 | 0 | 30.6 -> 30.6 | 24.9 -> 24.9 | 25.8 -> 25.8 | 25.8 -> 25.8 | 0 -> 0 | 611.3 -> 58.1 (2 -> 0) |
| hi | slurred | 10 | 0 | 77.4 -> 77.4 | 57.7 -> 57.7 | 67.7 -> 67.7 | 77.4 -> 77.4 | 0 -> 0 | 971.0 -> 91.9 (5 -> 0) |
| en | normal | 10 | 0 | 1.6 -> 1.6 | 1.0 -> 1.0 | 1.6 -> 1.6 | 1.6 -> 1.6 | 0 -> 0 | - |
| en | whisper | 10 | 0 | 16.4 -> 16.4 | 9.4 -> 9.4 | 6.6 -> 6.6 | 16.4 -> 16.4 | 0 -> 0 | - |
| en | slurred | 10 | 3 | 1173.8 -> 65.6 | 982.6 -> 57.1 | 1159.0 -> 54.1 | 65.6 -> 62.3 | 4 -> 1 | - |

## 4. TORGO (M5): WER before vs after per-user LoRA

Real dysarthric speech (TORGO, Rudzicz et al. 2012, academic licence), not simulated. Rates in %, corpus-level
(total edits / total reference words or characters). Independent audit: `eval/torgo_audit.py` -> `logs/torgo_audit.json`.
Decoding for base and LoRA is identical: ankahi.asr.transcribe(audio,'en',user_id=...), top-1 of n-best; beam search num_beams=10 (default max(8,2*n_best)), n_best=5, WITH the ea50ccf repetition/length guard (duration-aware max_new_tokens cap min(444, ceil(1.5*3.9*s)+16) + collapse of >3x repeated 1..8-word phrases); identical for base and LoRA.

**Headline = prompts never seen in the speaker's training/validation data (`unseen`).** The per-speaker split is by
unique normalised prompt text, so every test prompt is unseen (the `seen` bucket is empty: N = 0 for all adapters).

### 4a. Headline: unseen-prompt WER/CER, base vs LoRA

| adapter (speaker, severity) | train min | N test (unseen) | base WER | LoRA WER | base CER | LoRA CER | N single-word | base / LoRA WER single | N multi-word | base / LoRA WER multi |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| F03 (F03, moderate) | 35.09 | 194 | 29.3 | 22.2 | 17.0 | 11.1 | 146 | 65.8 / 45.2 | 48 | 12.0 / 11.4 |
| M01 (M01, severe) | 34.49 | 154 | 98.9 | 46.0 | 62.5 | 25.8 | 134 | 147.8 / 61.9 | 20 | 51.4 / 30.4 |
| F03_5min (F03, moderate) | 4.99 | 194 | 29.3 | 25.3 | 17.0 | 14.8 | 146 | 65.8 / 56.2 | 48 | 12.0 / 10.7 |

**Base column = the guarded decoder** (repetition/length guard, commit ea50ccf: duration-aware token cap + collapse of repeated phrases; no LoRA involved). It is the production base path, so the earlier post-hoc length-cap estimate is no longer a separate column. Base corpus WER pre-guard -> guarded: F03 697.6 -> 29.3 %; M01 2019.1 -> 98.9 %; F03_5min 697.6 -> 29.3 %. Section 4e has the full pre-guard vs guarded comparison.

| adapter | base capped utt-WER | LoRA capped utt-WER | base exact match | LoRA exact match | base CER excl. char loops (N dropped) | LoRA CER excl. char loops (N dropped) | base insertion share of errors | pre-guard base WER | pre-guard base WER + post-hoc cap (earlier estimate)* |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|
| F03 | 48.4 | 37.3 | 45.9 | 58.8 | 17.0 (0) | 11.1 (0) | 13.5 % | 697.6 | 61.5 |
| M01 | 80.8 | 57.8 | 13.6 | 37.0 | 57.2 (1) | 25.8 (0) | 33.5 % | 2019.1 | 201.5 |
| F03_5min | 48.4 | 43.9 | 45.9 | 50.5 | 17.0 (0) | 12.4 (1) | 13.5 % | 697.6 | 61.5 |

\* the post-hoc estimate: the pre-guard decode with each hypothesis cut to ceil(3 x clip seconds) + 2 words and 20 x seconds + 10 characters (`guard()` in `eval/torgo_audit.py`). Kept for continuity with the earlier report; the real guarded decoder replaces it.
Char-loop = hypothesis longer than 10 x reference chars + 20 (catches spaceless loops such as `goatgoat...`, which jiwer counts as one word, and which the word-level collapse of the guard cannot see).
F03_5min: LoRA CER 14.8 %; 1 of 194 test clips are spaceless char-level loops (pre-guard: `no` decoded as a ~900-char `goatgoat...`); excluding them the CER is 12.4 %.
Numerals: the fixed metric does not map digits to words; `wer_numerals_spelled` in the audit json gives the WER with digits spelled out (base F03 29.1, M01 98.5, F03_5min 29.1; LoRA F03 22.2, M01 46.0, F03_5min 25.3 %): not material.

### 4b. Error types (unseen prompts, jiwer word alignment) and hallucinations

Hallucination = hypothesis has >= 2x the reference words or >= 3 extra words (`length`), or is non-empty and shares no word with the reference
(`any` = union). The no-overlap part also counts ordinary one-word misrecognitions (`sitting` -> `setting`), so `length` is the loop indicator.

| adapter | model | N | S | D | I | insertion share of errors | halluc (any) | halluc (length/loop) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| F03 | base | 194 | 112 | 3 | 18 | 13.5 % | 88 (45.4 %) | 10 |
| F03 | LoRA | 194 | 86 | 1 | 14 | 13.9 % | 68 (35.0 %) | 3 |
| M01 | base | 154 | 173 | 6 | 90 | 33.5 % | 114 (74.0 %) | 18 |
| M01 | LoRA | 154 | 118 | 5 | 2 | 1.6 % | 83 (53.9 %) | 0 |
| F03_5min | base | 194 | 112 | 3 | 18 | 13.5 % | 88 (45.4 %) | 10 |
| F03_5min | LoRA | 194 | 101 | 0 | 14 | 12.2 % | 82 (42.3 %) | 4 |

Five longest base hypotheses relative to the reference (F03 test, guarded decoder; before the guard the worst were 200-444-word loops):

| reference | base words | base hypothesis | LoRA (F03) hypothesis |
|---|---:|---|---|
| We rode horseback to the farm | 8 | We will host us back to the farm.... | We don't hold us back to the farm |
| Mother sews yellow gingham aprons | 7 | Mother shows you're looking at him aprons.... | Mother shows yellow to give him aprons |
| You can ride stagecoach | 6 | You can write a state course.... | You can run on a stage course |
| Mother sews yellow gingham aprons | 6 | Mother shows yellow game home aprons.... | Mother shows yellow to give him eight prints |
| sergeant | 2 | Ser...Sergeant.... | sad sergeant |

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
- The adapter fallback rule compares validation WER measured before the guard, which for base was dominated by loops (base val WER 1.86 / 17.75 in `adapter_meta`), so it is nearly always satisfied: a weak safeguard (not re-measured with the guarded base).


### 4e. Pre-guard vs guarded decoder (unseen prompts)

Pre-guard = decode before commit ea50ccf (max_new_tokens 444, no collapse; archived `logs/pre_guard/torgo_audit.json`); guarded = the same test clips re-decoded with the guarded decoder (headline tables above). Rates in %.

| adapter | N (unseen) | base WER pre -> guarded | LoRA WER pre -> guarded | base CER pre -> guarded | LoRA CER pre -> guarded | base loop clips pre -> guarded | LoRA loop clips pre -> guarded | base exact match pre -> guarded | LoRA exact match pre -> guarded |
|---|---:|---|---|---|---|---|---|---|---|
| F03 | 194 | 697.6 -> 29.3 | 22.2 -> 22.2 | 581.3 -> 17.0 | 11.1 -> 11.1 | 22 -> 10 | 3 -> 3 | 42.8 -> 45.9 | 58.8 -> 58.8 |
| M01 | 154 | 2019.1 -> 98.9 | 46.0 -> 46.0 | 1684.2 -> 62.5 | 25.8 -> 25.8 | 35 -> 18 | 0 -> 0 | 13.6 -> 13.6 | 37.0 -> 37.0 |
| F03_5min | 194 | 697.6 -> 29.3 | 25.3 -> 25.3 | 581.3 -> 17.0 | 88.8 -> 14.8 | 22 -> 10 | 4 -> 4 | 42.8 -> 45.9 | 50.5 -> 50.5 |

## Ablation: real-only vs synthetic→real LoRA (scored on real TORGO test, unseen prompts)

**Synthetic data was used ONLY to pre-train the LoRA (Parler-TTS clips, 78 min, 0 prompt overlap with TORGO); every score below is on REAL TORGO test speech, unseen prompts only.** Rates in %, corpus WER/CER (total edits / total reference words or characters), top-1, guarded decoder, beam 10, n_best 5, same normalisation as section 4. 'Exact' = share of utterances matching the prompt exactly. Only 2 dysarthric speakers (F03 mild, M01 severe), so this is a pilot, not a population result.

| speaker / adapters | N | base WER / CER / exact | SYN zero-shot WER / CER / exact | real-only WER / CER / exact | SYN->real WER / CER / exact |
|---|---:|---|---|---|---|
| F03: F03 vs SYN_F03 | 194 | 29.3 / 17.0 / 45.9 | 39.4 / 22.4 / 38.1 | 22.2 / 11.1 / 58.8 | 28.2 / 14.8 / 49.0 |
| M01: M01 vs SYN_M01 | 154 | 98.9 / 62.5 / 13.6 | 95.6 / 63.8 / 11.7 | 46.0 / 25.8 / 37.0 | 52.9 / 30.6 / 31.8 |
| F03: F03_5min vs SYN_F03_5min | 194 | 29.3 / 17.0 / 45.9 | 39.4 / 22.4 / 38.1 | 25.3 / 14.8 / 50.5 | 28.6 / 13.6 / 49.0 |

Paired per-utterance comparison, real-only vs SYN->real (word edits per utterance; 'better' = SYN->real has fewer edits). Sign test: exact two-sided, ties dropped. Bootstrap: 10 000 resamples of utterances, corpus-WER difference SYN->real minus real-only (positive = SYN->real worse), 95% CI, two-sided p.

| speaker / adapters | N | better | worse | same | sign-test p | WER diff (pts) [95% CI] | bootstrap p | insertion share real-only / SYN->real | S / D / I real-only | S / D / I SYN->real |
|---|---:|---:|---:|---:|---:|---|---:|---|---|---|
| F03: F03 vs SYN_F03 | 194 | 16 | 40 | 138 | 0.002 | +6.0 [+1.9, +10.3] | 0.005 | 13.9 / 16.4 | 86 / 1 / 14 | 106 / 1 / 21 |
| M01: M01 vs SYN_M01 | 154 | 12 | 23 | 119 | 0.089 | +7.0 [+1.5, +12.4] | 0.016 | 1.6 / 2.8 | 118 / 5 / 2 | 134 / 6 / 4 |
| F03: F03_5min vs SYN_F03_5min | 194 | 20 | 29 | 145 | 0.253 | +3.3 [-0.8, +7.4] | 0.126 | 12.2 / 16.9 | 101 / 0 / 14 | 108 / 0 / 22 |

Checks: seen-prompt bucket N = SYN_F03 0 (5-min subset view 0), SYN_M01 0 (5-min subset view 0), SYN_F03_5min 0 (5-min subset view 0); every LoRA decode asserted `ASRResult.adapter_id` == requested adapter (recorded: F03 {'SYN': ['SYN'], 'SYN_F03': ['SYN_F03']}; M01 {'SYN': ['SYN'], 'SYN_M01': ['SYN_M01']}; F03 {'SYN': ['SYN'], 'SYN_F03_5min': ['SYN_F03_5min']}). SYN_F03_5min was applied through `ANKAHI_ASR_FORCE_ADAPTERS=1`; its own fallback rule says `use_adapter=False` (val WER 0.202 base vs 0.214), so in production it would run the base model. Best real-val loss, real-only -> SYN->real: F03 0.6949 -> 0.7969; M01 0.9989 -> 1.1643; F03_5min 0.755 -> 0.9123.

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
| asr | 6055 | 155 | 4061 |
| correct | 3034 | 1133 | 2873 |
| tts | 1551 | 2756 | 6296 |

No end-to-end `total` measurements yet, so the 3 s budget cannot be checked; stage
numbers above are pooled across heterogeneous runs.

## Synthetic stress test (M2 at scale)

> **SYNTHETIC (Indic/Parler/IndicF5 TTS + simulated damage). Never a headline number.** Test split only (576 clips scored; languages: en, ta, hi). Audio is TTS speech with signal-processing damage, not people with impaired speech.
> Pipeline: guarded `transcribe(n_best=5)` then `correct(history=[], vocab=[], backend="ollama")`. The reference text is used only for scoring (never in ASR or the corrector). WER/CER are corpus-level (weighted by reference words/chars), normalisation as elsewhere in this file. best-of-5 = oracle n-best. impr/wors/same = per-clip WER of corrected vs top-1. confirm prec. = share of flagged (needs_confirm) clips whose corrected output is actually wrong (WER > 0); miss rate = share of unflagged clips whose corrected output is wrong. Cells are small (N shown); treat differences of a few points as noise.

> **Tamil:** this is Tamil's only accuracy coverage in this project (no real Tamil recordings exist), and it is synthetic. Treat it as a pipeline sanity check, not a measure of Tamil users' experience.

### Summary per language (SYNTHETIC (Indic/Parler/IndicF5 TTS + simulated damage))

- **en**: corrected WER 13.7% vs top-1 14.7% vs best-of-5 10.5% (N=200; 13 clips improved, 2 worsened, 185 unchanged). Correction helps at severity none (8.1->6.8%), mild (11.7->10.9%), moderate (13.7->12.3%), severe (23.4->22.6%). Confirm flag: 10/200 clips flagged, 100.0% of flagged were wrong (precision), but 67/190 unflagged outputs (35.3%) were wrong (miss rate); only 13.0% of all wrong outputs were flagged. Oracle gap 4.2 pts; the corrector captures 25% of it.
- **ta**: corrected WER 16.5% vs top-1 19.3% vs best-of-5 10.3% (N=188; 30 clips improved, 7 worsened, 151 unchanged). Correction helps at severity none (10.1->8.8%), mild (19.1->13.6%), moderate (15.0->13.4%), severe (28.5->25.5%). Confirm flag: 2/188 clips flagged, 100.0% of flagged were wrong (precision), but 93/186 unflagged outputs (50.0%) were wrong (miss rate); only 2.1% of all wrong outputs were flagged. Oracle gap 9.0 pts; the corrector captures 31% of it.
- **hi**: corrected WER 12.8% vs top-1 13.9% vs best-of-5 8.8% (N=188; 21 clips improved, 12 worsened, 155 unchanged). Correction helps at severity none (5.9->5.4%), mild (12.6->11.2%), moderate (14.5->11.7%). It hurts at severe (24.3->24.9%). Confirm flag: 9/188 clips flagged, 88.9% of flagged were wrong (precision), but 83/179 unflagged outputs (46.4%) were wrong (miss rate); only 8.8% of all wrong outputs were flagged. Oracle gap 5.2 pts; the corrector captures 23% of it.

### Overall per language (SYNTHETIC (Indic/Parler/IndicF5 TTS + simulated damage))

| Lang | Subset | N | top-1 WER | best-of-5 WER | corr. WER | top-1 CER | best-of-5 CER | corr. CER | impr/wors/same | flagged | confirm prec. | miss rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | all | 200 | 14.7 | 10.5 | 13.7 | 10.7 | 7.3 | 10.3 | 13/2/185 | 10 (5.0%) | 100.0 (10/10) | 35.3 (67/190) |
| en | degraded only | 150 | 16.9 | 12.5 | 16.0 | 12.1 | 8.4 | 11.8 | 9/1/140 | 8 (5.3%) | 100.0 (8/8) | 38.0 (54/142) |
| ta | all | 188 | 19.3 | 10.3 | 16.5 | 4.7 | 3.1 | 4.3 | 30/7/151 | 2 (1.1%) | 100.0 (2/2) | 50.0 (93/186) |
| ta | degraded only | 141 | 22.4 | 12.8 | 19.1 | 5.7 | 3.9 | 5.3 | 23/4/114 | 2 (1.4%) | 100.0 (2/2) | 54.0 (75/139) |
| hi | all | 188 | 13.9 | 8.8 | 12.8 | 7.0 | 4.5 | 6.5 | 21/12/155 | 9 (4.8%) | 88.9 (8/9) | 46.4 (83/179) |
| hi | degraded only | 141 | 16.6 | 11.1 | 15.2 | 8.7 | 5.8 | 8.0 | 18/11/112 | 8 (5.7%) | 87.5 (7/8) | 52.6 (70/133) |

### By language x severity, all conditions; clean = none (SYNTHETIC (Indic/Parler/IndicF5 TTS + simulated damage))

| Lang | Severity | N | top-1 WER | best-of-5 WER | corr. WER | top-1 CER | best-of-5 CER | corr. CER | impr/wors/same | flagged | confirm prec. | miss rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | none | 50 | 8.1 | 4.4 | 6.8 | 6.3 | 3.9 | 5.8 | 4/1/45 | 2 (4.0%) | 100.0 (2/2) | 27.1 (13/48) |
| en | mild | 53 | 11.7 | 8.4 | 10.9 | 8.4 | 5.5 | 7.9 | 4/1/48 | 0 (0.0%) | n/a | 32.1 (17/53) |
| en | moderate | 42 | 13.7 | 7.8 | 12.3 | 8.5 | 3.8 | 8.0 | 2/0/40 | 2 (4.8%) | 100.0 (2/2) | 37.5 (15/40) |
| en | severe | 55 | 23.4 | 18.9 | 22.6 | 17.8 | 14.1 | 17.7 | 3/0/52 | 6 (10.9%) | 100.0 (6/6) | 44.9 (22/49) |
| ta | none | 47 | 10.1 | 2.9 | 8.8 | 1.7 | 0.5 | 1.4 | 7/3/37 | 0 (0.0%) | n/a | 38.3 (18/47) |
| ta | mild | 37 | 19.1 | 6.8 | 13.6 | 4.0 | 1.8 | 3.2 | 9/1/27 | 0 (0.0%) | n/a | 48.6 (18/37) |
| ta | moderate | 40 | 15.0 | 7.1 | 13.4 | 3.1 | 1.6 | 3.0 | 5/3/32 | 0 (0.0%) | n/a | 55.0 (22/40) |
| ta | severe | 64 | 28.5 | 19.5 | 25.5 | 8.2 | 6.5 | 7.8 | 9/0/55 | 2 (3.1%) | 100.0 (2/2) | 56.5 (35/62) |
| hi | none | 47 | 5.9 | 1.8 | 5.4 | 2.0 | 0.7 | 1.8 | 3/1/43 | 1 (2.1%) | 100.0 (1/1) | 28.3 (13/46) |
| hi | mild | 54 | 12.6 | 5.5 | 11.2 | 4.8 | 2.7 | 4.8 | 8/6/40 | 1 (1.9%) | 100.0 (1/1) | 45.3 (24/53) |
| hi | moderate | 46 | 14.5 | 8.1 | 11.7 | 7.4 | 4.0 | 5.7 | 9/2/35 | 2 (4.3%) | 100.0 (2/2) | 54.5 (24/44) |
| hi | severe | 41 | 24.3 | 22.2 | 24.9 | 15.5 | 12.4 | 15.3 | 1/3/37 | 5 (12.2%) | 80.0 (4/5) | 61.1 (22/36) |

### By language x condition (SYNTHETIC (Indic/Parler/IndicF5 TTS + simulated damage))

| Lang | Condition | N | top-1 WER | best-of-5 WER | corr. WER | top-1 CER | best-of-5 CER | corr. CER | impr/wors/same | flagged | confirm prec. | miss rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | clean | 50 | 8.1 | 4.4 | 6.8 | 6.3 | 3.9 | 5.8 | 4/1/45 | 2 (4.0%) | 100.0 (2/2) | 27.1 (13/48) |
| en | whisper | 50 | 14.3 | 10.2 | 13.5 | 9.2 | 5.6 | 9.0 | 3/0/47 | 0 (0.0%) | n/a | 38.0 (19/50) |
| en | slurred | 50 | 26.6 | 20.6 | 25.0 | 19.7 | 14.9 | 19.1 | 4/1/45 | 6 (12.0%) | 100.0 (6/6) | 45.5 (20/44) |
| en | noisy | 50 | 9.9 | 6.8 | 9.4 | 7.6 | 4.9 | 7.3 | 2/0/48 | 2 (4.0%) | 100.0 (2/2) | 31.2 (15/48) |
| ta | clean | 47 | 10.1 | 2.9 | 8.8 | 1.7 | 0.5 | 1.4 | 7/3/37 | 0 (0.0%) | n/a | 38.3 (18/47) |
| ta | whisper | 47 | 16.9 | 6.8 | 13.0 | 3.1 | 1.7 | 2.7 | 7/1/39 | 0 (0.0%) | n/a | 44.7 (21/47) |
| ta | slurred | 47 | 38.1 | 27.4 | 34.2 | 11.9 | 9.5 | 11.4 | 9/1/37 | 2 (4.3%) | 100.0 (2/2) | 84.4 (38/45) |
| ta | noisy | 47 | 12.1 | 4.2 | 10.1 | 2.2 | 0.6 | 1.8 | 7/2/38 | 0 (0.0%) | n/a | 34.0 (16/47) |
| hi | clean | 47 | 5.9 | 1.8 | 5.4 | 2.0 | 0.7 | 1.8 | 3/1/43 | 1 (2.1%) | 100.0 (1/1) | 28.3 (13/46) |
| hi | whisper | 47 | 8.8 | 4.9 | 8.5 | 3.1 | 1.9 | 3.1 | 4/6/37 | 1 (2.1%) | 100.0 (1/1) | 39.1 (18/46) |
| hi | slurred | 47 | 28.1 | 21.9 | 27.3 | 16.2 | 12.1 | 16.0 | 6/4/37 | 5 (10.6%) | 100.0 (5/5) | 78.6 (33/42) |
| hi | noisy | 47 | 12.9 | 6.4 | 9.8 | 6.8 | 3.4 | 4.9 | 8/1/38 | 2 (4.3%) | 50.0 (1/2) | 42.2 (19/45) |

### By language x condition x severity (SYNTHETIC (Indic/Parler/IndicF5 TTS + simulated damage))

| Lang | Condition | Severity | N | top-1 WER | best-of-5 WER | corr. WER | top-1 CER | best-of-5 CER | corr. CER | impr/wors/same | flagged | confirm prec. | miss rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | clean | none | 50 | 8.1 | 4.4 | 6.8 | 6.3 | 3.9 | 5.8 | 4/1/45 | 2 (4.0%) | 100.0 (2/2) | 27.1 (13/48) |
| en | whisper | mild | 17 | 14.0 | 7.9 | 13.2 | 10.1 | 4.4 | 10.0 | 1/0/16 | 0 (0.0%) | n/a | 29.4 (5/17) |
| en | whisper | moderate | 13 | 11.2 | 9.0 | 10.1 | 4.8 | 3.5 | 4.6 | 1/0/12 | 0 (0.0%) | n/a | 30.8 (4/13) |
| en | whisper | severe | 20 | 16.0 | 12.2 | 15.5 | 11.0 | 7.5 | 10.6 | 1/0/19 | 0 (0.0%) | n/a | 50.0 (10/20) |
| en | slurred | mild | 20 | 14.8 | 12.3 | 14.2 | 11.1 | 9.1 | 10.6 | 2/1/17 | 0 (0.0%) | n/a | 35.0 (7/20) |
| en | slurred | moderate | 15 | 15.9 | 8.4 | 13.1 | 11.3 | 4.7 | 10.0 | 1/0/14 | 2 (13.3%) | 100.0 (2/2) | 38.5 (5/13) |
| en | slurred | severe | 15 | 53.0 | 43.5 | 51.3 | 40.4 | 33.2 | 40.4 | 1/0/14 | 4 (26.7%) | 100.0 (4/4) | 72.7 (8/11) |
| en | noisy | mild | 16 | 5.1 | 3.4 | 4.2 | 3.1 | 1.5 | 2.2 | 1/0/15 | 0 (0.0%) | n/a | 31.2 (5/16) |
| en | noisy | moderate | 14 | 13.4 | 6.2 | 13.4 | 9.0 | 2.9 | 9.0 | 0/0/14 | 0 (0.0%) | n/a | 42.9 (6/14) |
| en | noisy | severe | 20 | 11.2 | 9.5 | 10.7 | 9.9 | 8.3 | 9.9 | 1/0/19 | 2 (10.0%) | 100.0 (2/2) | 22.2 (4/18) |
| ta | clean | none | 47 | 10.1 | 2.9 | 8.8 | 1.7 | 0.5 | 1.4 | 7/3/37 | 0 (0.0%) | n/a | 38.3 (18/47) |
| ta | whisper | mild | 12 | 14.1 | 4.2 | 8.5 | 3.5 | 1.8 | 2.3 | 2/0/10 | 0 (0.0%) | n/a | 33.3 (4/12) |
| ta | whisper | moderate | 13 | 14.8 | 4.5 | 12.5 | 2.4 | 1.1 | 2.4 | 2/1/10 | 0 (0.0%) | n/a | 53.8 (7/13) |
| ta | whisper | severe | 22 | 19.6 | 9.5 | 15.5 | 3.4 | 2.1 | 3.2 | 3/0/19 | 0 (0.0%) | n/a | 45.5 (10/22) |
| ta | slurred | mild | 11 | 27.8 | 13.9 | 20.8 | 6.1 | 3.5 | 5.2 | 3/0/8 | 0 (0.0%) | n/a | 81.8 (9/11) |
| ta | slurred | moderate | 14 | 20.2 | 13.1 | 17.9 | 5.1 | 3.2 | 5.1 | 2/1/11 | 0 (0.0%) | n/a | 71.4 (10/14) |
| ta | slurred | severe | 22 | 53.0 | 41.7 | 49.7 | 18.1 | 15.6 | 17.5 | 4/0/18 | 2 (9.1%) | 100.0 (2/2) | 95.0 (19/20) |
| ta | noisy | mild | 14 | 16.1 | 3.2 | 11.8 | 2.8 | 0.5 | 2.5 | 4/1/9 | 0 (0.0%) | n/a | 35.7 (5/14) |
| ta | noisy | moderate | 13 | 9.8 | 3.7 | 9.8 | 1.8 | 0.6 | 1.6 | 1/1/11 | 0 (0.0%) | n/a | 38.5 (5/13) |
| ta | noisy | severe | 20 | 10.6 | 5.3 | 9.1 | 1.9 | 0.7 | 1.5 | 2/0/18 | 0 (0.0%) | n/a | 30.0 (6/20) |
| hi | clean | none | 47 | 5.9 | 1.8 | 5.4 | 2.0 | 0.7 | 1.8 | 3/1/43 | 1 (2.1%) | 100.0 (1/1) | 28.3 (13/46) |
| hi | whisper | mild | 20 | 8.8 | 3.1 | 8.1 | 2.6 | 1.4 | 2.6 | 3/4/13 | 1 (5.0%) | 100.0 (1/1) | 26.3 (5/19) |
| hi | whisper | moderate | 15 | 12.1 | 7.9 | 10.7 | 4.8 | 3.1 | 4.6 | 1/0/14 | 0 (0.0%) | n/a | 60.0 (9/15) |
| hi | whisper | severe | 12 | 3.4 | 3.4 | 5.7 | 1.3 | 1.1 | 1.9 | 0/2/10 | 0 (0.0%) | n/a | 33.3 (4/12) |
| hi | slurred | mild | 15 | 20.0 | 12.5 | 19.2 | 10.3 | 6.8 | 10.3 | 2/1/12 | 0 (0.0%) | n/a | 73.3 (11/15) |
| hi | slurred | moderate | 15 | 22.0 | 12.6 | 19.7 | 11.8 | 5.9 | 9.4 | 4/2/9 | 2 (13.3%) | 100.0 (2/2) | 69.2 (9/13) |
| hi | slurred | severe | 17 | 40.4 | 38.3 | 41.1 | 25.2 | 22.2 | 26.7 | 0/1/16 | 3 (17.6%) | 100.0 (3/3) | 92.9 (13/14) |
| hi | noisy | mild | 19 | 10.8 | 2.2 | 7.9 | 2.8 | 0.7 | 2.6 | 3/1/15 | 0 (0.0%) | n/a | 42.1 (8/19) |
| hi | noisy | moderate | 16 | 10.5 | 4.6 | 5.9 | 6.2 | 3.2 | 3.5 | 4/0/12 | 0 (0.0%) | n/a | 37.5 (6/16) |
| hi | noisy | severe | 12 | 19.8 | 15.6 | 18.8 | 13.9 | 8.0 | 10.7 | 1/0/11 | 2 (16.7%) | 50.0 (1/2) | 50.0 (5/10) |

### Five worst examples per language: most word errors left after correction (SYNTHETIC (Indic/Parler/IndicF5 TTS + simulated damage))

**en**

| clip | ref | top-1 | corrected | flagged? | WER top-1 / corr. |
|---|---|---|---|---|---|
| slurred/severe `en_0262.wav` | Where is Anjali? She said she'd come at noon. | Welcome to our assistant. She taught me. | Welcome to our assistant. She taught me. | NO | 100.0 / 100.0 |
| slurred/severe `en_0348.wav` | Can you set an alarm for the IPL match? | I love you, I love | I love you, | yes | 100.0 / 100.0 |
| slurred/severe `en_0243.wav` | Can the physiotherapist come in the afternoon instead? | I'm a big man, I'm a | I'm a big man, I'm a | yes | 100.0 / 100.0 |
| slurred/mild `en_0297.wav` | Can Nikhil video call me tonight? | I'm going to kill the video for me tonight. | I'm going to kill the deal for me tonight. | NO | 100.0 / 116.7 |
| whisper/severe `en_0348.wav` | Can you set an alarm for the IPL match? | And you said it more easily upon much. | and you set it more easily upon much. | NO | 88.9 / 77.8 |

**ta**

| clip | ref | top-1 | corrected | flagged? | WER top-1 / corr. |
|---|---|---|---|---|---|
| slurred/severe `ta_0311.wav` | சின்னசாமியிடம் பசுவுக்கு நேரத்துக்குத் தீவனம் போடச் சொல்லுங்கள், நான் சீக்கிரம் வீட்டுக்கு வந்துவிடுவேன். | சின்னசாமிரம் பசூக் நேரத்துக்குச் சியானம் போனார் குழந்தைகள் நான் சீக்கிரம் வீட்டிற்கு வந்துள்ளேன் | சின்னசாமிரம் பசூக் நேரத்துக்குச் சியானம் போனார் குழந்தைகள் நான் சீக்கிரம் வீட்டிற்கு வந்துள்ளேன் | NO | 80.0 / 80.0 |
| slurred/severe `ta_0460.wav` | கரண்ட் பில் ஆயிரத்து நானூறு ரூபாய் வந்திருக்கிறது, கட்டிவிடுங்கள். | ஆன்ஸில் ஆயிரத்து நான்கு நூறு ரூபாய் வந்து இருக்கிறது காட்சி விடுங்கள் | ஆன்ஸில் ஆயிரத்து நான்கு நூறு ரூபாய் வந்து இருக்கிறது காட்சி விடுங்கள் | NO | 114.3 / 114.3 |
| slurred/severe `ta_0061.wav` | குளிக்க ஒரு வாளி வெந்நீர் கொண்டு வாருங்கள், சோப்பையும் துண்டையும் மறக்காமல் எடுத்து வாருங்கள். | பொழிச்ச்சு ஒரு வாழிலின் நீர் சொந்து வாருங்கள் சோப்பையும் தொங்கையும் மறக்காமல் எழுத்து வாருங்கள் | பொழிச்ச்சு ஒரு வாழிலின் நீர் சொந்து வாருங்கள் சோப்பையும் தொங்கையையும் மறக்காமல் எழுத்து வாருங்கள் | NO | 54.5 / 54.5 |
| slurred/severe `ta_0140.wav` | கீழ்ப் பல் வலி காது வரைக்கும் பரவுகிறது, நேற்று இரவு முழுவதும் தூங்கவே முடியவில்லை. | கேசான் வழி சாது வைக்கம் பரவுகிறது நேற்று இரவு முழுவதும் சோங்கவே முடியவில்லை | கேசன் வழி சாது வைக்கம் பரவுகிறது நேற்று இரவு முழுவதும் சோங்கவே முடியவில்லை | NO | 54.5 / 54.5 |
| slurred/severe `ta_0195.wav` | கால்சியம் மாத்திரையும் இரும்புச்சத்து மாத்திரையும் ஒன்றாகக் கொடுக்காதீர்கள், இரண்டு மணி நேர இடைவெளி வேண்டும். | கார்சியும் வாச்சி மாச்சிரையும் இரும்பொற்றச்சு மாச்சிரையும் ஒன்றாகக் கொடுக்காதீர்கள் இரண்டு மணி மேல் இடைவெளி வேண்டும் | கார்ஸியும் வாச்சி மாச்சிரையும் இரும்பொற்செட்டு மாச்சிரையும் ஒன்றாகக் கொடுக்காதீர்கள் இரண்டு மணி மேல் இடைவெளி வேண்டும் | NO | 54.5 / 54.5 |

**hi**

| clip | ref | top-1 | corrected | flagged? | WER top-1 / corr. |
|---|---|---|---|---|---|
| slurred/severe `hi_0066.wav` | लाइट थोड़ी देर बंद कर दो, सिर में दर्द है और आँखें भारी हो रही हैं। | शायद थोड़ी डेढ़ बाद में लोग सिर में भर्त हैं और आखें भारी हो रही हैं | शायद थोड़ी डेढ़ बाद में लोग सिर में भर्त हैं और आखें भारी हो रही हैं | NO | 50.0 / 50.0 |
| slurred/severe `hi_0114.wav` | दवा निगलते ही खाँसी का दौरा पड़ता है। | ग्राहक के लड़के भी हाथों का भ्राव करता है | ग्राहक के लड़के भी हाथों का भ्राव करता है | NO | 87.5 / 87.5 |
| noisy/severe `hi_0285.wav` | बहू नेहा ही सब संभाल रही है। | बहु नेहा ही सब संभाल रही हैं सब संभाल रही हैं | बहु नेहा ही सब संभाल रही हैं सब संभाल रही हैं | NO | 85.7 / 85.7 |
| slurred/severe `hi_0221.wav` | सिस्टर, मेरी पर्ची पर ग़लत नाम लिखा है। | क्रिस्तन मेरे पर्चे पर भलक लाल देखा है | क्रिस्तन मेरे पर्चे पर भलक लाल देखा है | NO | 75.0 / 75.0 |
| slurred/severe `hi_0274.wav` | अंजलि ने कहा था बारह बजे तक आएगी। | अंजलि ने कहा जब हमारा वजय पढ़ाएगी | अंजलि ने आज हवाला भज्र लगायेंगे | NO | 62.5 / 75.0 |

### Worst regressions: corrected worse than top-1 (SYNTHETIC (Indic/Parler/IndicF5 TTS + simulated damage))

**en**

| clip | ref | top-1 | corrected | flagged? | WER top-1 / corr. |
|---|---|---|---|---|---|
| slurred/mild `en_0297.wav` | Can Nikhil video call me tonight? | I'm going to kill the video for me tonight. | I'm going to kill the deal for me tonight. | NO | 100.0 / 116.7 |
| clean/none `en_0309.wav` | Ask Prakash to bring my old photo album, I want to show the nurse. | Ask Prakash to bring my old photo album, I Want to Show the Nurse. | Asked Prakash to bring my old photo album, I Want to Show the Nurse. | NO | 0.0 / 7.1 |

**ta**

| clip | ref | top-1 | corrected | flagged? | WER top-1 / corr. |
|---|---|---|---|---|---|
| clean/none `ta_0064.wav` | யாராவது பக்கத்தில் உட்கார்ந்து சாப்பாடு ஊட்டி விடுங்கள், தனியாகச் சாப்பிட்டால் பாதி கீழே கொட்டுகிறது. | யாராவது பக்கத்தில் உட்கார்ந்து சாப்பாடு ஊட்டி விடுங்கள் தனியாக சாப்பிட்டால் பாதி கீழே கொட்டுகிறது | யாராவது பக்கத்தில் உட்கார்ந்து சாப்பாடு ஊட்டிவிடுங்கள் தனியாக சாப்பிட்டால் பாதி கீழே கொட்டுகிறது | NO | 9.1 / 27.3 |
| noisy/mild `ta_0064.wav` | யாராவது பக்கத்தில் உட்கார்ந்து சாப்பாடு ஊட்டி விடுங்கள், தனியாகச் சாப்பிட்டால் பாதி கீழே கொட்டுகிறது. | யாராவது பக்கத்தில் உட்கார்ந்து சாப்பாடு ஊட்டி விடுங்கள் தனியாக சாப்பிட்டால் பாதி கீழே கொட்டுகிறது | யாராவது பக்கத்தில் உட்கார்ந்து சாப்பாடு ஊட்டிவிடுங்கள் தனியாக சாப்பிட்டால் பாதி கீழே கொட்டுகிறது | NO | 9.1 / 27.3 |
| clean/none `ta_0229.wav` | கட்டு எத்தனை நாள் கழித்துப் பிரிப்பீர்கள்? | கட்டு எத்தனை நாள் கழித்துப் பிரிப்பீர்கள் | கட்டு எத்தனை நாள் கழித்து பிரிப்பீர்கள் | NO | 0.0 / 20.0 |
| clean/none `ta_0373.wav` | நாளை வானிலை நன்றாக இருந்தால் காலை டிபன் முடிந்ததும் வெளியே வெயிலில் கொஞ்சம் உட்காருகிறேன். | நாளை வானிலை நன்றாக இருந்தால் காலை டிபன் முடிந்ததும் வெளியே வெயிலில் கொஞ்சம் உட்காருகிறேன் | நாளை வானிலை நன்றாக இருந்தால் காலை டிபன் முடிந்ததும் வெளியே வெயிலில் கொஞ்சம் உட்கார்கிறேன் | NO | 0.0 / 9.1 |
| slurred/moderate `ta_0043.wav` | கொசு அதிகமாக இருக்கிறது, கொசுவர்த்தி ஏற்றுங்கள். | கொசு அதிகமா இருக்கிறது கொசுவர்த்தி ஏற்றுங்கள் | கொசு அதிகமாயிருக்கிறது கொசுவர்த்தி ஏற்றுங்கள் | NO | 20.0 / 40.0 |

**hi**

| clip | ref | top-1 | corrected | flagged? | WER top-1 / corr. |
|---|---|---|---|---|---|
| slurred/moderate `hi_0160.wav` | दोपहर के खाने से पहले शुगर चेक कर लेना। | दोपहर के हाल ही से पहले सुबह से कर लेना | दोपहर की हालत के पहले सुबह से कर लेना | NO | 44.4 / 55.6 |
| clean/none `hi_0285.wav` | बहू नेहा ही सब संभाल रही है। | बहू नेहा ही सब संभाल रही हैं | बहुएं नेहा ही सब संभाल रही हैं | yes | 14.3 / 28.6 |
| noisy/mild `hi_0267.wav` | गोलू सो गया? | गोलू सो गया | अब गोलू सो गया | NO | 0.0 / 33.3 |
| slurred/severe `hi_0274.wav` | अंजलि ने कहा था बारह बजे तक आएगी। | अंजलि ने कहा जब हमारा वजय पढ़ाएगी | अंजलि ने आज हवाला भज्र लगायेंगे | NO | 62.5 / 75.0 |
| slurred/moderate `hi_0285.wav` | बहू नेहा ही सब संभाल रही है। | बहू नेहारी सब संभाल रही है | बहुएं नेहारी सब संभाल रही है | yes | 28.6 / 42.9 |




<!-- quality_bar:start -->

## Quality bar (held-out user data)

> One speaker (the author). **All phrase-bank, personal and older clips are simulated impairments** (mumbled / whispered / slurred acted), not patients. Sample sizes are small; CIs are wide. Generated 2026-11-29 16:37 by `uv run python -m eval.quality_bar` (raw: `logs/quality_bar.json`, `logs/quality_bar_router.jsonl`; no transcripts stored).

### Verdicts

| Bar item | Result | Verdict |
|---|---|---|
| Phrase bank top-1 >= 75% and top-3 >= 90% (fused, LOPO-CV) | top-1 77.3% (34/44) [63-87], top-3 84.1% (37/44) [71-92] | **FAIL** |
| Personal LoRA beats base by a clear margin (held-out, hi n=7, en n=8) | hi dWER -0.143 CI [-0.4706, 0.1333]; en dWER -0.106 CI [-0.4186, 0.098]; pooled -0.122 CI [-0.3418, 0.0526] | **DIRECTIONAL ONLY: all CIs include 0; counts as FAIL for 'clear margin'** |
| No filler-only / hallucinated-loop transcripts; noise and silence give 'Didn't catch that' | 111 routed utterances: final sentence flagged 0, any candidate flagged 4; noise/silence non-empty output 1/14, tier != none 1/14 | **FAIL** |
| Latency: route() total under the 3 s budget (asr + match + correct) | speech clips total p50 2818.2 / p95 8157.1 ms (all 97); excluding the 4 language-switch model reloads p50 2811.3 / p95 6472.0 ms; over 3 s: 42 (steady-state 38) | **PASS at p50, FAIL at p95 in this run; earlier run with a lighter shared-GPU load: p50 1153.1 / p95 2492.5 ms** |

### 1. Phrase bank (take 1 enrols / take 2 queries and reverse)

44 clips, 22 phrases (hi+en mixed in one bank), 44 queries. Chance: top-1 4.5%, top-3 13.6%. Bar: top-1 >= 75%, top-3 >= 90%. The two directions reuse the same 44 clips, so queries are not independent: Wilson CIs below treat them as independent (optimistic); the phrase-clustered bootstrap column is the more honest interval.

**Mouth framing of the new videos (AVSR worker stats)**

- 44/44 videos processed, 8064 frames; face detected in 98.5% of frames; mouth in frame in 98.5% of frames (pooled); per clip min/median/max 0.814/1.0/1.0; 44/44 clips at >= 50% (counts as fully reliable), 2 below 90%. Old videos: mouth in frame for 0-9 % of frames (hi 0 %, en normal 8.8 %).

| Scorer | Top-1 [Wilson 95%] | Top-1 cluster-boot 95% | Top-3 [Wilson 95%] | Top-3 cluster-boot 95% | hi top-1/top-3 (n) | en top-1/top-3 (n) |
|---|---|---|---|---|---|---|
| Audio, mean-pool | 45.5% (20/44) [32-60] | [27, 64] | 59.1% (26/44) [44-72] | [41, 77] | 53.3%/66.7% (30) | 28.6%/42.9% (14) |
| Audio, DTW | 75.0% (33/44) [61-85] | [64, 84] | 84.1% (37/44) [71-92] | [75, 93] | 76.7%/90.0% (30) | 71.4%/71.4% (14) |
| Visual, mean-pool | 6.8% (3/44) [2-18] | [0, 18] | 18.2% (8/44) [10-32] | [4, 36] | 10.0%/26.7% (30) | 0.0%/0.0% (14) |
| Visual, DTW | 6.8% (3/44) [2-18] | [0, 14] | 18.2% (8/44) [10-32] | [9, 27] | 6.7%/13.3% (30) | 7.1%/28.6% (14) |
| Fused, production default params (not tuned here) | 72.7% (32/44) [58-84] | [61, 84] | 84.1% (37/44) [71-92] | [75, 93] | 73.3%/90.0% (30) | 71.4%/71.4% (14) |
| **Fused, params tuned by leave-one-phrase-out CV** | 77.3% (34/44) [63-87] | [66, 86] | 84.1% (37/44) [71-92] | [75, 93] | 80.0%/90.0% (30) | 71.4%/71.4% (14) |

Fusion parameters per LOPO fold (distinct values across the 22 folds): w_max: 0.1; slope: 0.0; q0: 0.2; audio_scorer: dtw; visual_scorer: mean. Mean query audio quality q_a 0.876, mean visual reliability r_v 0.985.

**Accuracy by query audio quality (tertiles of q_a)** - chart `docs/charts/phrasebank_quality.png`

| Bin | q_a range | n | Audio DTW top-1/top-3 | Visual mean top-1/top-3 | Fused (CV) top-1/top-3 |
|---|---|---|---|---|---|
| low | 0.72-0.86 | 15 | 80.0%/86.7% | 6.7%/20.0% | 80.0%/86.7% |
| mid | 0.86-0.90 | 14 | 78.6%/85.7% | 14.3%/14.3% | 78.6%/85.7% |
| high | 0.90-0.96 | 15 | 66.7%/80.0% | 0.0%/20.0% | 73.3%/80.0% |

Router acceptance gate (z >= 2.0, margin >= 0.3, default-params fused scores): accepted 19/44, precision of accepted 100.0%.

![phrase bank accuracy vs audio quality](charts/phrasebank_quality.png)

### 2. Personal LoRA, held-out sentences (independent recompute)

Held-out = sentences with split=test in `eval/personal_sentences.csv`: hi n=7, en n=8 clips, speaker dhruv, style mumbled (simulated). Top-1 and oracle best-of-5 WER/CER (normalised as documented), guarded decoder, n-best 5, adapters forced. Test set identical to the engineer's: True. Same-text overlap with training/other sets: {"hi": {"test_refs": 7, "also_in_personal_train_refs": 0, "also_in_phrasebank_texts": 0, "also_in_older_eval_refs": 0}, "en": {"test_refs": 8, "also_in_personal_train_refs": 0, "also_in_phrasebank_texts": 0, "also_in_older_eval_refs": 0}}. Not covered by that check: the held-out sentences come from the same recording session and room as the training takes (sentence-held-out, not session-held-out).

| Lang | Adapter | WER | CER | oracle WER (best of 5) | oracle CER | dWER vs base [paired boot 95% CI] | clips better/worse/same |
|---|---|---|---|---|---|---|---|
| hi (n=7, 35 words) | base | 62.9% | 42.8% | 51.4% | 33.3% | (reference) |  |
| hi (n=7, 35 words) | VAANI_HI | 71.4% | 40.2% | 62.9% | 35.2% | +0.086 [-0.0323, 0.2286] | 1/3/3 |
| hi (n=7, 35 words) | DHRUV_HI | 60.0% | 42.8% | 48.6% | 31.4% | -0.029 [-0.1471, 0.0968] | 3/2/2 |
| hi (n=7, 35 words) | DHRUV_HI_VAANI | 48.6% | 34.6% | 31.4% | 20.1% | -0.143 [-0.4706, 0.1333] | 4/2/1 |
| en (n=8, 47 words) | base | 51.1% | 40.9% | 44.7% | 36.1% | (reference) |  |
| en (n=8, 47 words) | DHRUV_EN | 40.4% | 33.2% | 29.8% | 23.1% | -0.106 [-0.4186, 0.098] | 2/1/5 |

Pooled live adapters (hi DHRUV_HI_VAANI + en DHRUV_EN) vs base, 15 clips: dWER -0.122, bootstrap 95% CI [-0.3418, 0.0526], clips better/worse/same [6, 3, 6], two-sided sign test p = 0.508.
Agreement with `logs/personal_ablation.json`: 6 rows compared, max |dWER| 0.0, max |dCER| 0.0; mismatches: none.
The four hi adapters were all scored on the same 7 clips and the best-looking one is the live one, so the hi gain is subject to a mild selection effect (the engineer states the choice was made on a validation carve-out, not on these clips).

### 3. Router: filler / hallucination check and tier distribution

`ankahi.router.route(..., user_id='dhruv')`, production adapter flags (not forced). 111 utterances. Detectors are independent of the project's guard: independent: filler-only token list, known Whisper hallucination phrases, word/2-gram/3-gram loops, gzip ratio>2.4 (>=40 bytes), one-word majority; applied to the final sentence, ASR top-1 and every candidate. Backends used: {'none': 14, 'ollama': 61, 'skip': 36}. Adapters seen: {'hi': ['DHRUV_HI_VAANI', 'None'], 'en': ['DHRUV_EN', 'None']}.

| Group | N | tiers | final sentence flagged | any text flagged | empty final | route() total p50 / p95 ms |
|---|---|---|---|---|---|---|
| noise_silence | 14 | {'none': 13, 'correct': 1} | 0 | 0 | 13 | 1.2 / 1743.4 |
| older_eval_normal | 20 | {'phrasebank+correct': 2, 'correct': 4, 'asr': 14} | 0 | 2 | 0 | 1986.0 / 5354.6 |
| older_eval_slurred | 20 | {'correct': 15, 'phrasebank+correct': 3, 'asr': 1, 'none': 1} | 0 | 1 | 1 | 3415.0 / 7056.2 |
| older_eval_whisper | 20 | {'phrasebank+correct': 2, 'correct': 4, 'asr': 14} | 0 | 0 | 0 | 1825.7 / 4381.1 |
| personal_heldout | 15 | {'correct': 8, 'phrasebank+correct': 3, 'asr': 4} | 0 | 0 | 0 | 3168.1 / 89481.5 |
| phrasebank_take2_with_take1_bank | 22 | {'correct': 8, 'phrasebank+correct': 11, 'asr': 3} | 0 | 1 | 0 | 4120.8 / 10784.9 |
| **all speech** | 97 | {'correct': 39, 'phrasebank+correct': 21, 'asr': 36, 'none': 1} | 0 | 4 | 1 | 2818.2 / 8157.1 |
| **all** | 111 | {'correct': 40, 'phrasebank+correct': 21, 'asr': 36, 'none': 14} | 0 | 4 | 14 | 2741.1 / 7382.9 |

Noise/silence snippets that produced text: `breathing_like_-30dB_hi` tier correct, reject_reason None, conf 0.649, needs_confirm True

Runs over 3 s: personal_heldout/`p08_hi` (language switch) total 272232.0 ms (asr 270477.6, correct 1568.3); personal_heldout/`p09_hi` total 5913.3 ms (asr 4582.6, correct 1217.6); personal_heldout/`p10_hi` total 7255.5 ms (asr 5603.8, correct 1526.7); personal_heldout/`p11_hi` total 5042.1 ms (asr 5040.9, correct 0.9); personal_heldout/`p13_hi` total 3168.1 ms (asr 1145.1, correct 1859.7); personal_heldout/`p14_hi` total 6157.1 ms (asr 6155.9, correct 0.8); older_eval_normal/`o30_hi` total 3124.1 ms (asr 1317.3, correct 1710.4); older_eval_normal/`o31_hi` total 6680.4 ms (asr 4974.1, correct 1495.0); older_eval_normal/`o32_hi` total 5284.8 ms (asr 5283.7, correct 0.8); older_eval_normal/`o38_hi` total 3211.1 ms (asr 3209.8, correct 0.9); older_eval_slurred/`o40_hi` total 4082.6 ms (asr 1483.6, correct 2491.8); older_eval_slurred/`o41_hi` total 7032.3 ms (asr 5500.3, correct 1337.2); older_eval_slurred/`o42_hi` total 7510.2 ms (asr 5648.5, correct 1642.1); older_eval_slurred/`o43_hi` total 6333.0 ms (asr 4881.5, correct 1262.2); older_eval_slurred/`o44_hi` total 4708.4 ms (asr 3082.7, correct 1492.1); older_eval_slurred/`o45_hi` total 5171.1 ms (asr 3430.2, correct 1622.4); older_eval_slurred/`o46_hi` total 4595.6 ms (asr 2994.3, correct 1466.5); older_eval_slurred/`o47_hi` total 4903.0 ms (asr 3229.1, correct 1466.5); older_eval_slurred/`o48_hi` total 3851.1 ms (asr 3849.7, correct 0.9); older_eval_slurred/`o49_hi` total 4767.7 ms (asr 2787.7, correct 1773.4); older_eval_whisper/`o50_hi` total 4372.1 ms (asr 2905.4, correct 1372.6); older_eval_whisper/`o51_hi` total 4551.3 ms (asr 2867.5, correct 1476.1); older_eval_whisper/`o54_hi` total 3910.6 ms (asr 1819.5, correct 1877.9); older_eval_whisper/`o55_hi` total 3516.3 ms (asr 3515.1, correct 0.8); older_eval_whisper/`o57_hi` total 4026.0 ms (asr 2200.2, correct 1645.7); noise_silence/`breathing_like_-30dB_hi` total 4134.7 ms (asr 2256.0, correct 1771.2); personal_heldout/`p00_en` (language switch) total 11159.9 ms (asr 9088.9, correct 1948.0); personal_heldout/`p01_en` total 3191.5 ms (asr 1295.6, correct 1779.4); phrasebank_take2_with_take1_bank/`pb02` (language switch) total 10744.7 ms (asr 7583.1, correct 2882.7); phrasebank_take2_with_take1_bank/`pb03` total 4833.3 ms (asr 3119.7, correct 1539.2); phrasebank_take2_with_take1_bank/`pb04` total 5335.2 ms (asr 3512.4, correct 1689.7); phrasebank_take2_with_take1_bank/`pb05` total 3784.1 ms (asr 1795.5, correct 1914.8); phrasebank_take2_with_take1_bank/`pb06` total 3995.6 ms (asr 2421.5, correct 1343.6); phrasebank_take2_with_take1_bank/`pb07` total 4895.8 ms (asr 2751.9, correct 1910.5); phrasebank_take2_with_take1_bank/`pb08` total 4462.9 ms (asr 2813.1, correct 1441.9); phrasebank_take2_with_take1_bank/`pb09` total 4027.5 ms (asr 2465.3, correct 1350.2); phrasebank_take2_with_take1_bank/`pb10` total 4710.1 ms (asr 2915.7, correct 1588.4); phrasebank_take2_with_take1_bank/`pb11` total 4214.0 ms (asr 2455.8, correct 1489.6); phrasebank_take2_with_take1_bank/`pb12` total 4392.2 ms (asr 2610.4, correct 1533.4); phrasebank_take2_with_take1_bank/`pb13` total 3901.0 ms (asr 2265.7, correct 1374.0); phrasebank_take2_with_take1_bank/`pb15` total 13902.5 ms (asr 13901.9, correct 0.5); phrasebank_take2_with_take1_bank/`pb22` total 4993.1 ms (asr 1423.6, correct 3355.2); phrasebank_take2_with_take1_bank/`pb01` (language switch) total 10787.0 ms (asr 8854.2, correct 1757.4)

Noise/silence snippets (14): non-empty output 1, tier other than none 1. Real speech routed to tier none: 1/97. Consistency: tier none with text 0, empty final outside tier none 0. Phrase-bank group: final sentence equals the phrase 15/22, phrase among candidates 18/22.

Flagged items (ids only):

- older_eval_normal `o00_en` tier correct: final [], other {'cand1': ['known_hallucination[thank you]']}
- older_eval_normal `o01_en` tier correct: final [], other {'cand2': ['known_hallucination[thank you]']}
- older_eval_slurred `o19_en` tier correct: final [], other {'cand2': ['known_hallucination[thanks]']}
- phrasebank_take2_with_take1_bank `pb17` tier correct: final [], other {'cand2': ['known_hallucination[thank you]']}

Earlier run (same code path, lighter GPU load, before the shared-GPU LoRA training started; 111 utterances): asr p50/p95 530.3/1375.6 ms; match p50/p95 200.2/224.4 ms; correct p50/p95 800.9/970.9 ms; total p50/p95 1153.1/2492.5 ms; speech clips over 3 s: 5/97. Its filler/loop counts: final sentence flagged 0, any candidate flagged 4, noise/silence non-empty 1/14. run 1 (16:05-16:08 IST): before the Vaani LoRA training started on the shared GPU (16:17). Ollama read-timed-out once (warm-up call); an OpenAI cloud retry fired on that warm-up call (private n-best text left the machine once; fixed in later runs with ANKAHI_CLOUD_RETRY=0). Detectors did not log the matched pattern in this run.

### 4. Per-stage latency (ms) on these runs vs the 3 s budget

wall time of route() per utterance (asr + match + correct); GPU/Ollama shared with the live backend; excludes capture, VAD and TTS. Warm-up call per language excluded.

| Set | N | asr p50/p95 | match p50/p95 (N) | correct p50/p95 | total p50/p95 | over 3 s |
|---|---|---|---|---|---|---|
| all speech | 97 | 1726.5 / 6441.3 | 206.3 / 261.0 (61) | 1284.8 / 1911.4 | 2818.2 / 8157.1 | 42 |
| noise/silence | 14 | 0.8 / 1028.0 | 97.8 / 106.3 (2) | 0.5 / 620.6 | 1.2 / 1743.4 | 1 |
| noise_silence | 14 | 0.8 / 1028.0 | 97.8 / 106.3 (2) | 0.5 / 620.6 | 1.2 / 1743.4 | 1 |
| older_eval_normal | 20 | 1381.7 / 4989.6 | 207.1 / 216.9 (6) | 0.8 / 1505.8 | 1986.0 / 5354.6 | 4 |
| older_eval_slurred | 20 | 1907.5 / 5507.7 | 194.4 / 217.3 (19) | 1393.8 / 1809.3 | 3415.0 / 7056.2 | 10 |
| older_eval_whisper | 20 | 1402.3 / 2935.9 | 190.8 / 211.5 (6) | 0.8 / 1657.3 | 1825.7 / 4381.1 | 5 |
| personal_heldout | 15 | 1433.2 / 87505.5 | 185.7 / 256.5 (11) | 1322.5 / 1886.2 | 3168.1 / 89481.5 | 8 |
| phrasebank_take2_with_take1_bank | 22 | 2438.7 / 8790.6 | 221.2 / 269.3 (19) | 1485.4 / 2834.3 | 4120.8 / 10784.9 | 15 |

<!-- quality_bar:end -->

## Attribution

Clean audio and reference transcripts: Google FLEURS (Conneau et al., 2022), CC-BY-4.0; clip
ids in `eval/synth_attribution.csv`. Selection: first 25 utterances per language in test-split
stream order with duration 3-12 s, repeated sentence ids skipped. 13 English source clips are
very low-level (RMS < -60 dBFS) and one Tamil clip clips at full scale; kept as-is in `clean`
(levels in `logs/synth_levels.csv`).
