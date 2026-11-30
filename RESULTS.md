# Ankahi results (final, 30 Nov 2026)

Real speech only. WER = word error rate (lower is better), strict normalisation, pooled over utterances. "Best-of-3" =
the right sentence is one of the three options on the patient-pick screen. N is given everywhere; small N means wide
uncertainty. Synthetic speech is never used in these numbers.

## 1. The user's own mumbled speech (live model v2)
One speaker (the developer), acted mumbling, 35 Personalise takes per language, sentence-disjoint 5-fold CV
(`eval/cv_personal.py`, `eval/cv_folds.json`).

| lang | base | v1 | **v2 (live)** | v2 best-of-3 | nested-CV estimate | held-out (n) |
|---|---|---|---|---|---|---|
| Hindi | 55.2 % | 52.5 % | **39.9 %** | 38.2 % | 44.8 % | 48.6 % (7) |
| English | 58.1 % | 48.1 % | **33.8 %** | 26.2 % | 33.8 % | 46.8 % (8) |

v2 vs v1, top-1: Hindi −12.6 pts [95 % CI −19.9, −6.2]; English −14.3 [−23.9, −5.7] (paired sentence bootstrap).
The v2 settings were chosen on this CV, so the **nested** column is the less optimistic estimate (selection redone without
the scored fold). The held-out takes are too few to separate v1 from v2. Sources: [docs/asr-sweep.md](docs/asr-sweep.md),
[docs/honest-check.md](docs/honest-check.md).

## 2. Real dysarthric speakers (TORGO), the same recipe, ~5 min of each speaker
Test prompts never seen in training; 1,062 test utterances over 8 speakers ([docs/torgo-v2.md](docs/torgo-v2.md)).

| speaker | severity | base | v1 recipe | **v2 recipe** | v2 best-of-3 |
|---|---|---|---|---|---|
| F04 | mild | 12.9 % | 12.0 % | **10.5 %** | 5.1 % |
| M03 | mild | 3.6 % | 5.5 % | **3.0 %** | 0.3 % |
| F03 | moderate | 28.2 % | 24.2 % | **21.6 %** | 15.6 % |
| M05 | moderate-severe | 60.8 % | 33.9 % | **30.1 %** | 21.3 % |
| F01 | severe | 63.4 % | 41.1 % | **36.6 %** | 31.2 % |
| M01 | severe | 109.9 % | 60.7 % | **51.8 %** | 43.4 % |
| M02 | severe | 65.5 % | 35.7 % | **35.4 %** | 30.4 % |
| M04 | severe | 92.4 % | 49.3 % | **45.6 %** | 38.5 % |

v2 < base for 8/8 (CI excludes 0 for the 6 moderate-to-severe speakers); v2 < v1 for 8/8 (CI excludes 0 for M01, M05).
Base WER above 100 % = inserted words; v2 removes ~88 % of insertions for severe speakers ([docs/torgo-errors.md](docs/torgo-errors.md)).

**Where it still fails:** isolated single words (severe speakers: 60 % wrong vs 30 % in sentences; homophones are only
5-14 % of those errors). The top-3 pick recovers the word for 51 % of severe single-word prompts.

**Unseen speakers (no enrolment):** a stage-1 adapter trained on the other 7 TORGO speakers (leave-one-speaker-out, test
prompts excluded everywhere) cuts WER for a new speaker before any personal data: M01 109.9 → 60.7 %, M05 60.8 → 32.3 %;
with ~5 min of personal data on top: 52.6 % and 26.3 % ([docs/torgo-stage1.md](docs/torgo-stage1.md)). The same stage-1
did **not** help the user's own (acted, Hindi/English) data (+3 to +4 pts, [docs/stack-v3.md](docs/stack-v3.md)), so it is
not in the live model.

## 3. Other components (from earlier milestones, details in [docs/results.md](docs/results.md))
| component | result | N |
|---|---|---|
| Clear (normal) speech, user | Hindi 4.8 %, English 1.6 % WER | 10 + 10 clips |
| LLM correction (Gemma, Hindi) | 44.4 → 40.4 % WER (CI excludes 0); Sarvam-105B 42.5 % | 65 clips |
| Phrase bank (30 personal phrases) | 77 % top-1, 84 % top-3 (audio + visual fusion) | user's bank |
| Lip-reading features (Auto-AVSR) | at chance on this user's phrase bank | user's bank |
| Synthetic dysarthric pre-training | worse than real-only (F03 p=0.002, M01 p=0.016) | TORGO |

## 4. Tried and rejected tonight
- TORGO stage-1 under the personal adapter for the user: worse at the first seed in both languages.
- Top-3 near-duplicate filter: best-of-3 got worse (TORGO 22.2 → 24.8 %) ([docs/top3-dedup.md](docs/top3-dedup.md)).

## Caveats
One user, acted (not clinical) impairment; TORGO is 8 speakers reading prompts in a lab; TORGO and the v2 recipe use
~5 min of speech per speaker; numbers on the user's data come from 35 takes per language.
