# Morning summary (Sun 30 Nov 2026)

> Numbers below use the **guarded decoder** (repetition/length guard, commit ea50ccf) and are **evaluator-reviewed** (docs/reviews/M1.md, M2.md, M5.md post-guard addenda; sign-off in docs/results.md, dated 29 Nov). Real speech only. Synthetic results live in docs/results.md §1 and are never headline numbers.

## Headline numbers (REAL speech only)

### (a) Your 60 recordings: one speaker (you), 10 sentences × 3 styles × 2 languages. Whisper and slurred are acted, not clinical.
WER % (CER % in brackets). Best of 5 = best of our 5 alternative transcripts (oracle). LLM = after Gemma correction. Lower is better.

| Lang | Style | N | Ours top-1 | Best of 5 | Ours + LLM | Whisper large-v3 | Sarvam* |
|---|---|---|---|---|---|---|---|
| Hindi | out loud | 10 | 4.8 (1.9) | 3.2 (1.1) | 4.8 (1.9) | 11.3 (5.3) | 3.2 (1.1) |
| Hindi | whisper | 10 | 30.6 (24.9) | 25.8 (20.4) | 25.8 (21.5) | 58.1 (36.2) | 16.1 (14.0) |
| Hindi | slurred | 10 | 77.4 (57.7) | 67.7 (47.9) | 77.4 (54.7) | 91.9 (74.0) | 59.7 (50.2) |
| English | out loud | 10 | 1.6 (1.0) | 1.6 (1.0) | 1.6 (1.0) | n/a | 1.6 (1.0) |
| English | whisper | 10 | 16.4 (9.4) | 6.6 (4.2) | 16.4 (9.4) | n/a | 11.5 (7.0) |
| English | slurred | 10 | 65.6 (57.1) | 54.1 (44.6) | 62.3 (51.6) | n/a | 70.5 (63.8) |

Ours = IndicWhisper-medium (Hindi), whisper-large-v3-turbo (English). Before the guard, English slurred was 1174 % and Whisper large-v3 Hindi 611 / 971 % (repetition loops). The guard collapses those loops into short stubs, which is why English slurred drops: that's a loop artefact disappearing, not better recognition.
\*Sarvam: informal comparison only. Its terms (§10.5(a)) restrict using its outputs to develop/test ML; we never train or tune on it.

Latency on your clips (median / p95, GPU shared with an overnight job, so a slight overestimate): Hindi ASR 1.5 / 2.0 s + correction 1.3 / 1.4 s → Hindi p95 ≈ 3.6 s, **over the 3 s budget**. English ASR 0.3 / 1.1 s + correction 1.3 / 1.4 s, inside it. An earlier, unshared run measured Hindi at 3.1 s median.

### (b) TORGO dysarthric speakers: per-user LoRA, test prompts never seen in training (seen-prompt bucket N=0, leakage audit re-run clean)

| Speaker | Severity | Train audio | N test | Base (guarded) WER | LoRA WER | Exact match base → LoRA |
|---|---|---|---|---|---|---|
| F03 | moderate | 35 min | 194 | 29.3 % | **22.2 %** | 45.9 → 58.8 % |
| M01 | severe | 34 min | 154 | 98.9 % | **46.0 %** | 13.6 → 37.0 % |
| F03 (5 min only) | moderate | 5 min | 194 | 29.3 % | **25.3 %** | 45.9 → 50.5 % |

**Ablation (step 4): does pre-training on synthetic speech help?** Scored on the same real TORGO unseen-prompt test splits. Synthetic data (78 min of English TTS speech with simulated damage) was used only for pre-training.

| Speaker | N | Base | Synthetic only | Real only | Synthetic → real | Real-only vs synthetic→real |
|---|---|---|---|---|---|---|
| F03 | 194 | 29.3 % | 39.4 % | **22.2 %** | 28.2 % | real-only better, p=0.002 |
| M01 | 154 | 98.9 % | 95.6 % | **46.0 %** | 52.9 % | real-only better, bootstrap p=0.016 |
| F03 (5 min) | 194 | 29.3 % | 39.4 % | **25.3 %** | 28.6 % | n.s. (p=0.25) |

Correction to the earlier draft: the "base + loop cap 61.5 % / 201.5 %" baseline was a post-hoc estimate. With the real guarded decoder, the base is much stronger for F03, so the honest LoRA gain is **−7 points for the moderate speaker and −53 points for the severe one**.

## Key findings in plain English
1. **Personalisation helps most where it's needed most.** For the severely dysarthric speaker (M01), a small LoRA adapter trained on ~34 minutes of his speech more than halves word errors on sentences it never heard (98.9 → 46.0 %) and nearly triples exact matches. For the moderate speaker (F03) the gain is smaller (29.3 → 22.2 %), and 5 minutes of audio already gets most of it.
2. **Off-the-shelf Whisper breaks on impaired speech by looping.** It repeats words endlessly ("hey hey hey…"). The new guard removes almost all loops (real clips 4 → 1, TORGO word loops → 0) without cutting normal speech. The review caught that a collapsed stub (e.g. "Hey") was passed through confidently. **Fixed overnight (5f72e49), evaluator-verified:** collapsed stubs are now always flagged "please confirm" (your 3 looping clips: flagged; normal speech: no extra confirms; all WER/CER unchanged). Still open: letter-level loops ("Sssss…") aren't collapsed yet.
3. **On your acted clips, normal speech is near-perfect and impairment is hard.** Hindi slurred stays ~77 % WER. The right answer is often among our 5 alternatives ("best of 5" beats top-1 almost everywhere), but **the LLM corrector rarely picks it**. Treat 1–2 clip differences as noise: the corrector isn't fully reproducible.
4. **Sarvam's commercial ASR beats our open models on impaired Hindi** (and English whisper). Ankahi's case is personalisation, your own voice and privacy (fully local), not generic accuracy. IndicWhisper clearly beats plain Whisper large-v3 on Hindi.
5. **Synthetic pre-training doesn't help; real recordings do.** Pre-training the adapter on 78 minutes of synthetic damaged speech made results *worse* than training on the speaker's real recordings alone (significantly for both speakers), even when only 5 minutes of real audio exist. Pilot-scale (2 speakers, one recipe), but the message is clear: per-user real data beats synthetic volume.
6. **The "please confirm" safety net is accurate but rarely fires** (SYNTHETIC stress test, 576 clips, en + hi + ta). Flagged outputs were almost always really wrong (89–100 %), but only 13 % (English), 9 % (Hindi) and 2 % (Tamil) of wrong outputs got flagged. The corrector recovers only 23–31 % of the gap to the best-of-5 answer. Improving the confirm rule matters more than the LLM itself.
7. **Latency:** English fits the 3 s budget; Hindi is ~3.1–3.6 s. Skipping the LLM when the 5 alternatives agree would bring it under.

## Blocked on you
- **Indic Parler-TTS access**: 403 for the token's Hugging Face account `dhruvxxx`. If you accepted with a different account, accept with `dhruvxxx` (or swap the token). The synthetic dataset used a fallback meanwhile (English: parler-tts-mini; Hindi + Tamil: IndicF5 cloning public FLEURS voices, through the consent path).
- **MCP logins** (Vercel, Cloudflare) for the live link.
- **Listen checks**: Hindi XTTS and Tamil IndicF5 samples (`data/tts_samples/`).
- **Consent screen** for your own voice, if the demo should speak as you (samples recorded; nothing cloned yet).
- Older open decisions: docs/blocked.md.

## Top 3 for Sunday
1. **Demo with your own voice**: consent screen → clone from your voice sample → listen check → record the 3-minute demo (the "please confirm" step for unclear speech is now in place).
2. **Deck**: charts are ready in docs/charts/ (real_asr_*, real_baselines_*, torgo_lora); lead with the M01 personalisation result and the honest real-clip table.
3. **Live link**: Vercel + Cloudflare named tunnel (your logins), rotate the PIN, run the pre-public checklist (docs/deploy.md) before making the repo public.

## Change log
- 29 Nov ~03:00: first draft (pre-guard numbers). Repo pushed to private GitHub after a secret/recordings gate.
- 29 Nov ~04:20: updated to guarded, re-reviewed numbers (cb9ce5f). TORGO baseline corrected from the post-hoc estimate to the real guarded decoder.
- 29 Nov ~04:40: safety fix for collapsed stubs (5f72e49).
- 29 Nov ~06:30: Hindi synthetic data (490 sentences, IndicF5 via consent path) added and included in the stress test (576 clips total).
- 29 Nov ~05:45: step 4 ablation scored and reviewed: synthetic→real worse than real-only (F03 p=0.002, M01 bootstrap p=0.016).
- 29 Nov ~05:00: step 3 (synthetic dataset en + ta, M2 stress test) pushed (ef819e9); Hindi synthetic still generating. Step 4 (LoRA ablation) started.
- 29 Nov ~04:55: evaluator verified the fix: real-clip numbers identical; M01 base 98.5 → 98.9 % (one letter-level loop now wins top-1); all LoRA numbers unchanged.
