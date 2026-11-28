# Morning summary (Sun 30 Nov 2026)

> **Status: DRAFT written 29 Nov ~03:00 IST, before the overnight repetition-guard re-run.** The numbers below are the evaluator-reviewed results *without* the guard. This page is updated as each overnight step lands; see the change log at the bottom.

## Headline numbers (REAL speech only)

### (a) Your 60 recordings: one speaker (you), 10 sentences × 3 speaking styles × 2 languages. Whisper and slurred are acted, not clinical.
WER % (CER % in brackets). "Best of 5" = the best of our 5 alternative transcripts (oracle). "LLM" = after Gemma correction. Lower is better.

| Lang | Style | N | Ours top-1 | Best of 5 | Ours + LLM | Whisper large-v3 | Sarvam* |
|---|---|---|---|---|---|---|---|
| Hindi | out loud | 10 | 4.8 (1.9) | 3.2 (1.1) | 4.8 (1.9) | 11.3 (5.3) | 3.2 (1.1) |
| Hindi | whisper | 10 | 30.6 (24.9) | 25.8 (20.4) | 25.8 (21.5) | 611 (416) † | 16.1 (14.0) |
| Hindi | slurred | 10 | 77.4 (57.7) | 67.7 (47.9) | 77.4 (55.1) | 971 (777) † | 59.7 (50.2) |
| English | out loud | 10 | 1.6 (1.0) | 1.6 (1.0) | 1.6 (1.0) | n/a | 1.6 (1.0) |
| English | whisper | 10 | 16.4 (9.4) | 6.6 (4.2) | 16.4 (9.4) | n/a | 11.5 (7.0) |
| English | slurred | 10 | 1174 (983) † | 1159 (968) † | 65.6 (57.1) | n/a | 70.5 (63.8) |

Ours = IndicWhisper-medium (Hindi), whisper-large-v3-turbo (English). † = inflated by repetition loops (e.g. "Hey, hey, hey…"); the overnight guard targets exactly this. Without the 4 looping clips, English slurred is 32.4 % top-1 / 23.5 % best-of-5 (N=6).
\*Sarvam: informal comparison only. Its terms (§10.5(a)) restrict using its outputs to develop/test ML; we never train or tune on it.

Per-stage latency on your clips (median / p95): Hindi ASR 0.84 / 1.35 s + correction 2.31 / 2.82 s = **3.1 s, over the 3 s budget**; English ASR 0.13 s + correction 1.13 s. Sarvam round trip ~0.35–0.43 s.

### (b) TORGO dysarthric speakers: per-user LoRA, test prompts never seen in training (seen-prompt bucket N=0, leakage audit clean)

| Speaker | Severity | Train audio | N test | Base + loop cap WER | LoRA WER | Exact match base → LoRA |
|---|---|---|---|---|---|---|
| F03 | moderate | 35 min | 194 | 61.5 % | **22.2 %** | 42.8 → 58.8 % |
| M01 | severe | 34 min | 154 | 201.5 % | **46.0 %** | 13.6 → 37.0 % |
| F03 (5 min only) | moderate | 5 min | 194 | 61.5 % | **25.3 %** | 42.8 → 50.5 % |

Raw base WER without any loop cap: F03 698 %, M01 2019 % (96 % of base errors are inserted repeated words).

Both tables are evaluator-reviewed (docs/reviews/M1.md, M2.md, M5.md; sign-off table in docs/results.md).

## Key findings in plain English
1. **Personalisation works.** With 5–35 minutes of a dysarthric speaker's own audio, a small LoRA adapter cuts word errors on sentences it never heard by about 64–77 % relative (F03 61.5→22.2 %, M01 201.5→46.0 %). Even 5 minutes gets most of the gain.
2. **The off-the-shelf models break on impaired speech by looping.** Whisper repeats words endlessly on slurred or very short audio. That inflates error rates into the hundreds and would look terrible live. The repetition guard (overnight) is the fix.
3. **On your acted clips, normal speech is near-perfect and impairment is hard.** Hindi slurred is ~77 % WER. The right answer is often among our 5 alternatives ("best of 5" is better everywhere), but **the LLM corrector rarely picks it**: 6 of 60 clips improved, 1 got worse.
4. **Sarvam's commercial ASR beats our open models on impaired speech.** Ankahi's case is personalisation, your own voice, and privacy (fully local), not generic accuracy.
5. **Latency:** English fits the 3 s budget; Hindi (IndicWhisper + Gemma) is just over.

## Blocked on you
- **Indic Parler-TTS access**: still 403 for the token's Hugging Face account `dhruvxxx`. If you accepted with a different account, accept with `dhruvxxx` (or swap the token). The synthetic dataset uses a fallback meanwhile.
- **MCP logins** (Vercel, Cloudflare) for the live link: planned for this morning.
- **Listen checks**: Hindi XTTS samples, Tamil IndicF5 samples (`data/tts_samples/`).
- **Consent screen** for your own voice, if you want the demo to speak in your voice (your voice samples are recorded; nothing is cloned yet).
- Older decisions still open: docs/blocked.md.

## Top 3 for Sunday
1. **Demo video + deck** (M6): the charts are ready in docs/charts/; record the 3-minute demo.
2. **Live link**: Vercel + Cloudflare named tunnel (needs your logins), rotate the PIN, run the pre-public checklist.
3. **Your voice in the demo**: consent screen → clone from your voice sample → listen check.

## Change log
- 29 Nov ~03:00: draft with pre-guard, evaluator-reviewed numbers. Repo pushed to private GitHub (e20a4b9) after a secret/recordings gate.
