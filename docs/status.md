# Ankahi: status after the autonomous run (27–28 Nov 2026)

**Test suite:** `py -3.11 -m uv run pytest -q` → **78 passed** (GPU, live Gemma via Ollama, XTTS, and real end-to-end API tests included). `cd web; npm run build` → OK.
**Evaluator sign-off:** every finished milestone has an independent review in `docs/reviews/` and a verdict in the sign-off table at the top of [results.md](results.md). See the "Sign-off" section below.

## Tasks 1–5

| # | Task | State | Evidence |
|---|---|---|---|
| 1 | **M2 LLM correction** | **Done**, tested on synthetic degraded audio | `ankahi/correct/`, `prompts/correct_v1.md`, results.md §1 |
| 2 | **M3 voice cloning + consent + similarity** | **Done for hi/en**; Tamil blocked | `ankahi/tts/`, `ankahi/consent/`, results.md §5, `docs/voice-notes.md` |
| 3 | **M4 UI + API + fallback + deploy docs** | **Done for the local demo**; fallback mocked | `ankahi/api/`, `ankahi/fallback/`, `web/`, `docs/deploy.md` |
| 4 | **M5 TORGO baseline + LoRA** | **Done**: 2 speakers + a 5-minute variant, leakage-audited | `ankahi/asr/adapters.py`, results.md §4, `docs/reviews/M5.md` |
| 5 | **Repo hygiene** | **Done** except the code licence (your call) | `README.md`, `.env.example`, `docs/results.md`, `scripts/charts.py`, `docs/charts/*.png` |

### 1. M2: LLM correction
- One Gemma-3-12B call per utterance (Ollama, JSON schema, temperature 0). Two modes: *select* a hypothesis (MONA LISA's "LISA") or make a *minimal edit* (HyPoradise). Confidence blends the LLM's self-report, agreement between hypotheses, and word support. Low confidence → the UI asks you to confirm. Any failure → top-1 with low confidence.
- **Synthetic, preliminary results** (FLEURS sentences + simulated degradation, 25 clips per language × 5 conditions = 375 clips; *not* real impaired speech):
  - Best-of-5 (oracle) is consistently better than top-1, so the n-best list does contain better hypotheses.
  - **Correction makes small gains at best on this data, and sometimes hurts** (evaluator's per-clip analysis: 54 improved, 16 worsened, 305 unchanged).
    - Typical gains are 0.4–2 WER points on hi/ta and noisy/slurred en. At N=25 per cell that is within noise.
    - hi severe: 76% → 71%.
    - en severe: 189% → 90%, but that is **loop truncation, not accuracy**. 3 of 25 top-1s were 222–317-word Whisper loops; on the other 22 clips it is 45.8% → 45.0%.
    - en clean **6.0% → 8.5%** and en whisper **7.6% → 10.1% (worse)**. In each case one clip had its second sentence deleted by edit mode; both were flagged `needs_confirm`, so the UI would have asked first.
  - This matches HyPoradise's caveat that LLM correction can hurt clean speech. Fix ideas: a length-ratio guard on edit mode, and skipping the LLM when the hypotheses agree (see Next steps). Do *not* tune thresholds on this same test set.
  - **Honest deck framing:** the n-best list contains better hypotheses (oracle < top-1 everywhere), but this corrector doesn't reliably recover them yet. That's a measured gap, not a headline gain.
- Warm latency: ~1.05 s p50 for a correction call on its own; batch numbers in results.md are inflated by GPU sharing.
- The Sarvam fallback client is written but **never run** (no key); a mock is used.

### 2. M3: Voice cloning, consent, similarity
- XTTS v2 (coqui-tts 0.28) for hi/en, tested **only with public voices**: LJSpeech (public domain) and a FLEURS Hindi speaker (CC-BY-4.0). The CPML non-commercial licence was accepted for the hackathon demo; it is disclosed in the README.
- Consent: no cloning without a stored ConsentRecord, consent is re-checked on every `speak()`, revoking deletes the reference and cached latents, and every WAV is tagged SYNTHETIC.
- ECAPA speaker similarity (20 samples, re-verified by the evaluator): synthetic vs its own reference **0.42**, vs another speaker **0.06**, two real speakers 0.08. All 20 samples are closer to their own speaker than to the other.
- XTTS speed: ~0.84 s median per sentence warm (~0.27× real time); 2.1 GB VRAM.
- **IndicF5 (Tamil):** the model is gated on Hugging Face (needs your token). Its licence is MIT on the HF card but there is no LICENSE file in the GitHub repo. Its `f5_tts` package pins transformers<4.50 and numpy≤1.26.4, so it needs a separate venv.

### 3. M4: UI, API, fallback, deploy
- FastAPI backend: 5 endpoints (AGENTS.md §5) with per-stage timings logged to `logs/api_timings.jsonl`. The unstyled Vite + TypeScript page has record, n-best, the corrected sentence with confirm/edit, playback labelled "Synthetic voice", the consent screen, revoke, and a mode indicator.
- **Added after the review:** shared-token auth (`ANKAHI_API_TOKEN`). Requests that arrive through the tunnel are refused when no token is set. Sarvam errors return 502 instead of 500 (tested). The evaluator re-checked with 22 bypass attempts and all were blocked. Residual limits: a static token with no rate limit; `/health`, `/docs` and `/openapi.json` are open. **Always set the token before starting the tunnel.**
- The fallback mode (`ANKAHI_MODE=fallback`, `?mode=fallback`) uses real Sarvam clients for saaras:v4 STT and bulbul:v3 TTS, but **mocks** them until a key exists.
- `docs/deploy.md`: Cloudflare Tunnel + Vercel + CNAME steps. **No DNS or account changes were made.**
- Not done: nobody has clicked through the page in a real browser, and with the desktop off the fallback has no host to run on (see Blocked).

### 4. M5: TORGO + LoRA
- TORGO HF mirror (1.5 GB, academic licence). Baseline over all 8 dysarthric speakers: logs/torgo_baseline.json.
- LoRA (r=32, attention projections, base frozen, SpecAugment, early stopping) on **F03** (female, moderate, 35 min), **M01** (male, severe, 34 min), and **F03_5min** (5 min, mirroring Euphonia's "5 minutes"). Each run took 3–8 min and peaked at 3.4 GB VRAM.
- **Leakage audit (evaluator): none.** No test prompt appears in train or validation, and no recording or mic pair is split across sides. Every test prompt is unseen; the seen bucket has N=0.
- **Deck headline: never-seen prompts, compared with a loop-guarded base** (raw base Whisper loops on short dysarthric words, ~96% of its errors are insertions, which gives an inflated WER of 698% / 2019%):

  | speaker | N | base + loop guard WER | LoRA WER | exact match base → LoRA |
  |---|---:|---:|---:|---|
  | F03 (35 min) | 194 | 61.5% | **22.2%** | 42.8% → 58.8% |
  | M01 (34 min) | 154 | 201.5% | **46.0%** | 13.6% → 37.0% |
  | F03_5min | 194 | 61.5% | **25.3%** | 42.8% → 50.5% |

  Multi-word sentences (the case closest to how people would actually use this), raw base → LoRA: F03 97% → 11% (N=48), M01 209% → 30% (N=20).
- Caveats: 2 speakers only, with train and test from the same sessions (within-session personalisation). The prompts come from a small closed list. There are no confidence intervals. The adapter fallback rule is close to automatic because base validation WER is dominated by loops.

### 5. Repo hygiene
- README (pipeline, quick start, consent, licences), `.env.example` (all variables, no secrets), `docs/results.md` (regenerated with `py -3.11 -m eval.run_all`), and `scripts/charts.py` → `docs/charts/{asr_wer,asr_cer,torgo_lora,voice_similarity,latency}.png`.
- Secret scans are clean. No audio, voices, adapters, model weights or `.env` are tracked.

## Sign-off
See the table at the top of [results.md](results.md) (copied from `docs/reviews/signoff.md`).

## Blocked on you
Full list with effort estimates: [blocked.md](blocked.md). The short version:
1. **Record the clips** (~25 min, close-talk mic as the default input) and decide on the **Tamil wording** (formal written vs spoken).
2. **Your voice reference** (10–30 s + transcript) through the consent screen.
3. **Keys:** `SARVAM_API_KEY`; `HF_TOKEN` + accept the IndicF5 gate.
4. **Decisions:** Sarvam model (`sarvam-m` is gone, `sarvam-105b`?); separate venv for Tamil TTS; consent policy (revoke-all, cloning others' voices); a host for the desktop-off fallback (I recommend a Vercel serverless function); backend hostname; code licence.
5. **Listen check** of the Hindi XTTS samples (`data/tts_samples/`) and a **browser click-through** (`cd web; npm run dev`).
6. **Accounts/DNS** for the live link (`docs/deploy.md`).

## Next steps (my recommendation, in order)
1. **Add a repetition/length guard to base decoding** (`ankahi/asr/nbest.py`: e.g. `max_new_tokens` scaled to audio length + `no_repeat_ngram_size`). This is a real product bug: loops affect the live demo, not just the metrics. Cost: ~1–1.5 h of GPU reruns for the synthetic + TORGO numbers, then re-review. **I held off because it changes numbers the evaluator has already signed off. Say go and I'll do it.**
2. Once your clips exist: run `scripts/asr_benchmark.py` + `eval.run_all` for the real top-1 / oracle / corrected numbers (M1 close-out).
3. Correction guards: a length-ratio check on edit mode (stops sentence deletion) and skipping the LLM when the hypotheses strongly agree (saves hi/ta latency). Tune both on your real clips, not on the synthetic test set.
4. Visual VAD (MediaPipe in the browser): not built yet; `web/src/vad.ts` is a stub. Needed for the "TV in the background" demo moment.
5. M6: demo script, deck content (the charts are ready), final repo cleanup.
