# Ankahi architecture

One request = one utterance. The browser records it, the desktop backend (FastAPI, RTX GPU) turns it into the sentence
the speaker meant, the speaker confirms or picks, and the backend says it in their consented, cloned voice.

```
 Browser (Vite + TS PWA)                         Backend (FastAPI, ankahi/api)                       Workers
 ───────────────────────                         ─────────────────────────────                       ───────
 mic: raw PCM via AudioWorklet (no AEC/NS/AGC)
 webcam → MediaPipe Face Landmarker (lip VAD)
   gate: ≥0.3 s lip activity, trim to lip span
        │ 16 kHz WAV + lang (+ user id on the desktop)
        ▼
 POST /api/v1/utterance ───────────────────────► 1 ASR n-best (ankahi/asr)
                                                   IndicWhisper-medium (hi/ta) | whisper-large-v3-turbo (en)
                                                   + per-user LoRA (alias data/adapters/<user>/meta.json)
                                                   + guards: VAD trim, repetition/length, hallucination
                                                     (compression ratio, logprob, no-speech) → "Didn't catch that"
                                                   + contextual biasing (user vocab; Devanagari for hi)
                                                 2 router (ankahi/router.py): asr | phrasebank+correct | correct
                                                 3 phrase-bank match (ankahi/match): WavLM DTW  ◄──── Auto-AVSR visual
                                                   + visual features, reliability-weighted fusion      features (WSL2 :8020)
                                                 4 correction (ankahi/correct): pick-from-n-best or
                                                   minimal edit; skipped when the n-best agree
                                                   Gemma-3-12B local (Ollama :11435) → OpenAI retry
                                                   (text only, optional) → Sarvam-105B fallback
                                                   confirm flag (agreement + low ASR score)
        ◄──── sentence, top-3 candidates, confirm?, timings
 patient picks / edits (≥48 px targets)
 POST /api/v1/speak ───────────────────────────► 5 TTS (ankahi/tts) after a consent re-check
                                                   (ankahi/consent: ConsentRecord per voice, revocable)
                                                   XTTS v2 (hi/en) | IndicF5 (ta, worker in .venv-indicf5)
                                                   language-ID check, "synthetic" label in audio metadata
        ◄──── WAV (labelled synthetic)
```

## Where things run
| Piece | Where | Fallback when it is unavailable |
|---|---|---|
| Frontend | Vercel (`web/`), also served by the backend from `web/dist` | n/a |
| Backend + GPU models | Windows desktop, reached through a Cloudflare quick tunnel; public "try mode": per-IP rate limit, 15 s clips, audio processed in memory only, no voice cloning or enrolment for visitors (desktop-only admin) | Vercel serverless `web/api/fallback/*`: Sarvam STT + stock TTS, clearly labelled "no cloning"; off by default for public traffic (paid API), enabled with `ANKAHI_PUBLIC_FALLBACK=1` |
| Correction LLM | local Gemma via Ollama | OpenAI retry (text only, `ANKAHI_CLOUD_RETRY=0` disables) → Sarvam-105B → top-1 hypothesis |
| Lip-reading features | Auto-AVSR worker in WSL2 | phrase-bank matching uses audio only |
| Docker (`docker compose up`) | CPU, no weights, no keys | starts in fallback mode with mocked services and a "Key not set" banner |

## Personalisation (live model v2)
Per user and language, a LoRA adapter on the **lower encoder** (decoder frozen), trained on ~5 min of their own
recordings with speed perturbation (0.9/1.0/1.1), light noise and SpecAugment; three seeds are trained and their LoRA
deltas averaged exactly (`eval/lora_avg.py`). Hindi starts from a Vaani stage-1 adapter (18 h, 50 % code-mixed).
The adapter is used only if it beat the base model on the user's own validation carve-out. Every candidate model is
scored with the same sentence-disjoint 5-fold CV (`eval/cv_personal.py`, `eval/cv_folds.json`) and recorded in
`eval/model_registry.json`; frozen versions are git-tagged (`models-v1`, `models-v2`).

## Data and privacy boundaries
- User recordings, voices, adapters and weights stay on the desktop (`data/`, gitignored; a pre-push gate blocks them).
- Cloud calls carry text only (correction retry/fallback) unless the desktop is offline (cloud fallback sends audio to Sarvam, which the UI says).
- No Sarvam output is used to train or tune any model (Sarvam ToS §10.5(a)).

## Code map
`ankahi/asr` ASR, guards, adapters, metrics · `ankahi/correct` LLM correction + prompts · `ankahi/match` phrase bank ·
`ankahi/tts`, `ankahi/consent` voice + consent · `ankahi/api` FastAPI · `web/` PWA + Vercel fallback functions ·
`eval/` CV harness, sweeps, TORGO evaluations · `scripts/` training, recording, deploy · `docs/` results and notes.
