# Ankahi (अनकही, "unspoken")

**Ankahi helps people whose speech is damaged be understood, and speaks for them in their own voice.**
People with dysarthria after a stroke, cerebral palsy or Parkinson's, a whisper after throat surgery, or a weak voice
in the ICU speak Hindi, English or Tamil into a close-talk mic with a webcam on their face. Ankahi works out what
they meant, shows its best guess and two alternatives to pick from, and says the chosen sentence clearly in their own
voice (cloned only with recorded consent; every output is labelled synthetic).

Scaler x Wispr **"India Runs on Voice"**, Round 2, theme *Healthcare access*. Hackathon prototype, not a medical device.

## Run it (one command, no keys)

```bash
docker compose up --build        # then open http://localhost:3000
```

The container starts the full web app (Talk screen at `/`, recorder at `/record`) on port 3000 with **no `.env` and no
secret keys**. Without keys it runs in fallback mode: recognition, correction and stock-voice speech return clearly
labelled placeholders and a "Key not set" banner explains why. Add `SARVAM_API_KEY` to `.env` (copy `.env.example`) for
real cloud speech. The image is CPU-only and ships no model weights; the GPU pipeline below runs on the desktop
(live demo: https://ankahi.dhruvtoocool.in, open to try: no sign-in or PIN).

**Demo video:** <!-- YOUTUBE_LINK --> (link added at submission)

**Trying the live demo:** visitors get *try mode*: speech recognition, LLM correction, the top-3 pick and speech output in
a public sample voice. Audio is processed in memory and never stored; requests are rate-limited and clips capped at 15 s.
Own-voice cloning is available after consented enrolment, which only the voice owner can do on the Ankahi desktop.

## Results (real speech only)

All numbers are word error rate (WER, lower is better) on real recordings; synthetic data is never in a headline.
"Best-of-3" = the right sentence is among the three options the patient can tap.

**1. The user's own mumbled speech** (one speaker, acted mumbling, 35 takes per language, sentence-disjoint 5-fold CV):

| | base model | personal v1 | **personal v2 (live)** | v2 best-of-3 | honest (nested-CV) estimate of v2 |
|---|---|---|---|---|---|
| Hindi | 55.2 % | 52.5 % | **39.9 %** | 38.2 % | 44.8 % |
| English | 58.1 % | 48.1 % | **33.8 %** | 26.2 % | 33.8 % |

v2 = ~5 min of the user's speech, LoRA on the lower encoder, speed/noise augmentation, 3 seeds averaged
([docs/asr-sweep.md](docs/asr-sweep.md)). The v2 settings were chosen on the same CV; the nested estimate re-does the
choice without seeing the scored fold ([docs/honest-check.md](docs/honest-check.md)).

**2. Real dysarthric speakers (TORGO), same recipe, ~5 min of each speaker, test prompts never seen in training**
([docs/torgo-v2.md](docs/torgo-v2.md)):

| speaker | severity | base Whisper | **Ankahi v2** | v2 best-of-3 |
|---|---|---|---|---|
| F04 | mild | 12.9 % | **10.5 %** | 5.1 % |
| M03 | mild | 3.6 % | **3.0 %** | 0.3 % |
| F03 | moderate | 28.2 % | **21.6 %** | 15.6 % |
| M05 | moderate-severe | 60.8 % | **30.1 %** | 21.3 % |
| F01 | severe | 63.4 % | **36.6 %** | 31.2 % |
| M01 | severe | 109.9 % | **51.8 %** | 43.4 % |
| M02 | severe | 65.5 % | **35.4 %** | 30.4 % |
| M04 | severe | 92.4 % | **45.6 %** | 38.5 % |

Lower WER than the base model for all 8 speakers; the 95 % CI of the gain excludes zero for the 6 moderate-to-severe speakers (the 2 mild speakers were already close to the base). The more severe the dysarthria, the larger the gain. Base WER can exceed 100 % because the base model inserts words that were never said.

![TORGO per speaker](docs/charts/deck_torgo_v2.png)

**3. Clear speech stays clear:** the user's normal-speech clips: Hindi 4.8 %, English 1.6 % WER.

What did not help (measured, kept out of the product): synthetic dysarthric speech before real data (worse, p=0.002),
a TORGO "impaired speech" stage-1 under the personal adapter (+3 to +4 points worse on the user's CV,
[docs/stack-v3.md](docs/stack-v3.md)), a Hinglish-specific correction prompt, lip-reading features on this user's
phrase bank (at chance). One-page summary: [RESULTS.md](RESULTS.md); full history: [docs/results.md](docs/results.md).

## How it works

```
 mic (raw 16 kHz) ─┐
                   ├─► lip-activity gate ─► ASR 5-best ─► LLM pick/minimal edit ─► top-3 to tap ─► consented cloned voice
 webcam ───────────┘   (MediaPipe)          (+ personal   (local Gemma; skipped     (confirm if       (XTTS v2 / IndicF5,
                                             LoRA, guards)  when guesses agree)      unsure)           labelled synthetic)
```

Details, fallbacks and data boundaries: [ARCHITECTURE.md](ARCHITECTURE.md).

| Stage | Choice | Why |
|---|---|---|
| Lip gate | MediaPipe Face Landmarker in the browser | only transcribe when *this* person's lips move |
| ASR | IndicWhisper-medium (hi/ta), whisper-large-v3-turbo (en), 5-best | strongest open Hindi model in our comparison on the user's data |
| Personalisation | per-user LoRA, lower encoder, ~5 min of speech | Project Euphonia-style; v2 recipe above |
| Correction | Gemma-3-12B local; OpenAI retry; Sarvam-105B fallback | picks among hypotheses or makes a minimal edit; Hindi 44.4 → 40.4 % on 65 clips |
| Phrase bank | WavLM DTW (+ Auto-AVSR visual features) | 30 personal phrases: 77 % top-1, 84 % top-3 |
| Voice | XTTS v2 (hi/en), IndicF5 (ta) | zero-shot cloning from a short consented reference |

## Who it is for, and what it depends on
For patients who cannot be understood (dysarthria, post-surgery whisper, ICU weakness) and their caregivers, starting
with Hindi and English speakers in India. Everything core runs locally on one GPU desktop (no per-use cost); cloud
services are optional fallbacks (OpenAI text retry, Sarvam STT/TTS/LLM when the desktop is offline). If a cloud
service gets costly or disappears, the local path keeps working; if the desktop is offline, the cloud fallback says so.

## Consent and safety
- No voice is cloned without a stored consent record from the voice owner (or a guardian, labelled). Consent is
  re-checked on every request and can be revoked, which deletes that voice.
- All generated speech is labelled **synthetic** in the UI and in the audio metadata.
- Recordings, voices and adapters stay on the desktop and are never committed (pre-push gate).
- Low-confidence results ask the patient to confirm or pick before anything is spoken.

## Licences
Ankahi code: [MIT](LICENSE). Third-party models and data keep their own licences: **XTTS v2 = Coqui Public Model
License (non-commercial)**; Auto-AVSR weights = research only; TORGO = academic / non-profit use (Rudzicz et al. 2012);
Vaani = CC-BY-4.0; IndicWhisper, IndicF5, Whisper = MIT; Gemma 3 = Gemma Terms of Use; FLEURS = CC-BY-4.0.

## Full setup (Windows, NVIDIA GPU)

```powershell
py -3.11 -m pip install uv
py -3.11 -m uv sync                        # Python 3.11 venv, PyTorch CUDA
copy .env.example .env                     # optional keys
ollama pull gemma3:12b                     # local correction LLM (OLLAMA_HOST in .env)
py -3.11 -m uv run uvicorn ankahi.api.main:app --port 8000
cd web; npm install; npm run build         # the backend serves web/dist at http://localhost:8000
```
Tests: `py -3.11 -m uv run pytest -q` and `cd web && npm test`. Evaluation harnesses live in `eval/`.

## Repo map
```
ankahi/   asr/ (n-best, guards, adapters) correct/ match/ tts/ consent/ api/ fallback/
web/      Vite + TypeScript PWA, Vercel fallback functions (web/api/fallback)
eval/     5-fold CV, sweeps, TORGO evaluations, model registry
scripts/  training, recording, deploy, demo recording
docs/     results, notes, deploy and pre-public checklist
```
Built with Claude Code (orchestrator + specialist subagents, [AGENTS.md](AGENTS.md)).
