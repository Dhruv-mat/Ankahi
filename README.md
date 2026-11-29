# Ankahi (अनकही, "unspoken")

**Ankahi gives people with damaged speech their own voice back.**
People with dysarthria after a stroke, cerebral palsy or Parkinson's, whispering after throat surgery, or a weak voice in the ICU speak in Hindi, English or Tamil. Ankahi works out what they meant and says it clearly **in their own voice**, cloned with consent from an old recording.

Built for the Scaler x Wispr **"India Runs on Voice"** hackathon, Round 2, theme: *Healthcare access*.

> Status: hackathon prototype. Not a medical device. See [docs/status.md](docs/status.md) for what works today and [docs/results.md](docs/results.md) for measured numbers.

## How it works

```
 close-talk mic (16 kHz) ─┐
                          ├─► visual VAD ─► ASR n-best ─► LLM correction ─► confirm? ─► cloned-voice TTS
 webcam (30 fps) ─────────┘   (lips moving?)  (5 hypotheses   (pick or minimally   (if low      (synthetic,
                              MediaPipe       + scores)        edit one sentence)   confidence)  labelled)
```

| Stage | Choice | Why |
|---|---|---|
| Visual VAD | MediaPipe Face Landmarker (in browser): mouth aspect ratio + lip motion | Only transcribe when *this* person's lips move; ignores a TV in the background |
| ASR | IndicWhisper (AI4Bharat Vistaar) for hi/ta, whisper-large-v3-turbo for en | Strongest open hi/ta models; real n-best via beam search |
| Correction | Gemma-3-12B (local, Ollama); sarvam-m in cloud fallback | Picks among hypotheses (MONA LISA's LISA) or makes a minimal edit (HyPoradise) |
| Voice | XTTS v2 (hi/en), IndicF5 (ta) | Zero-shot cloning from a 10–30 s reference |
| Personalisation | PEFT LoRA adapter per user on Whisper | Google Project Euphonia showed minutes of one speaker's data give large gains |

Research verification for every paper and repo used: [docs/research.md](docs/research.md).

## Run with Docker (one command, no keys needed)

```bash
docker compose up --build        # then open http://localhost:3000
```

This starts the full web app (Talk screen at `/`, recorder at `/record`) on port 3000. It needs no `.env` file and no secret keys. Without keys the container runs in **fallback mode**: speech recognition, correction and stock-voice TTS return clearly labelled placeholders, and the app shows a "Key not set" banner. To enable real cloud speech (Sarvam STT + stock TTS), copy `.env.example` to `.env`, set `SARVAM_API_KEY`, and restart. The image is CPU-only and does not include model weights, so the GPU models (IndicWhisper, Gemma, XTTS voice cloning, personal adapters) need the full setup below.

## Quick start (Windows, NVIDIA GPU)

```powershell
py -3.11 -m pip install uv
py -3.11 -m uv sync                        # Python 3.11 venv, PyTorch CUDA 12.8
copy .env.example .env                     # fill in keys (optional, see below)
ollama pull gemma3:12b                     # local correction LLM (~8 GB)
py -3.11 -m uv run uvicorn ankahi.api.main:app --port 8000
cd web; npm install; npm run dev           # http://localhost:5173
```

Tests: `py -3.11 -m uv run pytest`. Evaluation: `py -3.11 -m uv run python -m eval.run_all`, then `py -3.11 -m uv run python scripts/charts.py`.

| Key in `.env` | Needed for |
|---|---|
| `SARVAM_API_KEY` | cloud fallback mode (otherwise mocked) |
| `HF_TOKEN` | IndicF5 Tamil voice (gated model) |

## Consent and safety

- No voice is cloned without a stored consent record from the voice owner. Consent can be revoked, which deletes the reference audio and embeddings.
- All generated speech is labelled **synthetic**, both in the UI and in the audio metadata.
- Reference voices stay on the local machine and are never sent to third-party APIs or committed.
- When correction confidence is low, Ankahi asks the user to confirm before speaking on their behalf.

## Licences

Ankahi code: [MIT](LICENSE). Third-party models keep their own licences:
- **XTTS v2 weights: Coqui Public Model License, non-commercial only (outputs included).** Fine for this demo; a commercial version would need another TTS.
- IndicWhisper: MIT. IndicF5: MIT per its model card. Whisper: MIT. Gemma 3: Gemma Terms of Use.
- TORGO: academic / non-profit research use. FLEURS: CC-BY-4.0. LJSpeech: public domain.

## Repo map

```
ankahi/     python package: asr/, correct/, tts/, consent/, api/, fallback/, types.py
web/        single-page PWA (Vite + TypeScript, deliberately unstyled)
eval/       evaluation harness and prompt sheet
scripts/    recording, benchmarks, training, charts
docs/       research, results, deploy steps, status
```

Built with Claude Code using an orchestrator plus specialist subagents ([AGENTS.md](AGENTS.md)).
