# Ankahi: project memory

**Ankahi** ("unspoken"). People whose speech is damaged (dysarthria after stroke/CP/Parkinson's, whispering after throat surgery, weak voice in ICU) speak Hindi, English or Tamil into a close-talk mic, with a webcam on their face. Ankahi works out what they meant and says it clearly **in their own voice**, cloned with consent from an old recording.

Built for the Scaler x Wispr "India Runs on Voice" hackathon, Round 2, theme: Healthcare access.
**Deadline: 30 Nov 2026, 11:59 pm IST. Solo developer, exams from 2 Dec. Scope ruthlessly.**
Deliverables: public GitHub repo (no secrets), YouTube demo under 3 min, PDF deck, optional live link.

## Current phase
**Autonomous run finished (28 Nov).** M2–M5 built and signed off with caveats; M1 real-clip eval waits on the user's recordings. See docs/status.md and docs/blocked.md.

| Milestone | Scope | Status |
|---|---|---|
| M0 | Research, agents, CLAUDE.md/AGENTS.md | done |
| M1 | n-best on the user's simulated clips: top-1 vs oracle WER/CER | code done; real clips pending |
| M2 | LLM correction (Gemma-3-12B local) | done (synthetic eval) |
| M3 | Voice cloning + consent (XTTS v2 hi/en, IndicF5 ta) | hi/en done; ta blocked (HF gate) |
| M4 | Basic web UI + Cloudflare Tunnel + Sarvam fallback | local done; deploy + real fallback pending |
| M5 | LoRA "lite": a few TORGO speakers, only if time on day 3 | done (F03, M01, F03_5min; audited) |
| M6 | Demo script, deck content, repo cleanup | todo |

Stop after each milestone, show results, ask questions.

## Rules
1. **Ask, don't assume.** Before each phase, batch open questions to the user with AskUserQuestion (max 4 per round). Never guess silently on models, datasets, languages, UI, deployment, anything that costs money, any download > 5 GB, or anything touching voice cloning/consent. If something is ambiguous mid-phase, stop and ask.
2. **Tokens/context.** Subagents return the handoff block from AGENTS.md (paths + short bullets), never raw logs or whole files. Long output goes to `docs/` or `logs/`. Don't re-read large files already summarised.
3. **Consent.** No voice cloning without a stored `ConsentRecord`. All generated speech is labelled synthetic. Reference voices never leave the machine and are never committed.
4. **Secrets** only in `.env` (gitignored); `.env.example` is committed. `data/`, `logs/*.log`, model weights and adapters are gitignored.
5. **UI is deliberately basic** until the user supplies Pinterest references for a design phase. No styling work.
6. **Honest numbers.** Simulated clips are labelled as simulated. Sample sizes are always reported.
7. **Headline metrics ONLY on real speech** (TORGO + the user's recordings). Synthetic data (`data/synthetic/`, Indic Parler-TTS + simulated damage) is for stress tests, LoRA stage-1 pre-training and Tamil coverage only, and is labelled "synthetic" in every results table. Synthetic-vs-real LoRA is reported as an ablation evaluated on real test data.

## Pipeline and stack
1. **Capture:** close mic at 16 kHz mono, webcam at 30 fps.
2. **Visual VAD:** MediaPipe Face Landmarker (Tasks API) in the browser via `@mediapipe/tasks-vision`, using mouth aspect ratio + lip-motion energy. Audio is only sent while the user's lips move. A Python copy exists for eval.
3. **ASR:** Whisper n-best (5-8 hypotheses + scores). **Gotcha:** `WhisperForConditionalGeneration.generate` returns identical copies for `num_return_sequences>1`, so call the generic `GenerationMixin.generate` with explicit decoder prompt ids; clips must be ≤ 30 s. Models: IndicWhisper (whisper-medium fine-tune, AI4Bharat Vistaar) for hi/ta, whisper-large-v3-turbo for en (pending M1 benchmark vs large-v3). WER + CER.
4. **Personalisation (stretch):** PEFT LoRA on attention projections, one adapter per user, base frozen, fall back to base if the adapter is worse.
5. **Correction:** Ollama + **Gemma-3-12B Q4** (local). The prompt carries the n-best + scores, language, last turns and personal vocab, and returns JSON `{sentence, confidence}`. Modes: select (MONA LISA/LISA-style) or minimal edit (HyPoradise-style). Low confidence -> the UI asks the user to confirm.
6. **Voice:** XTTS v2 (`coqui-tts`, idiap fork) for hi/en; AI4Bharat **IndicF5** for ta. Consent screen first. Similarity measured with SpeechBrain ECAPA cosine (Resemblyzer as fallback). XTTS-v2 weights are CPML (non-commercial); disclose this in the deck.
7. **Latency budget:** under 3 s end to end on the desktop; per-stage timings logged.

**Backend:** Python 3.11, uv, PyTorch CUDA, FastAPI. Runs on the desktop (Windows 11, RTX 4070 Ti Super 16 GB, Ryzen 9 7900X, 32 GB RAM).
**Frontend:** Vite + vanilla TypeScript single-page PWA on Vercel at **ankahi.dhruvtoocool.in**; backend exposed via Cloudflare Tunnel.
**Fallback (desktop off):** Sarvam STT (saaras:v4) -> sarvam-m correction -> Sarvam TTS (bulbul:v3) stock voice. No cloning.

**VRAM plan (decided):** per-language lazy loading. Gemma-3-12B stays resident; only the session language's ASR + TTS are on the GPU (~13-14 GB peak). Switching language reloads them (~5-10 s).

## Budget rules (from 29 Nov, ~$50 left)
- Subagents on Sonnet (haiku for trivial checks); only the orchestrator on Opus. ONE subagent at a time. Max one retry; on a 2nd failure, log in docs/blocked.md and move on.
- Don't re-read large files/logs; use the docs/ summaries. Short replies. Estimate cost before anything expensive.
- Never use the Anthropic/Claude API in the product or experiments.

## User decisions log
- 29 Nov: **Sarvam ToS v2.0 §10.5(a)** forbids using any Sarvam output to develop/train/test/fine-tune ML without written permission, so **no Sarvam output may be used as training or eval data**. Synthetic TTS = **Indic Parler-TTS** (Apache-2.0) instead of Bulbul. Sarvam STT stays only as an informal comparison column with a caveat footnote; never used to train/tune/select our models. §17.5: Sarvam may train on inputs/outputs, so this is a privacy note for cloud fallback.
- 29 Nov: Synthetic damaged-speech dataset approved: ~1,500 sentences hi/en/ta, several Bulbul voices, whisper/slurred/noisy-ward at varied severity, in data/synthetic/. Uses: M2 stress test, stage-1 LoRA (synthetic) → stage-2 (real), Tamil coverage. Rule 7 added.
- 29 Nov (Sun, later): Sarvam fallback LLM = sarvam-105b. Latency: skip the LLM when the n-best strongly agree; fewer beams only if hi/ta still >3 s on real 3-6 s clips. Keep Gemma 12B. Confirmation: light tuning on real clips with n-best agreement as the main signal (Tamil minimal pairs = known limitation). IndicF5 Tamil worker in a separate venv: done. Consent: revoke removes ONE voice; cloning someone else's voice only with a consent record from the owner or a guardian, clearly labelled; the demo uses the user's own voice. Fallback = Vercel serverless function in web/api/ calling Sarvam directly (key in Vercel env). Hostname api.ankahi.<domain> (domain confirmed at login). Real MediaPipe lip VAD wanted (cost estimate first). Amber glow only if budget remains.
- 29 Nov (Sun): priorities = (1) corrector comparison on real clips: Gemma 12B vs a cheap OpenAI model vs Sarvam-105B, best becomes default, Gemma = offline fallback; (2) patient-pick mode (top-3 candidates); (3) real-data charts in the UI palette; (4) UI redesign: warm/calm/premium, medical-grade; (5) deploy after the user's logins.
- 29 Nov: Access code replaced by a short PIN (in .env only, never committed) + brute-force lockout, at the user's request.
- 29 Nov: Keys (SARVAM_API_KEY, HF_TOKEN) to be added by the user; then test IndicF5 in its own venv. **Tamil eval recordings skipped**: record hi + en only; Tamil = stretch (cloning/TTS demo only, if IndicF5 works). MCP (Vercel, Cloudflare) set up on the morning of 29 Nov with the user's logins, not before. No Supabase. Before going public / recording the demo: rotate ANKAHI_API_TOKEN; no token or tunnel URL committed or shown in the UI (scripts/check_public.py).
- 28 Nov: MIT licence. Recording mode via /record page + Cloudflare quick tunnel (user records remotely from a MacBook). IndicF5 test approved once HF_TOKEN works.
- 27 Nov: scope M1-M4 + M6, M5 lite. Local LLM Gemma-3-12B (Ollama). Fallback LLM sarvam-m. Test data: user records simulated whispered/slurred clips (labelled simulated). Demo voice = user's own. 7-agent hierarchy (user's original). uv + Python 3.11. Vite + vanilla TS. Domain ankahi.dhruvtoocool.in.

## Layout
```
ankahi/            python package: types.py, config.py, timing.py, vad/, asr/, correct/, tts/, consent/, api/, fallback/
web/               single-page PWA frontend
eval/              manifest.csv, metrics, run_all.py
scripts/           data prep, training, benchmarks
prompts/           LLM prompt templates
docs/              research.md, research/, results.md, reviews/, charts/
data/  logs/       gitignored
.claude/agents/    subagent definitions (see AGENTS.md)
```

## Commands
```
uv sync                                   # install
uv run uvicorn ankahi.api.main:app --port 8000
uv run pytest
uv run python -m eval.run_all             # regenerates docs/results.md + charts
ollama run gemma3:12b                     # local LLM (this machine: OLLAMA_HOST=0.0.0.0:11435)
uv run python scripts/charts.py           # deck PNGs from docs/results.json
```
On this machine uv isn't on PATH: use `py -3.11 -m uv ...`.
