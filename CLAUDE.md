# Ankahi: project memory and handoff guide

> **If you are a new Claude session picking this up:** read this whole file first, then `docs/morning.md` (headline results), `docs/blocked.md` (what waits on the user) and `AGENTS.md` (contracts). Section 9 lists what was in flight at handoff. Don't re-read big logs; the docs summarise them. **Never** print, commit or display secrets, the PIN or tunnel URLs.

## 1. What this is
**Ankahi** ("unspoken"): people whose speech is damaged (dysarthria after stroke/CP/Parkinson's, post-surgery whisper, weak ICU voice) speak Hindi, English or Tamil into a close-talk mic with a webcam on their face. Ankahi works out what they meant and says it clearly **in their own voice** (cloned with consent).

- Hackathon: Scaler x Wispr "India Runs on Voice", Round 2, theme Healthcare access.
- **Deadline: Mon 30 Nov 2026, 11:59 pm IST.** Solo developer (Dhruv, GitHub `Dhruv-mat`), exams from 2 Dec.
- Deliverables: public GitHub repo (no secrets; currently PRIVATE until the user flips it), YouTube demo < 3 min, PDF deck, live link.
- The user works **remotely from a MacBook (Delhi)**; the desktop doing everything is in Bangalore (Windows 11, RTX 4070 Ti Super 16 GB, Ryzen 9 7900X, 32 GB RAM).

## 2. Rules (non-negotiable)
1. **Ask, don't assume.** Batch questions with AskUserQuestion (max 4). Never guess silently on models, datasets, languages, UI, deployment, money, downloads > 20 GB, or anything touching voice cloning/consent.
2. **Push after every completed step** to the PRIVATE repo: `py -3.11 -m uv run python scripts/prepush_check.py && git push origin main`. The gate runs gitleaks + `scripts/check_public.py` + a forbidden-path check. **Never push** `.env`, tokens/PIN, tunnel URLs, the user's recordings (`data/clips`, `data/video`, `data/voice_ref`, `data/personal`, `data/phrasebank`), voices, adapters or model weights. If the gate fails, fix the cause (amend only unpushed commits you made).
3. **Consent**: no cloning without a stored `ConsentRecord`; every voice goes through `ankahi.tts.register_voice`/`speak` (consent re-checked per call). Someone else's voice needs consent from the voice owner or a guardian, clearly labelled. All generated speech is labelled synthetic. Never bypass the consent path, even for public test voices.
4. **Honest numbers**: headline metrics ONLY on real speech (TORGO + the user's recordings). Synthetic data is labelled "synthetic" everywhere. Report N. An independent **evaluator** agent reviews milestones; the agent that built something never grades it.
5. **Sarvam ToS v2.0 §10.5(a)**: no Sarvam output may be used to train/test/tune our models. Sarvam appears only as an informal comparison column with a caveat, and as the cloud fallback. §17.5: Sarvam may train on inputs (privacy note for fallback).
6. **No Anthropic/Claude API anywhere in the product or experiments.** Product LLMs: local Gemma (default), OpenAI luna (cloud retry), Sarvam-105B (fallback).
7. **Budget**: the user is cost-sensitive (API billing with a usage cap; hitting it stops all agents until the cap resets). Subagents use Sonnet (`.claude/agents/*.md` have `model: sonnet`); estimate cost before expensive steps; short replies; don't re-read large files. The user asked to be told when total spend crosses $230 (Claude Code can't see billing; ask them to check the console). Keep ~$15 reserve for deploy/Monday fixes.
8. **UI**: "warm, calm, premium, medical-grade" (espresso dark + warm off-white, frosted cards, pills, WCAG AA, ≥32 px patient sentence, ≥48 px targets, status = icon + words, Noto Devanagari/Tamil, no stock photos/"AI" gimmicks).

## 3. Live system right now
| Piece | Where / how | Notes |
|---|---|---|
| **Frontend (prod)** | https://ankahi.dhruvtoocool.in (Vercel project `ankahi`, account dhruv-mat; also ankahi-ruddy.vercel.app) | Domain nameservers are already Vercel's; no GoDaddy record needed. Deploy: `cd web && npx vercel@latest deploy --prod --yes` (CLI is logged in on the desktop). |
| **Backend** | FastAPI `ankahi.api.main:app` on 127.0.0.1:8000, serves `web/dist` too (`/` app, `/record` recorder) | Started detached by `scripts/serve_remote.ps1` (backend + quick tunnel; PIDs in logs/serve_remote.pids). **Restart only the backend** (keeps the tunnel URL): kill the PID listening on :8000, then `Start-Process py -3.11 -m uv run uvicorn ankahi.api.main:app --host 127.0.0.1 --port 8000` (logs → logs/serve_api.log). Restart after any backend change and tell the user. |
| **Tunnel** | Cloudflare *quick* tunnel (random trycloudflare.com URL in logs/serve_tunnel.log.err) | A named tunnel on api.ankahi.dhruvtoocool.in is NOT possible (DNS is at Vercel, not Cloudflare). If the URL changes: `scripts/set_backend_url.ps1` (updates Vercel `VITE_API_BASE` + redeploys). Never commit/print the URL in docs. |
| **Auth** | PIN = `ANKAHI_API_TOKEN` in `.env` (short PIN, 10-failure lockout per client); the UI asks for it in Settings and opens the PIN field on 401 | Rotate before going public (docs/deploy.md checklist). |
| **Local LLM** | Ollama, `gemma3:12b`, **port 11435** (`OLLAMA_HOST` in .env) | If down, the corrector retries once with OpenAI `gpt-5.6-luna` (text only; `ANKAHI_CLOUD_RETRY=0` disables). |
| **Auto-AVSR worker** | WSL2 Ubuntu-22.04, `~/avsr` (venv, auto_avsr @182b628, weights `vsr_trlrs2lrs3vox2avsp_base.pth`), FastAPI on 127.0.0.1:8020 | Start/stop: `scripts/avsr_worker.ps1 [-Stop]`. Windows client `ankahi/visual/avsr_client.py` (raises AvsrUnavailable). Weights are research-only (disclose). |
| **Vercel fallback** | `web/api/fallback/{utterance,speak,health}.js` (Sarvam STT + bulbul stock TTS), env `SARVAM_API_KEY`, `ANKAHI_API_TOKEN` in Vercel | Used automatically when the desktop is unreachable; labelled "Cloud fallback: stock voice, no cloning". |

## 4. Pipeline (code map)
1. **Capture** (browser): mic with echoCancellation/noiseSuppression/autoGainControl OFF, lossless PCM via AudioWorklet → 16 kHz WAV upload; webcam.
2. **Visual VAD** (browser): `web/src/vad.ts` + `vad-core.ts`: MediaPipe Face Landmarker (self-hosted in `web/public/mediapipe/`), mouth-opening ratio (13↔14 / 78↔308) + lip motion, calibrated, hysteresis; chip "Lips moving/still/No face/Camera off"; gating: no send without ≥0.3 s lip activity, audio trimmed to the lip-active span. Settings toggle "Use lip check".
3. **ASR** `ankahi/asr/`: real n-best via generic `GenerationMixin.generate` (Whisper's own generate returns identical beams). Models: IndicWhisper medium (hi/ta), whisper-large-v3-turbo (en); one model on GPU at a time. **Repetition guard** (duration-aware token cap + loop collapse + LOOP_PENALTY=3.0). Per-user LoRA adapters `data/adapters/<user>/` (`transcribe(user_id=...)`), fallback to base if worse; `ANKAHI_ASR_FORCE_ADAPTERS=1` for eval.
4. **Correction** `ankahi/correct/`: v2 constrained pick-from-n-best + minimal-edit guard (`prompts/correct_v2.md`); backends `ollama` (default), `openai`, `sarvam`; **skip the LLM when the n-best agree** (agreement ≥0.85 and top score ≥ −0.5; ~43 % of real clips); confirm rule = agreement-based (CV catch 60 %, false-flag ~14 %); `LOW_ASR_SCORE=-2.3` always confirms; deterministic personal-vocab snapping; `top_candidates(k=3)` for patient-pick.
5. **TTS** `ankahi/tts/` + `ankahi/consent/`: XTTS v2 (hi/en; Hindi danda stripped; `verify_lang` retries), IndicF5 (ta; and hi when a voice is registered with `engine="indicf5"`) via a worker in `.venv-indicf5`; Whisper language-ID check `ankahi/tts/langcheck.py`; ECAPA similarity; revoke removes ONE voice.
6. **Phrase-bank matching** `ankahi/match/`: WavLM-base-plus layer 9 (DTW + mean-pool) + Auto-AVSR visual features, reliability-weighted fusion (`bank.DEFAULT_PARAMS`); `scripts/match_eval.py` for the real bank.
7. **API** `ankahi/api/`: `/api/v1/{health,utterance,speak,voices,voices/{id}}` + recording endpoints (`record.py`, `record_sessions.py`). `/utterance` returns asr, correction, `candidates`, timings, mode.
8. **Web** `web/` (Vite + vanilla TS): Talk / Voice and consent / Developer view (latency, raw n-best, corrector backend incl. "skip"), Settings (PIN, theme, reduced motion, lip check, developer toggle). `/record`: Evaluation clips, **Personalise** (200 mumbled sentences, ~15-20 min), **Phrase bank** (30 phrases × normal/whisper/mumbled), face/lip framing guide.

## 5. Results so far (details: docs/results.md, docs/morning.md, docs/charts/deck_*.png)
- **User's 60 real clips** (hi/en × normal/whisper/slurred, acted): normal speech near-perfect (hi 4.8 %, en 1.6 % WER); hi slurred ~77 %; best-of-5 helps; corrector (Gemma) closes 43 % of the top-1→oracle gap (best of Gemma / Sarvam-105B 35 % / gpt-5.6-luna 30 % / gpt-6-luna 30 %). Patient-pick top-1 50 %, top-3 53 %.
- **v2 personal adapters LIVE (30 Nov 00:45)** (docs/asr-sweep.md): 5-fold CV, 35 real takes/lang, top-1 / best-of-3 WER: **hi 52.5 → 39.9 % / 43.2 → 38.2 %; en 48.1 → 33.8 % / 37.6 → 26.2 %** (top-1 CIs exclude 0). Recipe: --augment (speed 0.9/1.0/1.1 + noise) + SpecAugment, lr 2e-4, hi init VAANI_HI_XL, 3 seeds exact-averaged (eval/lora_avg.py). Held-out (n=7-8) does not confirm (hi tie, en slightly worse): disclose. Rollback: alias_by_base_model_v1 in data/adapters/dhruv/meta.json.
- **TORGO** (unseen prompts, leakage-audited): base(guarded) → LoRA: F03 29.3 → 22.2 %, M01 98.9 → 46.0 %, F03 5-min 29.3 → 25.3 %.
- **Ablation**: synthetic→real LoRA is WORSE than real-only (F03 p=0.002, M01 bootstrap p=0.016) → keep real-only adapters.
- **Phrase-bank pilot** (existing 60 clips, cross-condition): audio DTW 73 % top-1 / 84 % top-3 (82/92 with 2 enrolment styles). Visual ~chance because **the existing videos crop the mouth** (mouth in frame in 0-9 % of frames); new recordings must keep mouth + chin in frame.
- **Synthetic stress test** (576 clips, labelled synthetic): confirm flag precise (89-100 %) but caught only 2-13 % of wrong outputs (before the agreement-based retune).
- Known limitations: Tamil minimal pairs (எங்கே/இங்கே); letter-level loops ("Sssss…") not collapsed; temperature-0 corrections not perfectly reproducible; Tamil thresholds untuned (no real Tamil clips).

## 6. Data (all gitignored, private)
`data/clips/{lang}/{cond}/NNN.wav` (60 eval takes) + `data/video/...webm` · `data/voice_ref/` (user's 35 s hi + 29 s en samples; NOT yet cloned, user must use the consent screen) · `data/personal/`, `data/phrasebank/` (new sessions; filling as the user records) · `data/torgo/` (HF mirror, academic licence) · `data/synthetic/` (5,920 rows; `lang_ok` column) · `data/vaani/` · `data/visual_feats/` · `data/adapters/` (F03, M01, F03_5min, SYN*, VAANI_HI) · `models/` · `logs/`.
Manifests: `eval/manifest.csv` (60 eval clips), `eval/personal_manifest.csv`, `eval/phrasebank_manifest.csv` (gitignored); `eval/personal_sentences.csv`, `eval/phrase_bank.csv` (committed prompt lists).

## 7. Commands (Windows; `uv` is NOT on PATH → `py -3.11 -m uv ...`; set `PYTHONIOENCODING=utf-8` for Indic output)
```
py -3.11 -m uv sync
py -3.11 -m uv run pytest -q                          # ~170 tests; live-LLM tests need Ollama
py -3.11 -m uv run python -m eval.run_all             # regenerate docs/results.md/json from caches
py -3.11 -m uv run python scripts/deck_charts.py      # slide charts (real data, UI palette)
py -3.11 -m uv run python scripts/match_eval.py       # phrase-bank eval on the new recordings
py -3.11 -m uv run python scripts/prepush_check.py    # ALWAYS before git push
cd web && npm run build && npm test                   # frontend (backend serves web/dist)
powershell -ExecutionPolicy Bypass -File scripts\serve_remote.ps1 [-Stop]
powershell -ExecutionPolicy Bypass -File scripts\avsr_worker.ps1 [-Stop]
powershell -ExecutionPolicy Bypass -File scripts\set_backend_url.ps1
```
Gotchas: Ollama on 11435 not 11434 · torchcodec needed by coqui-tts (codec extra) · Windows symlink errors → HF downloads use copies · WSL paths `/mnt/c/...` · the auto-mode classifier blocks some destructive or oversight-sensitive actions (e.g. bypassing consent, killing the user's live backend against an instruction); respect it and ask the user.

## 8. Agents (`.claude/agents/`, all Sonnet)
researcher · asr-engineer · correction-engineer · voice-engineer · vision-engineer · app-engineer · evaluator (independent, never edits product code). Handoff block format and contracts: `AGENTS.md`. Give agents tight scopes, budgets (tool-call caps) and done-criteria; they don't commit; the orchestrator verifies tests, commits, runs the push gate and restarts the backend.

## 9. In flight at handoff (29 Nov ~17:10 IST) and what's next
**Budget is nearly exhausted (API cap raised a final $50; prefer a subscription session).** Use Sonnet subagents sparingly, one at a time; skip anything expensive.
Done since the last handoff: hallucination guard + biasing + word_conf (144777f); router + v3 prompt (not default) (4fc8a86); recorder (Personalise 150 mumbled, 20 % held out; Phrase bank 30 phrases x 2 takes; "Personalise: Hindi only" option) live at https://ankahi.dhruvtoocool.in/record; user recorded 70 Personalise takes (35 hi / 35 en) + 22 phrases x 2 takes; Auto-AVSR in WSL (70c2abb); phrase-bank matcher (8c55532); Vaani stage-1 VAANI_HI (1293047); personal LoRA v1 live for user "dhruv" (DHRUV_HI_VAANI / DHRUV_EN) and frozen as v1 (eval/model_registry.json, tag models-v1, weights data/adapters_frozen/v1); Hinglish-aware scoring (2d2ed6d; artefact only ~1-3 WER pts); quality bar (1895317: phrase bank fused 77 %/84 % top-1/top-3, visual at chance even with good framing, personal LoRA directional with CIs incl. 0, 0 filler finals, latency OK on idle GPU).
Running / next (in priority order):
1. **5-fold CV harness** `eval/cv_personal.py` (agent was running; if it's missing, build it): fixed sentence-disjoint folds (eval/cv_folds.json), v1-recipe CV scores → eval/model_registry.json versions.v1.scores.cv5; Hindi base comparison IndicWhisper vs large-v3 (+Sarvam reference). ALWAYS ANKAHI_CLOUD_RETRY=0 on user data.
2. **VAANI_HI_XL** training runs detached (`scripts/asr_vaani_xl_run.sh`, 18 h Vaani, 50 % code-mixed; logs/lora_progress.log; resumes from data/adapters/VAANI_HI_XL/ckpt.pt); its report auto-writes into docs/asr-notes.md. Then train a personal adapter on top and replace v1 for Hindi ONLY if it beats v1 on the same 5-fold CV.
3. Hindi corrector Gemma vs Sarvam-105B (Hindi only; ask before making Sarvam default, as it sends Hindi text to Sarvam) + Hinglish-aware prompt + Hindi biasing in Devanagari (cheap if done by hand).
4. DROPPED for budget (deck = future work): personalised lip-reading LoRA, learned gated fusion, visual classifier, multi-seed/averaging, hypothesis ensemble, self-training queue.
5. Deliverables: deck (docs/charts/deck_*.png, docs/morning.md, docs/results.md "Quality bar"), SRAVI comparison only if the citation is verified, demo video, pre-public checklist (docs/deploy.md), flip repo public only when the user says.
Optional user actions: accept IndicVoices on HF (dhruvxxx) for +3 GB Hindi; ~30 more Hindi Personalise sentences (~5 min of Hindi total).

## 10. Decisions log (newest first)
- 29 Nov (evening): full stack approved (Personalise ~15-20 min mumbled + phrase bank 30×3, Vaani stage-1, lower-encoder personal LoRA, hallucination guard, biasing, Auto-AVSR in WSL2 as the primary camera path, phrase-bank fusion, confidence-aware correction, router). Fall back to lip-landmark DTW only if Auto-AVSR is impossible after a serious attempt (it worked).
- 29 Nov: Vercel frontend at ankahi.dhruvtoocool.in (DNS already at Vercel); backend via quick tunnel; real MediaPipe lip VAD; skip-LLM + agreement-based confirm; Sarvam fallback LLM sarvam-105b; revoke-one-voice + owner/guardian consent; Vercel serverless fallback; IndicF5 venv; Gemma stays default (won the comparison), OpenAI luna = cloud retry.
- 29 Nov: Sarvam ToS → synthetic TTS = Indic Parler/IndicF5/parler-mini (not Bulbul); Sarvam STT only as a caveated comparison.
- 29 Nov: synthetic dataset + stage-1→stage-2 ablation (result: synthetic hurts → real-only adapters).
- 29 Nov: PIN instead of long token + lockout; MIT licence; Tamil eval recordings skipped (Tamil = TTS demo only).
- 28 Nov: recording via /record + tunnel (user remote).
- 27 Nov: scope, Gemma-3-12B local, uv + Python 3.11, Vite + vanilla TS, 7-agent hierarchy, demo voice = user's own.
