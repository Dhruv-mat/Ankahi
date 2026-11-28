# Blocked on Dhruv

Things only you can do. Each item says what it unblocks. Updated during the autonomous run on 27 Nov 2026.

| # | What I need | Unblocks | Effort for you |
|---|---|---|---|
| 1 | **Record the M1 clips**: `py -3.11 -m uv run python scripts/record_clips.py` with the close-talk mic as the Windows default input (the default is currently the built-in Realtek mic) | Real top-1 / oracle / corrected numbers replacing the synthetic ones | ~25 min |
| 2 | **Tamil prompt wording**: formal written Tamil (current) or the spoken forms you'd actually say? | Correct Tamil reference texts before recording | 2 min |
| 3 | **Your voice reference**: a clean 10–30 s recording of you plus its transcript, and your consent via the consent screen | Cloning in your own voice (M3 is tested only with public voices) | 5 min |
| 4 | **Sarvam API key** in `.env` as `SARVAM_API_KEY` (dashboard.sarvam.ai, ₹100 free credit) | Real cloud fallback; currently mocked | 5 min |
| 5 | **Hugging Face token + IndicF5 gate**: accept the terms at huggingface.co/ai4bharat/IndicF5, then add `HF_TOKEN` to `.env` | Tamil voice cloning | 5 min |
| 6 | **Cloudflare + Vercel accounts / DNS** for ankahi.dhruvtoocool.in: follow `docs/deploy.md` | Live link | 20 min |
| 7 | **Code licence** for the public repo (e.g. MIT or Apache-2.0); README currently says "to be chosen" | LICENSE file | 1 min |

`.env` does not exist yet. Copy `.env.example` to `.env` and fill it in.

## Decisions waiting for you (raised by agents)
- **Sarvam fallback LLM**: `sarvam-m` no longer appears in Sarvam's docs; they now list `sarvam-105b`. Use that? (The model name is configurable; the mock is used until a key exists.)
- **hi/ta latency**: IndicWhisper ASR (~2.8–3.5 s on 10–14 s clips) + Gemma correction (~1.05 s p50) is over the 3 s budget. Options: (a) skip the LLM when hypotheses strongly agree, (b) switch to gemma3:4b, (c) fewer beams for hi/ta. I haven't changed anything; your real short clips (3–6 s) may already fit.
- **Correction confidence** is weights I set by hand. The LLM's own confidence is almost always ~0.95, and one-letter meaning changes (Tamil எங்கே/இங்கே) can slip past confirmation. Tune on your real clips.
- **Tamil voice (IndicF5)**: besides the HF gate + token, IndicF5's `f5_tts` package pins transformers<4.50 and numpy<=1.26.4, which clashes with our stack. It would need a **separate venv** for a Tamil TTS worker. Approve that?
- **Consent policy**: (a) Revoking currently deletes *all* of a user's voices, not just one. OK? (b) Cloning someone else's voice (e.g. a family member's old recording, speaker_is_user=False) is allowed if a consent record exists. Keep that for real users (it fits the "old recording" story but needs the voice owner's or guardian's consent), or restrict cloning to your own voice?
- **Listen check**: Hindi XTTS outputs of 3.7–6.7 s for short sentences may contain garbled sections. Please listen to `data/tts_samples/` before we quote quality.
- **Fallback when the desktop is off**: the fallback currently runs inside the desktop backend, so with the desktop off there's nothing to reach. My recommendation: a small **Vercel serverless function** in `web/api/` that calls Sarvam STT, the Sarvam LLM and Sarvam TTS directly. It needs no torch and no extra host, and the key lives in Vercel env vars. Alternatives: a small VM, Render or Fly. Your call on the host.
- **Backend hostname**: docs/deploy.md assumes `api.ankahi.dhruvtoocool.in` for the Cloudflare Tunnel. OK?
- **Browser check**: the page builds, and the API passes end-to-end tests with real GPU + Gemma, but nobody has clicked through record → playback in a real browser yet. 2 minutes once you're back: `cd web; npm run dev`.
