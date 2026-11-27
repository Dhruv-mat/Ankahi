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
