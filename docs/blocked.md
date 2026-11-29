# Blocked on Dhruv

Things only you can do. Updated 29 Nov 2026 (Sunday). Done items removed. Decisions made on 29 Nov are logged in CLAUDE.md.

| # | What I need | Unblocks | Effort |
|---|---|---|---|
| 1 | **Vercel + Cloudflare logins** (and confirm the domain for `api.ankahi.<domain>`) | Live link, named tunnel, Vercel fallback function deploy, MCP servers | ~20 min |
| 2 | **Your voice via the consent screen**: open the app → Voice and consent → register your reference (your 35 s Hindi / 29 s English samples are recorded) | Demo in your own voice | 5 min |
| 3 | **Indic Parler-TTS gate** for the HF account `dhruvxxx` (still 403) | Optional; the synthetic set already uses IndicF5 / parler-mini | 2 min |
| 4 | **Go / no-go on real lip detection** (MediaPipe in the browser, est. $4–6) | "Only listens when your lips move" demo claim | decision |
| 5 | **Listen check** after the TTS language fix (data/tts_samples/; Tamil samples need a Tamil speaker) | Quoting voice quality | 5 min |
| 6 | **Click-through test** of the redesigned app at the tunnel link (record → candidates → sentence → voice; consent/clone flow) | Confidence before the demo | 10 min |

## Known limitations (not blockers)
- Tamil minimal pairs (e.g. எங்கே/இங்கே) can differ by one letter and slip past the confirm check.
- Letter-level loops ("Sssss…") are not collapsed by the repetition guard.
- Corrections at temperature 0 are not perfectly reproducible (1–2 clips differ between runs).
