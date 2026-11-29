# Router notes (30 Nov): tiered answering

Code: `ankahi/router.py` (`route(...) -> RouteResult`), stage wrappers `ankahi/api/stages.py` (`should_skip`, `phrase_match`),
wired into `POST /api/v1/utterance` (local mode). Tests: `tests/test_router.py`.

## Decision table

| ASR result | Phrase bank (enrolled, top-1 clears threshold) | Tier | Sentence | needs_confirm |
|---|---|---|---|---|
| confident: `reliable`, n-best agree (CER agreement >= 0.85), top-1 score >= -0.5 (so no low-ASR flag), not a filler | not consulted | `asr` | corrector skip path (top-1, vocab snap, no LLM) | per the skip rule |
| not confident, text present | yes | `phrasebank+correct` | bank phrase if the corrector is unsure; corrector's if it is confident; bank spelling if both agree | true, except when bank and corrector agree on a reliable ASR |
| not confident, text present | no / no bank | `correct` | Gemma output | per the corrector |
| no speech / unreliable-empty (not pure VAD silence) | yes | `phrasebank+correct` | bank phrase | true |
| no speech | no / no bank | `none` | "" ("Didn't catch that") | true |

Pure VAD silence (`reject_reason == "vad"`) never goes to the bank. Top-3 candidates (deduplicated on normalised text) are always
returned for the patient-pick UI; in the bank tiers the lists are merged round-robin with the chosen sentence first.

## Thresholds (all in `ankahi/router.py`)

- `MATCH_MIN_Z = 2.0` (env `ANKAHI_MATCH_MIN_Z`): top-1 fused z-score. `MATCH_MIN_MARGIN = 0.3` over the runner-up. `MIN_BANK_PHRASES = 6`
  (the maximum z of an n-phrase bank is (n-1)/sqrt(n), so smaller banks could never clear 2.0).
- **Untuned.** No personal bank existed when this was written; the values are set from the z-score geometry, not from data. Calibrate
  on the user's bank with `scripts/match_eval.py` (target: false-accept rate on out-of-bank utterances) before relying on the tier.
- The ASR confidence gate reuses the corrector's skip rule (`SKIP_AGREEMENT = 0.85`, `SKIP_MIN_SCORE = -0.5`), tuned in `docs/correction-notes.md`.

## Personal LoRA and bank location

`transcribe(user_id=...)` already uses a user's validated adapter and falls back to the base model, so the router just passes `user_id`.
The bank is `data/phrasebank_index/<user_id>/` if it has a `meta.json`, else the shared `data/phrasebank_index/`; nothing heavy loads
when neither exists.

## Video

The Talk screen records a short video-only clip (VP8, 600 kb/s) from the lip-check camera stream during the hold and sends it as the optional
`video` form field; the server spools it to a temp file, passes it to `ankahi.match`, and deletes it. Without a camera, or when the AVSR worker
is down, matching is audio-only. The clip is not sent on the cloud-fallback path. The clip covers the whole hold while the audio is
lip-trimmed; the matcher trims by itself.

## Logging

`logs/api_timings.jsonl` now carries `tier` and `match_top` (top fused score or null) on each `utterance` record; the timings dict has
`asr`, `match` (when run), `correct`.
