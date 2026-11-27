## Milestone sign-off (independent evaluator review, 2026-11-27)

Tests: `py -3.11 -m uv run pytest tests/test_asr.py tests/test_correct.py tests/test_tts.py tests/test_api.py -q` → **70 passed, 0 skipped** (GPU, live Ollama and real end-to-end tests included). `web: npm run build` → OK.

| Milestone | Verdict | Key caveats | Review file |
|---|---|---|---|
| M1 n-best ASR | Signed off with caveats (code done; real-clip eval pending) | real clips not recorded; synthetic hi table stale (N=1, run unfinished); no Tamil accuracy evidence; hi/ta latency ~3 s | [M1.md](reviews/M1.md) |
| M2 LLM correction | Signed off with caveats | corrected WER not yet measured; hand-set confidence misses one-letter meaning flips; Sarvam untested (no key) | [M2.md](reviews/M2.md) |
| M3 Voice + consent | Signed off with caveats | public test voices only (user's own voice pending); Tamil/IndicF5 blocked on HF gate; Hindi output not listen-checked | [M3.md](reviews/M3.md) |
| M4 App | Signed off with caveats (local demo) | **no API auth: fix before a public tunnel with a real voice**; browser click-through pending; no desktop-off fallback host; Sarvam mocked | [M4.md](reviews/M4.md) |
| M5 LoRA lite | pending (training in progress) | n/a | n/a |
