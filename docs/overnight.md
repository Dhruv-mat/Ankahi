# Overnight plan, 30 Nov (user asleep ~02:00-09:30 IST; submission deadline 23:59 IST)

**Resumed session? Read this first.** State lives here (per-item status) and in `docs/progress.md` (timeline).
Pick the first item that is not DONE/SKIPPED. Rules: never break the live system; new product/eval code on branch
`overnight` in the worktree `C:\Users\admin\Documents\GitHub\Ankahi-overnight` (own `.venv`, `data/` and `models/` are
junctions to the main checkout, `logs/` is branch-local); the main checkout stays on `main` and keeps serving the live
backend. Only state/tooling files (this file, `docs/progress.md`, `scripts/resume_overnight.ps1`) are committed on `main`.
No SAP / UASpeech or any dataset needing a signed agreement. Sonnet subagents, one at a time. Push after each step
(`scripts/prepush_check.py` first). An item that fails twice is SKIPPED with the reason. Do NOT write the pitch deck.
`ANKAHI_CLOUD_RETRY=0` for every eval on user data.

| # | Item | Status | Result / notes |
|---|---|---|---|
| 0 | Resume script + Task Scheduler job | DONE 02:09 | `scripts/resume_overnight.ps1`, task `AnkahiResumeOvernight` every 30 min until 10:00; busy = newest transcript < 15 min old or previous resume alive; log `logs/resume.log`; tested (dry-run skip + headless `claude -p` OK + install) |
| 1 | TORGO: v2 recipe on every dysarthric speaker | DONE 05:24 | docs/torgo-v2.md + docs/charts/deck_torgo_v2.png (branch): v2 < base on 8/8 speakers (M01 109.9→51.8 %, M04 92.4→45.6 %, M05 60.8→30.1 %, F01 63.4→36.6 %, M02 65.5→35.4 %, F03 28.2→21.6 %, F04 12.9→10.5 %, M03 3.6→3.0 %), v2 < v1 on 8/8; best-of-3 and CIs in the doc |
| 2 | Error analysis + TORGO-dysarthric stage-1 (LOSO) + stacking; promotion rule | DONE 05:40, NOTHING PROMOTED | errors: isolated words fail (severe 60 % vs sentences 30 %), homophones only 5-14 %, top-3 recovers 51 % of severe single words (docs/torgo-errors.md). User stack: hi +3.8, en +3.3 pts worse at seed 1234 → keep v2 (docs/stack-v3.md). LOSO on TORGO: stage-1 helps unseen speakers (M01 109.9→60.7 % zero-shot, stack 52.6 %; M05 60.8→32.3 / 26.3 %) (docs/torgo-stage1.md). Fix tried: top-3 near-duplicate filter → best-of-3 worse → rejected (docs/top3-dedup.md). Live untouched |
| 3 | Honest check (nested / fresh split) for v2/v3 settings | DONE 05:40 | docs/honest-check.md: CV 39.9/33.8 % → nested 44.8/33.8 % → held-out 48.6/46.8 % (n=7/8); recipe choice generalises to TORGO (v2 > v1 on 8/8) |
| 4 | Demo assets: 3 Playwright 1080p recordings → media/demo_raw/ (not committed) | DONE 05:36 | docs/demo-assets.md: (a) TORGO F01 base 'buy several buckets' → Ankahi 'usually minus several buttons' (exact); (b) phrase-bank 'saans' held-out take → exact, spoken in the consented PUBLIC voice (own voice not consented); (c) 'Hello my name is Dhruv Mathur' → exact with the name in Personal vocabulary. Files in the worktree media/demo_raw/*/*.mp4. Playwright Chromium download stalled twice → system Edge + screencast + ffmpeg |
| 5 | Judge-readiness: Docker smoke on final commit (fresh clone, no .env, no GPU); README/ARCHITECTURE/RESULTS polish; pre-public checklist (do NOT rotate PIN / go public) | PART | docs/prepublic-checklist.md (branch); full-history check_public + gitleaks clean 02:30. TODO: docs polish with final numbers, Docker fresh-clone smoke on the final commit |
| 6 | Low-risk UI polish on branch (top-3 + "didn't catch that" on phone, consent tidy); merge only if all tests pass | DONE on branch (b5f7afa) | build + 18/18 web tests pass; TODO before merge: phone-width screenshot check with Playwright; merge + rebuild web/dist + Vercel deploy at the end |

## Live system (must stay healthy)
Backend 127.0.0.1:8000 from the main checkout, quick tunnel, Vercel frontend, Ollama :11435, Auto-AVSR :8020.
Live ASR = v2 (`DHRUV_HI_V2` / `DHRUV_EN_V2`, alias `data/adapters/dhruv/meta.json`; rollback = `alias_by_base_model_v1`).

## Log
- 02:09 item 0 done; worktree + branch `overnight` created.
- 02:10 item 1 launched (2 GPU workers). 02:20 item 3 nested check done. 02:22 item 6 delegated to app-engineer (Sonnet) in the worktree.
- 02:35 stage-1 ALL running as 3rd GPU job; item 2 stack CV chained; items 4/5/6 prepared (see table).
- 03:50 item 2 stack: not promoted (both languages worse at seed 1234); LOSO launched.
- 05:40 items 1-4 done; nothing promoted (live stays v2). Next: item 5 docs (README TORGO table, RESULTS.md), merge branch if all tests pass, Docker smoke on the final commit, final overnight.md.
