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
| 1 | TORGO: v2 recipe on every dysarthric speaker | RUNNING (02:10) | `eval/torgo_v2.py` (branch overnight) detached in the worktree, pid in worktree logs/torgo_v2.pid; caches data/adapters_torgo, data/cv/torgo_v2; re-run is idempotent (skips finished adapters/decodes) |
| 2 | Error analysis + TORGO-dysarthric stage-1 (LOSO) + stacking; promote only if beats v2 on CV AND fresh held-out AND normal speech not worse | STACK DONE: NOT PROMOTED; LOSO RUNNING | Stage-1 TORGO_DYS_{EN,HI}_ALL trained. User stack, first-seed gate on the 5-fold CV: hi 45.9 % vs v2-recipe 42.1 % (+3.8), en 37.6 % vs 34.3 % (+3.3) → keep v2 (docs/stack-v3.md, branch). LOSO on F04/F03/M01/M05 (`eval/torgo_stage1.py loso`, pid 46148, waits for item-1 adapters) → docs/torgo-stage1.md. Error analysis (`eval/torgo_errors.py`) after item 1 decodes |
| 3 | Honest check (nested / fresh split) for v2/v3 settings | PART 1 DONE 02:20 | docs/honest-check.md (6fbe3a4): nested hi 44.8 % (vs naive 39.9 %), en 33.8 % (= naive); still to add: held-out + TORGO v1-vs-v2 recipe check |
| 4 | Demo assets: 3 Playwright 1080p recordings → media/demo_raw/ (not committed) | READY | `scripts/demo_record.mjs` (branch); Playwright + Chromium installed in the worktree; run after GPU jobs against a worktree backend on :8001. Clips: (a) TORGO severe clip picked from item 1 decodes; (b) data/clips/hi/slurred/009.wav "saans" → top-3 → speak with the consented PUBLIC Hindi test voice v_5cd1fc1cdbe8 (the user's own voice is not cloned: no ConsentRecord, consent not bypassed); (c) no "Hello my name is Dhruv Mathur" recording exists → held-out Hindi take data/personal/hi/012.wav "मेरा नाम ध्रुव माथुर है" |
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
