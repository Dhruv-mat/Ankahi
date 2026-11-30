# Overnight plan, 30 Nov (02:00-06:00 IST)

STATUS: ALL ITEMS DONE (05:50 IST). Nothing promoted; the live model is still v2. The auto-resume job skips itself
when it sees this line.

**Resumed session?** Nothing is left to do from this plan. The morning items for the user are at the end of this file.
Layout: the `overnight` branch (worktree `C:\Users\admin\Documents\GitHub\Ankahi-overnight`) is merged into `main` (fast-forward,
316 Python + 18 web tests passing). Live backend runs from the main checkout (rebuilt `web/dist`); no backend Python changed.

| # | Item | Status | Result |
|---|---|---|---|
| 0 | Resume script + Task Scheduler job | DONE 02:09 | `scripts/resume_overnight.ps1` + task `AnkahiResumeOvernight` (every 30 min until 10:00; skips while a session is active, while a previous resume is alive, or once this file says ALL ITEMS DONE). Tested: dry-run skip, headless `claude -p` OK, install. `logs/resume.log`: every tick skipped (session active), so no resume was needed |
| 1 | TORGO: v2 recipe on every dysarthric speaker | DONE 05:24 | [torgo-v2.md](torgo-v2.md), chart `docs/charts/deck_torgo_v2.png`. 8 speakers, unseen prompts, ~5 min each: v2 below base for 8/8 (CI excludes 0 for the 6 moderate-to-severe speakers): M01 109.9 → 51.8 %, M04 92.4 → 45.6 %, M05 60.8 → 30.1 %, F01 63.4 → 36.6 %, M02 65.5 → 35.4 %, F03 28.2 → 21.6 %, F04 12.9 → 10.5 %, M03 3.6 → 3.0 %. v2 below v1 for 8/8. Best-of-3 is also in the doc |
| 2 | Error analysis, TORGO stage-1 (LOSO) + stacking, promotion rule | DONE 05:40. NOT PROMOTED | **Errors** ([torgo-errors.md](torgo-errors.md)): isolated single words fail (severe 60 % vs 30 % in sentences); homophones are only 5-14 % of those errors; top-3 recovers 51 % of severe single words; v2 removes ~88 % of insertions. **User stack** ([stack-v3.md](stack-v3.md)), first-seed gate on the 5-fold CV: hi 45.9 % vs v2 recipe 42.1 % (+3.8), en 37.6 % vs 34.3 % (+3.3), so v2 is kept (later gates not reached; no switch, no rollback needed). **LOSO on TORGO** ([torgo-stage1.md](torgo-stage1.md)), test prompts excluded from every stage: stage-1 helps unseen speakers (M01 109.9 → 60.7 % with no enrolment, 52.6 % stacked; M05 60.8 → 32.3 / 26.3 %; F04, F03 small). **Fix from the analysis** ([top3-dedup.md](top3-dedup.md)): top-3 near-duplicate filter made best-of-3 worse (TORGO 22.2 → 24.8 %), so it was rejected |
| 3 | Honest check | DONE 05:40 | [honest-check.md](honest-check.md): CV headline hi 39.9 / en 33.8 % → **nested-CV hi 44.8 / en 33.8 %** → held-out hi 48.6 / en 46.8 % (n=7/8). The recipe choice generalises (v2 beats v1 on 8/8 TORGO speakers) |
| 4 | Demo assets (Playwright, 1080p) | DONE 05:36 | [demo-assets.md](demo-assets.md); files in `C:\Users\admin\Documents\GitHub\Ankahi-overnight\media\demo_raw\` (not committed): **(a)** `a_torgo_f01.mp4` severe TORGO: base "You're going to buy several buckets." vs Ankahi "usually minus several buttons" (exact). **(b)** `b3_saans_phrasebank.mp4` held-out phrase-bank take: base "स्वस्थ रहने में…" vs Ankahi "साँस लेने में तकलीफ़ हो रही है" (exact), spoken in the consented **public** Hindi voice: the user's own voice has no ConsentRecord, and consent was not bypassed. **(c)** `c3_name_vocab.mp4`: base "Joe Walter" vs Ankahi "Hello, my name is Dhruv Mathur." with the name in Settings → Personal vocabulary. Failures kept for honesty: acted-slurred "saans" eval clip, held-out Hindi name take. Playwright's Chromium download stalled twice, so recording uses system Edge + DevTools screencast + ffmpeg (input and reply audio muxed in) |
| 5 | Judge-readiness | DONE 05:50 | **Docker smoke on a fresh clone of the final code commit `0a2d417`**, no `.env`, no GPU in the container: main 200 (title Ankahi), /record 200, health fallback, /utterance 200, /speak 200. README rewritten (Docker first, real results incl. TORGO + live v2 + honest numbers, dependencies, consent, licences); new `ARCHITECTURE.md` and `RESULTS.md`; [prepublic-checklist.md](prepublic-checklist.md). Full-history `check_public` + gitleaks: clean. PIN **not** rotated, repo **not** public |
| 6 | UI polish | DONE + MERGED | Phone (360/414 px): top-3 candidates wrap, ≥64 px rows, "✓ Selected" chip (not colour only); stable "Didn't catch that" card; consent form tidy; no horizontal overflow (checked in Edge with real candidates). Fix found while recording: a consented third-party voice was labelled "your cloned voice"; it now says "cloned voice of <owner>, with their consent". All tests pass; merged; live backend serves it. **Vercel production deploy was blocked by the permission classifier**, so ankahi.dhruvtoocool.in still shows the previous UI (working) |

## Live system at 05:50 (all healthy)
Backend :8000 ok (local mode), quick tunnel 200, https://ankahi.dhruvtoocool.in 200, Ollama :11435 200, Auto-AVSR :8020 200.
Live ASR = v2 (`DHRUV_HI_V2` / `DHRUV_EN_V2`), unchanged. Demo-only additions that live does not use: adapter
`data/adapters/TORGO_F01` (used only when user id = TORGO_F01) and bank `data/phrasebank_index_demo/` (used only with
`ANKAHI_PHRASEBANK_DIR`).

## For the user in the morning
1. Deploy the merged UI to production: `cd web; npx vercel@latest deploy --prod --yes` (blocked for me overnight).
2. Own-voice demo: record a reference on the Voice and consent screen (creates the ConsentRecord), then re-run demo (b)
   (docs/demo-assets.md "To re-record").
3. Decide whether to enrol the live phrase bank for "dhruv" (currently none is enrolled live; the demo used a demo-only index).
4. Pre-public: [prepublic-checklist.md](prepublic-checklist.md) (rotate PIN, scans, make public). Then
   `scripts\resume_overnight.ps1 -Uninstall`.
5. Deck charts and numbers: `docs/charts/deck_torgo_v2.png`, `RESULTS.md`.

## Log
- 02:09 item 0 done; worktree + branch `overnight` created. 02:10 item 1 launched (2 GPU workers).
- 02:30 history scans clean; items 3 (part 1), 5 (checklist) and 6 (branch) done; stage-1 adapters started as a 3rd GPU job.
- 03:22 hi stack fails the first-seed gate; 03:47 en stack fails; LOSO launched (4 speakers, one per severity).
- 04:40 Docker smoke on a fresh clone of main passes. 05:11 LOSO done. 05:24 item 1 done.
- 05:36 demos recorded. 05:40 error analysis, rejected top-3 fix, honest check done. 05:45 merged (all tests pass).
- 05:48 Vercel prod deploy blocked by the permission classifier (left for the user). 05:50 Docker smoke on `0a2d417` passes. All done.
