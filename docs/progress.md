# Progress log (every 30 min during the autonomous run)

**27 Nov, 18:30 IST**
- Done: deps installed (TTS, speechbrain, FastAPI, PEFT); Gemma-3-12B pulled in Ollama; TORGO HF mirror downloaded (1.5 GB, data/torgo); README draft + docs/blocked.md.
- In progress: M2 correction layer, M3 XTTS + consent + similarity (XTTS downloading), synthetic degraded eval set; M4 UI is queued; M5 LoRA not started (no training running).
- Blockers: none for the autonomous work. User items are in docs/blocked.md (clips, Sarvam key, HF token/IndicF5 gate, voice reference, deploy accounts, code licence).

**28 Nov, ~21:35 IST (session restarted)**
- Done since last check: M2-M4 committed; evaluator reviews M1-M4 signed off with caveats; API token auth + Sarvam 502 fix; TORGO baseline finished (logs/torgo_baseline.json); synthetic n-best 375/375.
- In progress: LLM-corrected column resuming from 180/375; M5 LoRA agent resumed (training not started yet; waiting for VRAM).
- Blockers: the previous session ended mid-run and stopped all agents (no data lost; caches resume). User items in docs/blocked.md.

**28 Nov, 21:41 IST**
- Done since last check: LLM-corrected column finished on all 375 synthetic clips and committed (1d70575); charts regenerated. LoRA speaker F03 DONE: early stop at step 150, best val loss 0.695, validation WER base 186% vs LoRA 14.6% -> adapter kept (test-split numbers pending).
- In progress: LoRA speaker M01, step 40/402, train loss 1.36 (falling from 3.88), healthy (not stalled, 3.4 GB VRAM); then the M5 test-split eval + evaluator review, then docs/status.md.
- Blockers: none for autonomous work; user items unchanged in docs/blocked.md.

**28 Nov, 22:00 IST**
- Done since last check: LoRA training finished for F03, M01 and F03_5min (all DONE, no crashes, 3–8 min each, peak 3.4 GB); every adapter beat base on validation, so all are kept. M5 code committed (5ebc98c). M5 numbers are deliberately NOT published yet.
- In progress: evaluator's M5 audit, comparing test prompts with training prompts, WER for seen vs never-seen prompts, insertion/hallucination breakdown, then the M5 review. logs/torgo_audit.json is being written (updated 21:59). No training running.
- Blockers: none for autonomous work; user items unchanged in docs/blocked.md.

**28 Nov, 22:11 IST**
- Done since last check: M5 leakage audit (no leaks; all test prompts unseen); deck headline = never-seen prompts vs loop-guarded base (F03 61.5% → 22.2%, M01 201.5% → 46.0% WER); evaluator re-checked M2/M4 (auth bypass probes all blocked); fallback 502 test added; 78/78 tests pass; docs/status.md written; all committed (1f8ed8f).
- In progress: nothing. Autonomous run complete. No LoRA training running (last entry: DONE F03_5min at 21:50).
- Blockers: user items in docs/blocked.md; awaiting your go/no-go on adding a repetition guard to base decoding (changes signed-off numbers, ~1–1.5 h reruns).

**28 Nov, 22:41 IST**
- Done since last check: recording mode built and committed (a444e92). /record page with lossless capture, browser audio processing off, level meter, prompts/voice-ref/video tabs; uploads saved as 16 kHz mono WAV + references.txt + manifest. Live at <quick-tunnel URL, not recorded> (token-protected, verified end to end). MIT LICENSE added; .env created with API token; MCP servers researched; 91/91 tests pass.
- In progress: waiting for the user's recordings (0 clips so far; the backend and tunnel are up and return 200). No LoRA training running (last entry: DONE F03_5min at 21:50).
- Blockers: user to record via /record, fill SARVAM_API_KEY + HF_TOKEN in .env (then IndicF5 Tamil test), and decide on MCP auth (Vercel OAuth via --no-browser link; Cloudflare API token).

**28 Nov, 23:11 IST**
- Done since last check: nothing new (waiting on the user). Recording page and tunnel still up (HTTP 200).
- In progress: no recordings received yet (0 clips, 0 voice refs, 0 videos). No LoRA training running (last entry: DONE F03_5min at 21:50).
- Blockers: user recordings via /record; SARVAM_API_KEY and HF_TOKEN still empty in .env (IndicF5 Tamil test waits on HF_TOKEN); MCP auth decision pending.

**28 Nov, 23:41 IST**
- Done since last check: nothing new (waiting on the user). Recording page and tunnel still up (HTTP 200).
- In progress: still no recordings (0 clips, 0 voice refs, 0 videos). No LoRA training running (last entry: DONE F03_5min at 21:50).
- Blockers: unchanged. User recordings via /record; SARVAM_API_KEY and HF_TOKEN empty in .env; MCP auth decision pending.

**29 Nov, 00:11 IST**
- Done since last check: nothing new (waiting on the user). Recording page and tunnel still up (HTTP 200).
- In progress: still no recordings (0 clips, 0 voice refs, 0 videos). No LoRA training running (last entry: DONE F03_5min, 28 Nov 21:50).
- Blockers: unchanged. User recordings via /record; SARVAM_API_KEY and HF_TOKEN empty in .env; MCP auth decision pending. Deadline is 30 Nov 23:59 IST (about 48 h).

**29 Nov, 00:41 IST**
- Done since last check: nothing new (waiting on the user). Recording page and tunnel still up (HTTP 200).
- In progress: still no recordings (0 clips, 0 voice refs, 0 videos). No LoRA training running (last entry: DONE F03_5min, 28 Nov 21:50).
- Blockers: unchanged. User recordings via /record; SARVAM_API_KEY and HF_TOKEN empty in .env; MCP auth decision pending.

**29 Nov, 01:11 IST**
- Done since last check: keys verified (HF token + IndicF5 access, Sarvam key); real Sarvam end-to-end test (STT 0.5 s, TTS 2.6 s) found and fixed a correction bug (reasoning_effort); Roman Hindi + meanings + voice paragraphs added; pre-public hygiene (tunnel URL scrubbed from unpushed history, check_public.py clean); MIT licence.
- In progress: guided /record session (record.html rebuilt 01:09, agent finishing); Sarvam STT baseline 250/250 cached, Whisper large-v3 hi baseline running; IndicF5 Tamil venv installed, test running. No LoRA training running (last entry: DONE F03_5min, 28 Nov 21:50).
- Blockers: user recordings (hi + en; 0 so far); MCP logins planned for the morning; backend restart deferred until "clips done".

**29 Nov, 01:41 IST**
- Done since last check: guided /record session shipped; PIN + lockout replaced the access code; IndicF5 Tamil works in its own venv (similarity 0.79 own vs 0.10–0.18 others; ~5 s per sentence); Sarvam + Whisper large-v3 baselines added (Sarvam beats ours on synthetic data); /record "too quiet" bug found with a real-browser e2e test (level-bar code crashed every audio frame) and fixed (64c27e2).
- In progress: user is recording: 26 Hindi takes so far (sentences 1–9, all three styles) with matching video; no clipping, nothing cut short; whispers peak -39..-23 dBFS. Many takes run to the 8 s cap (auto-stop not ending on silence), which is harmless for scoring but slows the session; will tune after this session. No LoRA training running (last entry: DONE F03_5min, 28 Nov 21:50).
- Blockers: rest of the recordings (Hindi 10, English, voice samples), then "clips done" → M1→M2 run; MCP logins in the morning.

**29 Nov, ~02:45 IST (user asleep; recommended options pre-approved)**
- Done since last check: all 60 real takes + 60 videos + 2 voice samples recorded; backend restarted with keys; M1/M2 on real clips done (a02b0bd) with real charts; 1,514 synthetic sentences written and checked (41ad2b9); Sarvam ToS §10.5(a) found, so synthetic TTS = Indic Parler-TTS, not Bulbul, and the Sarvam baseline is kept with a caveat.
- In progress (overnight plan): (1) ASR repetition/length guard (approved), then the evaluator re-runs synthetic + real + TORGO numbers and re-reviews; (2) synthetic speech generation (Indic Parler if the HF gate opens, else parler-tts-mini-v1 for en + IndicF5 cloning public FLEURS voices for hi/ta, via the normal consent path) → degradation → checks; (3) then the M2 stress test on synthetic data and the stage-1 (synthetic) → stage-2 (TORGO) LoRA ablation, evaluated on real TORGO test data. No LoRA training running yet.
- Blockers: Indic Parler-TTS still returns 403 for the token's HF account (`dhruvxxx`) after the user accepted, maybe propagation or a different account; fallback ready. MCP logins planned for the morning.

**29 Nov, 02:43 IST**
- Done since last check: nothing new beyond the overnight plan entry (minutes ago).
- In progress: ASR repetition guard being implemented (ankahi/asr/nbest.py modified, calibration script started); synthetic generation waiting on the HF gate retry window or the fallback (0 clean clips yet). No LoRA training running (last entry: DONE F03_5min, 28 Nov 21:50).
- Blockers: none new; Indic Parler-TTS access still pending (fallback ready).

**29 Nov, 03:10 IST**
- Done since last check: pre-push gate (gitleaks + check_public + no recordings/voices/weights) added; repo confirmed PRIVATE and pushed (e20a4b9, d7f6d66); docs/morning.md draft with evaluator-reviewed real-clip + TORGO unseen-prompt tables.
- In progress: synthetic generation running: English 494 clean clips, Tamil 166 (IndicF5 on public FLEURS voices), Hindi not started; ~570 damaged variants so far. ASR repetition guard being calibrated and tested (nbest.py + new guard scripts/tests, not yet handed back). No LoRA training running (last entry: DONE F03_5min, 28 Nov 21:50).
- Blockers: none new. Indic Parler-TTS gate still to verify (fallback in use).

**29 Nov, 03:11 IST**
- Done since last check: nothing new (previous entry was a minute ago).
- In progress: synthetic generation: English 510 clean files, Tamil 182, Hindi not started; 573 damaged variants. Repetition guard still in development. No LoRA training running (last entry: DONE F03_5min, 28 Nov 21:50).
- Blockers: none new.

**29 Nov, 03:42 IST**
- Done since last check: ASR repetition/length guard committed and pushed (ea50ccf; dev loops 2.4% → 0.4%, TORGO 4.7% → 0%, no truncation); deterministic personal-vocabulary snapping fixed a regressed live test; 123/123 tests pass.
- In progress: evaluator re-running everything with the guard (pre-guard caches archived in logs/pre_guard/; real clips first, then TORGO, then synthetic). Synthetic generation: English and Tamil clean clips mostly done, Hindi not started, 1,512 damaged variants so far. No LoRA training running (last entry: DONE F03_5min, 28 Nov 21:50).
- Blockers: none new.

**29 Nov, 04:10 IST**
- Done since last check: step 1 re-run with the repetition guard, committed and pushed (2a09eb3). English slurred top-1 1174% → 65.6% WER, Whisper large-v3 Hindi loops gone (611/971% → 58/92%), normal speech unchanged.
- In progress: evaluator finishing TORGO (guarded) + synthetic re-run + re-reviews. Synthetic data: English 504 + Tamil 486 clean clips, 2,970 damaged variants; Hindi not started (IndicF5 routing for Hindi pending). No LoRA training running (last entry: DONE F03_5min, 28 Nov 21:50).
- Blockers: none new.

**29 Nov, 04:11 IST**
- Done since last check: nothing new (previous entry a minute ago).
- In progress: evaluator writing the post-guard M5 review (docs/reviews/M5.md being edited); synthetic counts unchanged (en 504, ta 486 clean; 2,970 damaged; Hindi pending). No LoRA training running (last entry: DONE F03_5min, 28 Nov 21:50).
- Blockers: none new.

**29 Nov, 04:40 IST**
- Done since last check: guarded re-run of steps 1–2 reviewed and pushed (cb9ce5f). TORGO unseen-prompt base(guarded) → LoRA: F03 29.3 → 22.2 %, M01 98.5 → 46.0 %. docs/morning.md updated with the reviewed numbers (996729c). Safety fix so collapsed loop stubs always ask to confirm (5f72e49).
- In progress: evaluator verifying the safety fix (real clips re-corrected 60/60, TORGO next); step 3 stress test on the synthetic test split (326 n-best done, en + ta); Hindi synthetic generation queued behind the voice agent's current job. No LoRA training running (last entry: DONE F03_5min, 28 Nov 21:50).
- Blockers: none new (Indic Parler gate still 403; fallback voices in use).

**29 Nov, 04:41 IST**
- Done since last check: safety fix evaluator-verified and pushed (19a0a82): real-clip numbers unchanged, loop stubs now flagged; M01 base 98.5 → 98.9 % (LoRA unchanged); morning.md updated.
- In progress: step 3 stress test on the synthetic test split (357 n-best done, en + ta; corrections next); Hindi synthetic generation still queued (0 clips). No LoRA training running (last entry: DONE F03_5min, 28 Nov 21:50).
- Blockers: none new.

**29 Nov, 05:10 IST**
- Done since last check: step 3 pushed (ef819e9): synthetic dataset en + ta (clean + 3 damage types) and M2 stress test on 388 synthetic test clips (SYNTHETIC: confirm flag 100 % precise but catches only 13 % en / 2 % ta of wrong outputs); morning.md updated (0dbc64d).
- In progress: step 4 LoRA ablation. Stage-1 synthetic adapter "SYN" at step 540/606 (epoch 2.7), train loss 0.08–0.14, best val loss 0.285, 14.3 min elapsed, a step every ~15 s: **healthy, not stalled**. Stage-2 (SYN→F03/M01/F03_5min) next. Hindi synthetic still queued (0 clips).
- Blockers: none new.

**29 Nov, 05:11 IST**
- Done since last check: nothing new (previous entry a minute ago).
- In progress: SYN adapter at step 570/606 (epoch 2.8), train loss 0.079, best val loss 0.285, 15 min elapsed, progressing steadily: **not stalled, no crash** (one resume from checkpoint at 04:58, as designed). Stage-2 runs next; Hindi synthetic still queued (0 clips).
- Blockers: none new.

**29 Nov, 05:40 IST**
- Done since last check: **all four overnight steps committed, reviewed and pushed.** Step 4 trained (3678d48) and scored on real TORGO (8315f0b): synthetic→real LoRA is worse than real-only (F03 28.2 vs 22.2 %, p=0.002; M01 52.9 vs 46.0 %, bootstrap p=0.016; 5-min case n.s.), so we keep real-only per-user adapters. docs/morning.md complete. 127/127 tests pass.
- In progress: Hindi synthetic data. The previous voice agent stalled for ~1 h without starting, so it was stopped and a fresh one launched (IndicF5 for Hindi via the consent path). No LoRA training running (all runs DONE; last: SYN_F03_5min).
- Blockers: none new (Indic Parler gate still 403 for `dhruvxxx`; MCP logins for the morning).

**29 Nov, 05:40 IST (scheduled check)**
- Done since last check: nothing new (the 05:40 summary entry above covers it).
- In progress: fresh voice agent adding Hindi IndicF5 routing (ankahi/tts + tests being edited; 0 Hindi clips yet). No LoRA training running: the ablation driver finished at 05:26, all runs DONE.
- Blockers: none new.

**29 Nov, 05:41 IST**
- Done since last check: nothing new (previous entry a minute ago).
- In progress: Hindi synthetic: voice agent editing ankahi/tts, tests and the FLEURS voice fetcher; 0 Hindi clips yet. No LoRA training running (ablation driver finished 05:26).
- Blockers: none new.

**29 Nov, 06:13 IST**
- Done since last check: Hindi synthetic data complete and pushed (8b23d92): 490 sentences × clean/whisper/slurred/noisy via IndicF5 with 6 public FLEURS voices through the consent path (15 cut-off clips dropped); 133/133 tests pass.
- In progress: Hindi added to the synthetic stress test (~16 of 188 test clips transcribed; GPU busy at 13.9 GB, slower than before but writing steadily). No LoRA training running (ablation driver finished 05:26, all runs DONE).
- Blockers: none new.

**29 Nov, 06:41 IST**
- Done since last check: Hindi included in the synthetic stress test (576 clips total; SYNTHETIC) and morning.md updated (b684d52). **The overnight plan is complete:** steps 1–4 are committed, reviewed and pushed; 133/133 tests pass.
- In progress: nothing running. No LoRA training (all runs DONE; ablation driver finished 05:26).
- Blockers (on the user, see docs/morning.md): Indic Parler-TTS access for HF account `dhruvxxx`; Vercel/Cloudflare logins; listen checks; consent screen for the user's own voice.

**29 Nov, 07:11 IST**
- Done since last check: nothing new (overnight plan complete; see the 06:41 entry and docs/morning.md).
- In progress: nothing running. No LoRA training (last entry: ABLATION DRIVER FINISHED, 05:26).
- Blockers: unchanged, on the user (Indic Parler access for `dhruvxxx`, Vercel/Cloudflare logins, listen checks, consent screen).

**29 Nov, 07:41 IST**
- Done since last check: nothing new (overnight plan complete; see docs/morning.md).
- In progress: nothing running. No LoRA training (last entry: ABLATION DRIVER FINISHED, 05:26).
- Blockers: unchanged, on the user (Indic Parler access for `dhruvxxx`, Vercel/Cloudflare logins, listen checks, consent screen).

**29 Nov, 08:11 IST**
- Done since last check: nothing new (overnight plan complete; see docs/morning.md).
- In progress: nothing running. No LoRA training (last entry: ABLATION DRIVER FINISHED, 05:26).
- Blockers: unchanged, on the user (Indic Parler access for `dhruvxxx`, Vercel/Cloudflare logins, listen checks, consent screen).

**29 Nov, 08:41 IST**
- Done since last check: nothing new (overnight plan complete; see docs/morning.md).
- In progress: nothing running. No LoRA training (last entry: ABLATION DRIVER FINISHED, 05:26).
- Blockers: unchanged, on the user (Indic Parler access for `dhruvxxx`, Vercel/Cloudflare logins, listen checks, consent screen).

**29 Nov, 09:11 IST**
- Done since last check: nothing new (overnight plan complete; see docs/morning.md).
- In progress: nothing running. No LoRA training (last entry: ABLATION DRIVER FINISHED, 05:26).
- Blockers: unchanged, on the user (Indic Parler access for `dhruvxxx`, Vercel/Cloudflare logins, listen checks, consent screen).

**29 Nov, 09:41 IST**
- Done since last check: nothing new (overnight plan complete; see docs/morning.md).
- In progress: nothing running. No LoRA training (last entry: ABLATION DRIVER FINISHED, 05:26). Recording page/backend via tunnel still up (HTTP 200).
- Blockers: unchanged, on the user (Indic Parler access for `dhruvxxx`, Vercel/Cloudflare logins, listen checks, consent screen).

**29 Nov, 10:11 IST**
- Done since last check: nothing new (overnight plan complete; see docs/morning.md).
- In progress: nothing running. No LoRA training (last entry: ABLATION DRIVER FINISHED, 05:26). Tunnel/backend up (HTTP 200).
- Blockers: unchanged, on the user (Indic Parler access for `dhruvxxx`, Vercel/Cloudflare logins, listen checks, consent screen).

**29 Nov, 10:41 IST**
- Done since last check: Sunday plan started under the $50 budget rules (CLAUDE.md, 1bd68c6); OPENAI_API_KEY/OPENAI_MODEL placeholders added (c0ab1fb); user prefers the OpenAI "luna" model (then "tera"), to be verified against the account's model list.
- In progress: task 1, a correction-engineer building the constrained pick-from-n-best prompt (v2), OpenAI + Sarvam-105B backends and top-3 patient-pick candidates. No LoRA training running (all runs DONE, last 05:26).
- Blockers: OPENAI_API_KEY is empty in .env (needed for the OpenAI column); Vercel/Cloudflare logins for deploy.

**29 Nov, 11:11 IST**
- Done since last check: tasks 1–4 pushed. Corrector comparison on real clips (gap closed: Gemma 43 %, Sarvam-105B 35 %, both luna models 30 %; Gemma stays default) and patient-pick top-1 50 % / top-3 53 % (11291d6); slide-ready real-data charts (e0a6157); UI redesign with Talk / Voice & consent / Developer view, WCAG AA min 4.68:1 (58eb890).
- In progress: nothing running. No LoRA training (all runs DONE, last 05:26).
- Blockers: Vercel + Cloudflare logins for task 5 (deploy). Optional: amber glow polish; real MediaPipe lip detection (vad.ts is still a stub).

**29 Nov, 11:41 IST**
- Done since last check: backend restarted with all of today's code (app live at the same tunnel URL, PIN-protected); TTS "Hindi speaks English" diagnosed (mostly the <voice>_<lang>_<id> naming; one real XTTS failure, hi_fleurs_hi_07); docs/blocked.md cleaned up and Sunday decisions logged (ee30a67).
- In progress: voice engineer adding a Whisper language-ID check + regeneration for TTS clips, revoke-one-voice, and guardian/owner consent labels. No LoRA training running (all runs DONE, last 05:26).
- Blockers: Vercel/Cloudflare logins + domain; go/no-go on MediaPipe lip VAD (est. $4–6); user's own voice via the consent screen.

**29 Nov, 12:11 IST**
- Done since last check: TTS language fix (trailing danda) + Whisper language-ID check, revoke-one-voice, owner/guardian consent labels (5f20098); skip-LLM on agreement (43 % skipped, no WER loss, hi e2e p50 1.47 s) + agreement-based confirm (CV catch 60 %) (5ca7ea8); Vercel serverless fallback + third-party consent form (58d6497). Backend restarted after each change; tunnel URL unchanged.
- In progress: nothing running. No LoRA training (all runs DONE, last 05:26).
- Blockers: go/no-go on MediaPipe lip VAD (est. $4–6); Vercel/Cloudflare logins + domain for deploy.

**29 Nov, 12:41 IST**
- Done since last check: nothing new (all Sunday decisions implemented; see previous entry).
- In progress: nothing running; app live at the same tunnel URL (HTTP 200). No LoRA training (all runs DONE, last 05:26).
- Blockers: go/no-go on MediaPipe lip VAD (est. $4–6); Vercel/Cloudflare logins + domain; user's own voice via the consent screen.

**29 Nov, 13:18 IST**
- Done since last check: real lip VAD (6f00770); Vercel frontend live at https://ankahi.dhruvtoocool.in (647c4c6); PIN-missing UX fix; Gemma→OpenAI cloud retry (a7e6fff). Confirmed the user's "uh-huh" came from the LOCAL path (turbo, en; LLM skipped because all beams agreed on the filler).
- In progress: (1) Personalise + Phrase-bank recording sessions with framing guide; (2) Vaani licence/download/stage-1 LoRA in the background; (3) Ubuntu install in WSL2 for Auto-AVSR. LoRA: latest log line "2026-11-29 05:26:45 ABLATION DRIVER FINISHED".
- Blockers: user to record once the sessions are ready; possible Vaani terms to accept; spend tracking (user to check the console; $230 threshold).

**29 Nov, 13:41 IST**
- Done since last check: Personalise (200 mumbled sentences) + Phrase-bank (30 × 3 styles) recording sessions with framing guide, live at /record (775ce86); Ubuntu 22.04 in WSL2 with GPU visible.
- In progress: Auto-AVSR setup in WSL2; hallucination guard + biasing + word-level confidence; **Vaani stage-1 LoRA training: step 430/1290 (epoch 1.0), train loss 0.226, val loss 0.186 (new best), 17 min elapsed: healthy, not stalled.**
- Blockers: the user's Personalise + Phrase-bank recordings (0 takes so far); spend check against the $230 threshold.

**29 Nov, 14:11 IST**
- Done since last check: Auto-AVSR end to end in WSL2 (worker on :8020, client, public-domain clip read correctly) (70c2abb). Finding: the existing 60 user videos crop the mouth, so their visual features are not usable; the new recordings must keep mouth + chin in frame.
- In progress: phrase-bank matcher (WavLM audio + AVSR visual + reliability-weighted fusion, pilot on the 60 clips); hallucination guard + biasing; **Vaani stage-1: step 690/1290 (epoch 1.6), train loss 0.208, best val 0.186, 35 min elapsed: healthy, not stalled.**
- Blockers: the user's Personalise + Phrase-bank recordings (0 takes so far).

**29 Nov, 14:41 IST**
- Done since last check: phrase-bank matcher (audio DTW 73 % top-1 / 84 % top-3 cross-condition on the 60 clips) (8c55532); full handoff CLAUDE.md (a4e94da). All three agents had been stopped by the API usage cap; the guard and matcher agents were resumed after the reset.
- In progress: hallucination guard + biasing (resumed, finishing). **Vaani stage-1: step 850/1290 (epoch 2.0), train loss 0.213, best val 0.181. ⚠ Slowed down: 10 steps now take ~4 min (was ~15 s), probably GPU contention or an epoch-end validation. No new log line for ~6 min, and it is 71 of its 90-min cap in, so it will likely stop at the cap around step ~900. Not crashed; watching.**
- Blockers: the user's Personalise + Phrase-bank recordings (0 takes so far).

**29 Nov, 15:13 IST**
- Done since last check: hallucination guard + biasing + word confidence (144777f); recorder rebuilt to spec (default 240-take flow: 150 new mumbled sentences with 20 % held out + the user's 30 phrases × 3 mumbled takes, build stamp v2026-11-29b), browser-tested and live on the backend and https://ankahi.dhruvtoocool.in/record (e9c117f).
- In progress: **Vaani stage-1 finished (not crashed): stopped at its 85-min wall cap after 875/1290 steps, best val loss 0.1805, peak 3.8 GB.** Remaining: dev WER base vs Vaani + docs. Next: router, eval harness.
- Blockers: the user's recordings (0 of 240 takes so far).

**29 Nov, 15:42 IST**
- Done since last check: router + confidence-aware v3 prompt (v3 not default until compared) + optional video for matching (4fc8a86); phrase bank switched to 2 takes per phrase and made the default session (v2026-11-29c, live on Vercel + backend); orphaned GPU decode job stopped.
- In progress: personal LoRA on the user's 70 Personalise takes (lower encoder; hi base + Vaani+personal, en), with a held-out ablation; Vaani dev evaluation finishing. **No personal training has logged a step yet (waiting for GPU memory); Vaani stage-1 finished earlier (best val 0.1805).**
- Blockers: the user's Phrase-bank recordings (0 of 60 so far).

**29 Nov, 16:11 IST**
- Done since last check: personal LoRA live for user "dhruv" (hi DHRUV_HI_VAANI, en DHRUV_EN; app default user = dhruv) (9027b88); Vaani stage-1 committed (1293047); "Personalise: Hindi only" recorder option (0483c64, live).
- In progress (Hindi top priority): Hinglish-aware metrics (Indic normaliser + transliteration-aware WER/CER); Vaani scale-up to ~15-20 h + IndicVoices check; quality-bar evaluation (phrase bank 22×2 takes, filler check, latency). **LoRA: VAANI_HI_XL has not logged a step yet (data prep/download stage); last finished run DHRUV_EN (DONE 15:47). Nothing stalled or crashed.**
- Blockers: ~30 more Hindi Personalise sentences from the user (35 Hindi takes so far); spend check.

**29 Nov, 17:04 IST**
- Done since last check: v1 adapters frozen + model registry + git tag models-v1 (854ecc3); Hindi step 1, Hinglish-aware scoring (measurement artefact only ~1-3 WER pts, so the gap is real) (2d2ed6d); Vaani XL data 18 h, 50 % code-mixed (17c2443); quality-bar evaluation committed (1895317): phrase bank fused 77 % / 84 % top-1/top-3, visual at chance, personal LoRA directional, 0 filler finals.
- In progress: **VAANI_HI_XL training: step 1590/3412 (epoch 0.93), train loss 0.237, best val 0.1772 (already better than VAANI_HI's 0.1805): healthy, not stalled, and faster now.** The 5-fold CV harness agent was stopped by the API usage cap before writing anything; resuming.
- Blockers: API usage cap (user raising it); optional IndicVoices click; ~30 more Hindi Personalise sentences.

**29 Nov, 17:11 IST**
- Done since last check: handoff to the subscription account (CLAUDE.md §9, 125c370).
- In progress: **VAANI_HI_XL: 17:10:12 VAANI_HI_XL: step 1820/3412 ep 1.07 loss 0.2305 val None best 0.1750 2955s (best val falling, healthy, not stalled).** **5-fold CV harness: 17:11:13 cv_v1_hi_personal_f2: step 12/48 ep 2.00 loss 1.2657 val 1.0313 best 1.0313 17s (running).** Hindi base comparison runs inside the CV job.
- Blockers: none for the running jobs; optional IndicVoices click; ~30 more Hindi Personalise sentences.

**29 Nov, 17:41 IST**
- Done since last check: 5-fold CV harness committed (66eafaf): fixed sentence-disjoint folds, 35 hi + 35 en takes, 7 per fold.
- In progress: **VAANI_HI_XL: 17:41:01 VAANI_HI_XL: step 2040/3412 ep 1.20 loss 0.1812 val None best 0.1750 4805s.** **CV run: 17:34:06 DONE cv_v1_en_personal_f4.** Both healthy, neither stalled. Results land in logs/cv_personal.json + the registry.
- Blockers: none for the running jobs.

**29 Nov 18:11 IST**
- Done since last check: v1 5-fold CV scores committed (1777031; en personal 58.1→48.1 % WER, CI excludes 0; hi Vaani+personal 55.2→52.5 %, n.s.). Docker deliverable pushed (8e634e5): `docker compose up` serves the app on :3000 with no .env, fallback mode + "Key not set" banner, verified judge-style.
- In progress: **VAANI_HI_XL: 18:11:03 step 2790/3412 ep 1.64 loss 0.1983, best val 0.1739. Healthy, not stalled (log updating every ~30 s, 622 steps left at ~3 s/step, ETA ~18:45 IST).** Hindi corrector comparison (Gemma vs Sarvam-105B, Hinglish prompt) agent still running.
- Blockers: none for running jobs. User-side: pitch deck review, demo video, PIN rotation + flipping repo public.

**29 Nov 18:41 IST**
- Done since last check: Hindi corrector comparison committed (710f0c8; n=65 real hi, top-1 44.4 → Gemma v2 40.4 % WER, CI excludes 0; Sarvam-105B 42.5 %, not significantly different from Gemma → Gemma stays default; Hinglish v2h prompt worse, not default; Devanagari vocab biasing live, small n.s. gain). Fixed a test env leak. Backend restarted. **VAANI_HI_XL finished** (18:25, 3412 steps, best val_loss 0.1727, 122.6 min; Vaani val WER 25.6 → 19.8 %, use_adapter=True).
- In progress: no LoRA training running (XL finished cleanly, no stall/crash). Next: personal Hindi adapter on top of VAANI_HI_XL, scored on the same 5-fold CV; replaces v1 for Hindi only if it beats v1 (52.5 %).
- Blockers: none. User-side: pitch deck review, demo video, PIN rotation + flipping repo public.

**29 Nov 19:21 IST**
- Done since last check: v2_xl 5-fold CV (ad98ab5): personal Hindi LoRA on top of VAANI_HI_XL scored 49.7 % vs v1 52.5 % top-1 WER (CI [−11.2, +5.2], n.s.; best-of-5 worse, 41.5 vs 39.3 %). User decided: **v1 stays live**, v2_xl recorded as candidate in eval/model_registry.json.
- In progress: no LoRA training running (last job cv_v2_xl fold4 finished 18:57, no stall/crash). Next: pitch deck text.
- Blockers: none. User-side: deck review, demo video, PIN rotation + flipping repo public.

**29 Nov 19:41 IST**
- Done since last check: nothing new (idle since the 19:21 update; v1 live, v2_xl candidate, all work pushed).
- In progress: no LoRA training running (last job finished 18:57, no stall/crash). Pitch deck text not started yet.
- Blockers: none. User-side: deck review, demo video, PIN rotation + flipping repo public.

**29 Nov 20:11 IST**
- Done since last check: nothing new (idle since 19:21, waiting on the user's go-ahead for the pitch deck text).
- In progress: no LoRA training running (last job finished 18:57, no stall/crash).
- Blockers: none technical. Waiting on user: go-ahead for deck text; deck review, demo video, PIN rotation + flipping repo public (deadline 30 Nov 23:59 IST).

**29 Nov 20:41 IST**
- Done since last check: full status check: prod site, tunnel, backend (local), Ollama, Auto-AVSR worker all healthy (HTTP 200). No code changes.
- In progress: no LoRA training running (last job finished 18:57, no stall/crash). Deck text awaiting user "go".
- Blockers: none technical. Waiting on user: deck go-ahead, demo video, PIN rotation + flipping repo public (deadline 30 Nov 23:59 IST).

**29 Nov 21:11 IST**
- Done since last check: nothing new (idle since the 20:41 status check; all work pushed).
- In progress: no LoRA training running (last job finished 18:57, no stall/crash). Deck text awaiting user "go".
- Blockers: none technical. Waiting on user: deck go-ahead, demo video, PIN rotation + flipping repo public (deadline 30 Nov 23:59 IST, ~27 h left).

**29 Nov 21:41 IST**
- Done since last check: overnight accuracy-push harness committed (665f40c: --augment speed 0.9/1.0/1.1 + light noise, best-of-3 scoring, staged sweep, 3-seed exact LoRA averaging) and launched detached (stop 10:45). First Hindi results on the v1 5-fold CV (35 real takes): v1 52.5 % top-1 / 43.2 % best-of-3; XL init 50.3 / 47.0 % (n.s.); **XL + augmentation 43.7 % top-1 / 38.3 % best-of-3, Δ −8.7 pts vs v1, CI [−16.2, −2.7] (excludes 0)**. Selection-on-CV caveat applies; seeds + final phase still to confirm.
- In progress: **sweep config hi lr_half, fold 3: step 30/144, loss 1.094 (21:41:15). Healthy, not stalled, 0 sweep crashes.** Then hi lr_x2, from-base rank/layers branch, en stages, seeds + averaging, final phase with any new takes.
- Blockers: none. User-side: optional new Personalise takes before ~03:00; deck go-ahead, demo video, PIN rotation + repo public.

**29 Nov 22:11 IST**
- Done since last check: Hindi sweep (35 real takes, v1 = 52.5 % top-1 / 43.2 % best-of-3): **best so far XL init + augmentation + lr 2e-4 = 42.1 % top-1 / 38.3 % best-of-3, Δ −10.4 pts vs v1, CI [−18.2, −3.7]**; lr 5e-5 49.2 % (n.s.); from-base branch with aug r8 53.0, r16 53.0, r32 49.7 % (all n.s., worse than the XL branch).
- In progress: **hi from-base r32 layers-6 config, fold 1: step 24/136, loss 0.982 (22:11:17). Healthy, not stalled, 0 sweep crashes.** Next: r32 layers 24, then English stages, seeds + averaging, final phase.
- Blockers: none. User-side: optional new Personalise takes before ~03:00; deck go-ahead, demo video, PIN rotation + repo public.

**29 Nov 22:43 IST**
- Done since last check: hi from-base layers sweep: r32 L6 56.8 % (worse), **r32 L24 43.2 % top-1 / 37.2 % best-of-3 (CI excludes 0)**, still behind the hi leader XL+aug+lr 2e-4 (42.1 / 38.3 %). **English: v1 48.1 % top-1 / 37.6 % best-of-3 → aug 35.2 % / 29.1 %, Δ −12.9 pts, CI [−22.9, −3.8].** Found and fixed a naming bug (hi and en configs with the same label shared adapter dirs/result keys; en aug overwrote hi aug's fold adapters); en configs now carry the language in their name; sweep restarted 22:42, cached configs replay instantly, ~20 min lost.
- In progress: **sweep replaying cached hi configs, then re-running hi aug and en aug, then en r8/r32/lr/layers; healthy, 0 sweep crashes.** Then seeds + averaging, final phase.
- Blockers: none. User-side: optional new Personalise takes before ~03:00; deck go-ahead, demo video, PIN rotation + repo public.

**29 Nov 23:11 IST**
- Done since last check: restarted sweep replayed all cached hi configs (identical numbers); hi leader unchanged: XL + aug + lr 2e-4, 42.1 % top-1 / 38.3 % best-of-3. **English re-run of aug: 34.3 % top-1 / 28.1 % best-of-3 (v1 48.1 / 37.6 %), Δ −13.8 pts, CI [−23.1, −4.8]: first config under the 35 % target** (same recipe ran 35.2 % before the restart: ~1 pt run-to-run noise). en r8 + aug: 38.6 / 28.6 % (worse top-1).
- In progress: **en r32 + aug config, fold 0 just started (23:11:17, step 0 val_loss 2.441). Healthy, not stalled, 0 sweep crashes.** Then en lr ×0.5/×2, layers 8/32, seeds + averaging, final phase. No new Personalise takes yet (70).
- Blockers: none. User-side: optional new Personalise takes before ~03:00; deck go-ahead, demo video, PIN rotation + repo public.

**29 Nov 23:41 IST**
- Done since last check: English sweep (aug on): r32 36.7 % top-1 / 29.1 % best-of-3; lr 1e-4 44.8 / 39.5 % (n.s.); lr 4e-4 35.7 / **26.2 %** best-of-3 (best best-of-3, but top-1 not better than the leader). **en leader unchanged: r16 + aug + lr 2e-4, 34.3 % top-1 / 28.1 % best-of-3** (v1 48.1 / 37.6 %).
- In progress: **en layers-8 config, fold 1: step 48/136, loss 2.555 (23:41:20). Healthy, not stalled, 0 sweep crashes.** Then en layers 32, seeds + averaging (hi and en), final phase. No new Personalise takes (70).
- Blockers: none. User-side: optional new Personalise takes before ~03:00; deck go-ahead, demo video, PIN rotation + repo public.

**30 Nov 00:11 IST**
- Done since last check: English sweep finished (layers 8/32 both worse than 16; en leader r16 + aug + lr 2e-4, 34.3 % top-1). **Hindi seeds (XL + aug + lr 2e-4): seed 1234 42.1 %, seed 1 40.4 %, seed 2 44.8 % top-1 (spread ~4 pts); exact 3-seed average 39.9 % top-1 / 38.3 % best-of-3 vs v1 52.5 / 43.2 %, Δ −12.6 pts, CI [−19.9, −6.2].**
- In progress: **en seed 1, fold 0: step 126/136, loss 0.535 (00:11:15). Healthy, not stalled, 0 sweep crashes.** Then en seed 2 + average, final phase (only if new takes), report. No new Personalise takes (70).
- Blockers: none. User-side: optional new Personalise takes before ~03:00; deck go-ahead, demo video, PIN rotation + repo public.

**30 Nov 00:41 IST**
- Done since last check: **overnight sweep FINISHED 00:32** (docs/asr-sweep.md, logs/cv_sweep.json); no new takes, so no final phase. 3-seed exact averages on the v1 5-fold CV (35 real takes/lang): **hi 39.9 % top-1 / 38.2 % best-of-3 (v1 52.5 / 43.2 %, Δ −12.6, CI [−19.9, −6.2]); en 33.8 % / 26.2 % (v1 48.1 / 37.6 %, Δ −14.3, CI [−23.9, −5.7])**. Both reliably better → promote the averages (not the lucky best en seed, 30.9 %; seeds span 30.9-41.9 %). en meets the 35 % target, hi does not.
- In progress: **v2 production adapters (same train/dev split as v1, 3 seeds + average): hi seeds done (best val_loss 0.785 / 0.815 / 0.742), en seeds 1234 + 1 done; en seed 2 at step 68/136, loss 1.165 (00:41:13). Healthy, not stalled, no crashes.** Then held-out sanity check, switch "dhruv" alias to v2 (v1 frozen for rollback), registry + tag models-v2, backend restart.
- Blockers: none. User-side: deck go-ahead, demo video, PIN rotation + repo public.

**30 Nov 01:11 IST**
- Done since last check: **v2 promoted and live** for user "dhruv" (f445519, tag models-v2): DHRUV_HI_V2 / DHRUV_EN_V2 = 3-seed exact averages, CV top-1 WER hi 52.5 → 39.9 %, en 48.1 → 33.8 % (best-of-3 43.2 → 38.2 %, 37.6 → 26.2 %). Held-out sanity (n=7/8) does not confirm (hi tie, en slightly worse), disclosed in docs/asr-sweep.md. Registry live=v2, v1 frozen for rollback, backend restarted (healthy), latency hi 615 → 756 ms, en ~130 ms.
- In progress: no LoRA training running (last job train_v2_personal finished 00:42, no stall/crash). Overnight push complete; nothing scheduled.
- Blockers: none. User-side: deck go-ahead, demo video, PIN rotation + flipping repo public (deadline today 23:59 IST).

**30 Nov 01:41 IST**
- Done since last check: nothing new (idle since 01:11; v2 live, backend healthy, all work pushed).
- In progress: no LoRA training running (last job finished 00:42, no stall/crash).
- Blockers: none technical. Waiting on user: deck go-ahead, demo video, PIN rotation + flipping repo public (deadline today 23:59 IST).

**30 Nov 02:10 IST** (overnight plan, see docs/overnight.md)
- Done since last check: item 0: scripts/resume_overnight.ps1 + Task Scheduler job AnkahiResumeOvernight (every 30 min until 10:00, resumes `claude -c -p` headless only when no session is active), tested. Branch `overnight` + worktree ../Ankahi-overnight (own venv, data/models junctions).
- In progress: item 1 (TORGO, v2 recipe on every dysarthric speaker). No LoRA training running yet.
- Blockers: none.

**30 Nov 02:36 IST**
- Done since last check: item 3 nested check (hi 44.8 % nested vs 39.9 % naive, en 33.8 % both); item 6 UI polish on branch (tests pass); item 5 pre-public checklist + full-history scans clean; item 2/4 harnesses written (branch overnight).
- In progress: **item 1 TORGO (2 GPU workers): F01 + F03 v1 done, F01 v2 seed 1234 done; F03 v2 s1234 at step ~280/720 (loss 0.69). Stage-1 TORGO_DYS_EN_ALL step 40/372 (loss 3.63). Healthy, not stalled.** Stack CV chained after stage-1.
- Blockers: none. No "Hello my name is Dhruv Mathur" recording and no consented clone of the user's voice → demo (b)/(c) adapted (see docs/overnight.md item 4).

**30 Nov 02:58 IST**
- Done since last check: stage-1 TORGO_DYS_EN_ALL (926 s) + TORGO_DYS_HI_ALL (647 s) trained (742 TORGO utts, 39.8 min, 0 overlap with Personalise sentences); item 6 phone check (Edge, 360/414 px: no horizontal overflow, consent screen tidy); Playwright's Chromium download stalled twice → skipped, demo recorder switched to system Edge + DevTools screencast + system ffmpeg.
- In progress: **item 1 TORGO: F01 + F03 v1 and v2 seeds 1234/1 done, F01 seed 2 done (each ~13 min); stack CV (item 2) started 02:55 (hi seed 1234). 3 GPU jobs, healthy, not stalled.**
- Blockers: none.

**30 Nov 03:25 IST**
- Done since last check: **item 2 Hindi stack (IndicWhisper → Vaani XL → TORGO-dysarthric → personal) seed 1234: 45.9 % CV top-1 vs v2 recipe seed 1234 42.1 % (+3.8 pts, CI [−2.2, +9.3]) → first-seed gate fails, Hindi stays on v2.** Added the first-seed gate to save GPU. Note: in the worktree the v1 CV reference was retrained (path string in its spec differs) → v1 reference reads 50.3 % there (retraining noise; live and registry unaffected).
- In progress: **en stack seed 1234 (CV, ~40 min); item 1 TORGO: F01/F03 complete, F04 v1 done, F04/M01 v2 seeds training. Healthy, not stalled.**
- Blockers: none.

**30 Nov 03:50 IST**
- Done since last check: **item 2 stack decision: NOT promoted.** English stack (turbo → TORGO-dysarthric → personal) seed 1234: 37.6 % CV top-1 vs v2 recipe 34.3 % (+3.3, CI [−1.5, +7.9]); Hindi +3.8 earlier. Live stays v2 (untouched). docs/stack-v3.md on branch.
- In progress: **item 1 TORGO: F01/F03/F04 complete or nearly, M01 seeds, M02 started (each ~13 min, 2 workers); item 2 LOSO (4 speakers) launched as 3rd GPU job. Healthy, not stalled.**
- Blockers: none.

**30 Nov 04:10 IST**
- Done since last check: item 1 TORGO training finished for F01, F03, F04, M01 (v1 + 3 v2 seeds + average each); M02 v1 + v2 s1234 and M03 v1 done. Item 2 LOSO stage-1 adapters for F03 and F04 trained (excluding 85/71 test prompts from all speakers).
- In progress: **item 1: M02/M03 v2 seeds (≈13 min each), then M04/M05, then decode (~05:40-06:10). LOSO: personal-on-top for F03/F04, then M01/M05 stage-1. Healthy, not stalled, no crashes.**
- Blockers: none.

**30 Nov 04:40 IST**
- Done since last check: item 1: M02 complete, M03 v1 + 2 v2 seeds; item 2 LOSO stage-1 adapters for all 4 held-out speakers (F03, F04, M01, M05) + personal-on-top for F03/F04.
- In progress: **item 1: M03 seed 2, then M04/M05 (≈1 h) then decode; LOSO: M01/M05 personal-on-top (torgo_M05_stack step 30/408, loss 1.17). Healthy, not stalled.**
- Blockers: none.

**30 Nov 05:01 IST**
- Done since last check: item 1: M03 complete, M04/M05 v1 + v2 seed 1234 done. Item 2 LOSO first results (TORGO WER top-1): F04 mild base 12.9 → stage-1 only (unseen speaker) 9.9 → personal 11.1 → stack 9.3 %; F03 moderate 28.2 → 27.5 → 23.6 → 23.1 %. Item 5: Docker smoke on a FRESH clone of main (a923ced), no .env: main 200 (title Ankahi), /record 200, health fallback, /utterance 200, /speak 200.
- In progress: **item 1: M04/M05 seeds 1 and 2 (~30 min) then decode; LOSO M01/M05 evaluation. Healthy, not stalled.**
- Blockers: none.

**30 Nov 05:41 IST**
- Done since last check: **item 1 TORGO done** (v2 better than base and than v1 on 8/8 dysarthric speakers; severe M01 109.9 → 51.8 %). **Item 2 done, nothing promoted** (stack worse for the user; LOSO stage-1 helps unseen TORGO speakers; top-3 near-dup filter rejected). **Item 3 done** (nested hi 44.8 %, en 33.8 %). **Item 4 done** (3 demo videos in media/demo_raw, not committed). UI label fix for third-party voices (branch).
- In progress: no training running (GPU idle; all jobs finished cleanly). Next: item 5 docs + merge + final Docker smoke.
- Blockers: none. User actions in the morning: own-voice consent recording (for an own-voice demo), decide whether to enrol the live phrase bank, PIN rotation + public flip (docs/prepublic-checklist.md).

**30 Nov 05:52 IST**
- Done since last check: **overnight plan complete** (docs/overnight.md): item 5 docs (README rewrite, ARCHITECTURE.md, RESULTS.md), branch merged into main after 316 Python + 18 web tests passed, Docker smoke on a fresh clone of the final code commit passed, live backend serves the new UI. Nothing promoted; live = v2.
- In progress: nothing. No LoRA training running (all jobs finished cleanly; GPU holds only the live stack).
- Blockers: Vercel production deploy was blocked by the permission classifier, so the user should run it. Also user-side: own-voice consent recording, live phrase-bank decision, PIN rotation + public flip.

**30 Nov 05:46 IST**
- Done since last check: overnight plan closed (docs/overnight.md, STATUS: ALL ITEMS DONE, 1f59938); resume job now skips itself.
- In progress: nothing. No LoRA training running (0 training processes; all jobs finished cleanly, no stall/crash). Live backend healthy, live model v2.
- Blockers: user-side only: Vercel prod deploy of the merged UI (blocked for the agent), own-voice consent recording, live phrase-bank decision, PIN rotation + public flip (deadline today 23:59 IST).

**30 Nov 06:11 IST**
- Done since last check: nothing new (idle since 05:46; overnight plan complete, all work pushed).
- In progress: no LoRA training running (0 training processes; no stall/crash). Live backend healthy, live model v2.
- Blockers: user-side only: Vercel prod deploy of the merged UI, own-voice consent recording, live phrase-bank decision, PIN rotation + public flip (deadline today 23:59 IST).

**30 Nov 06:41 IST**
- Done since last check: nothing new (idle since 05:46; overnight plan complete, all work pushed).
- In progress: no LoRA training running (0 training processes; no stall/crash). Live backend healthy, live model v2.
- Blockers: user-side only: Vercel prod deploy of the merged UI, own-voice consent recording, live phrase-bank decision, PIN rotation + public flip (deadline today 23:59 IST).

**30 Nov 07:11 IST**
- Done since last check: stopped 4 stale background shells left over from earlier sessions (old wait-loops; working tree verified clean). Goal conditions hold: docs/overnight.md complete, all pushed, live healthy.
- In progress: no LoRA training running (0 training processes; no stall/crash). Live backend healthy, live model v2.
- Blockers: user-side only: Vercel prod deploy of the merged UI, own-voice consent recording, live phrase-bank decision, PIN rotation + public flip (deadline today 23:59 IST).

**30 Nov 07:41 IST**
- Done since last check: nothing new (idle since 07:11; overnight plan complete, all work pushed).
- In progress: no LoRA training running (0 training processes; no stall/crash). Live backend healthy, live model v2.
- Blockers: user-side only: Vercel prod deploy of the merged UI, own-voice consent recording, live phrase-bank decision, PIN rotation + public flip (deadline today 23:59 IST).

**30 Nov 08:11 IST**
- Done since last check: nothing new (idle since 07:11; overnight plan complete, all work pushed).
- In progress: no LoRA training running (0 training processes; no stall/crash). Live backend healthy, live model v2.
- Blockers: user-side only: Vercel prod deploy of the merged UI, own-voice consent recording, live phrase-bank decision, PIN rotation + public flip (deadline today 23:59 IST).

**30 Nov 08:41 IST**
- Done since last check: nothing new (idle since 07:11; overnight plan complete, all work pushed).
- In progress: no LoRA training running (0 training processes; no stall/crash). Live backend healthy, live model v2.
- Blockers: user-side only: Vercel prod deploy of the merged UI, own-voice consent recording, live phrase-bank decision, PIN rotation + public flip (deadline today 23:59 IST).

**30 Nov 09:11 IST**
- Done since last check: nothing new (idle since 07:11; overnight plan complete, all work pushed).
- In progress: no LoRA training running (0 training processes; no stall/crash). Live backend healthy, live model v2.
- Blockers: user-side only: Vercel prod deploy of the merged UI, own-voice consent recording, live phrase-bank decision, PIN rotation + public flip (deadline today 23:59 IST).

**30 Nov 09:41 IST**
- Done since last check: nothing new (idle since 07:11; overnight plan complete, all work pushed).
- In progress: no LoRA training running (0 training processes; no stall/crash). Live backend healthy, live model v2.
- Blockers: user-side only: Vercel prod deploy of the merged UI, own-voice consent recording, live phrase-bank decision, PIN rotation + public flip (deadline today 23:59 IST).

**30 Nov 10:11 IST**
- Done since last check: nothing new (idle since 07:11; overnight plan complete, all work pushed; auto-resume window ended at 10:00).
- In progress: no LoRA training running (0 training processes; no stall/crash). Live backend healthy, live model v2.
- Blockers: user-side only: Vercel prod deploy of the merged UI, own-voice consent recording, live phrase-bank decision, PIN rotation + public flip (deadline today 23:59 IST).

**30 Nov 10:41 IST**
- Done since last check: nothing new (idle since 07:11; overnight plan complete, all work pushed).
- In progress: no LoRA training running (0 training processes; no stall/crash). Live backend healthy, live model v2.
- Blockers: user-side only: Vercel prod deploy of the merged UI, own-voice consent recording, live phrase-bank decision, PIN rotation + public flip (deadline today 23:59 IST).

**30 Nov 11:11 IST**
- Done since last check: nothing new (idle since 07:11; overnight plan complete, all work pushed).
- In progress: no LoRA training running (0 training processes; no stall/crash). Live backend healthy, live model v2.
- Blockers: user-side only: Vercel prod deploy of the merged UI, own-voice consent recording, live phrase-bank decision, PIN rotation + public flip (deadline today 23:59 IST).

**30 Nov 11:41 IST**
- Done since last check: nothing new (idle since 07:11; overnight plan complete, all work pushed).
- In progress: no LoRA training running (0 training processes; no stall/crash). Live backend healthy, live model v2.
- Blockers: user-side only: Vercel prod deploy of the merged UI, own-voice consent recording, live phrase-bank decision, PIN rotation + public flip (deadline today 23:59 IST).

**30 Nov 11:50 IST**
- Done since last check: merged UI deployed to Vercel production on the user's go-ahead (ankahi.dhruvtoocool.in serves the new bundle: phone-readable top-3, third-party voice label; / and /record 200; bundle still points at the current tunnel).
- In progress: no LoRA training running (no stall/crash). Live backend healthy, live model v2.
- Blockers: user-side only: demo video, own-voice consent recording (optional), live phrase-bank decision, PIN rotation + public flip (deadline today 23:59 IST).

**30 Nov 12:15 IST**
- Done since last check: **voice cloning on the site**: the consent form now records the reference in-page (4 prompted sentences in hi/en, playback, re-record, auto transcript; upload kept as fallback) and plays a synthetic sample after registering. **Talk: stock voice by default** when no voice is registered (Sarvam bulbul, labelled "stock voice, not a clone"; only text is sent). E2E in Edge with the public-domain LJSpeech test voice (then revoked): registered OK, XTTS sample intelligible, ECAPA 0.537 (vs 0.036 different speaker); stock Hindi transcribed exactly. 317 Python + 20 web tests pass. Merged (80e100d), live backend restarted and verified (no-voice speak → sarvam_stock).
- In progress: nothing; no LoRA training running.
- Blockers: Vercel production deploy blocked by the permission classifier: user to run `cd web; npx vercel@latest deploy --prod --yes`. Then demo video, PIN rotation + public flip.

**30 Nov 12:11 IST**
- Done since last check: nothing new since the in-page voice recording + stock-voice default landed (80e100d, live on the desktop backend).
- In progress: no LoRA training running (0 training processes; no stall/crash). Live backend healthy, live model v2.
- Blockers: production site (Vercel) still on the previous UI (no in-page recorder yet): user to run `cd web; npx vercel@latest deploy --prod --yes`. Then demo video, PIN rotation + public flip (deadline today 23:59 IST).

**30 Nov 12:25 IST**
- Done since last check: deployed to Vercel production (user: run deploys automatically from now on): ankahi.dhruvtoocool.in now has the in-page voice recorder + stock-voice default; bundle points at the current tunnel.
- In progress: nothing; no LoRA training running. Live backend healthy, live model v2.
- Blockers: user-side only: demo video, PIN rotation + public flip (deadline today 23:59 IST).

**30 Nov 12:41 IST**
- Done since last check: gave the user deck-ready statistics (TORGO per speaker, personal v1/v2 + nested estimate, components, rejected ideas, caveats) from RESULTS.md and docs/.
- In progress: no LoRA training running (0 training processes; no stall/crash). Live backend + production site healthy, live model v2.
- Blockers: user-side only: demo video; PIN rotation + public flip on the user's go-ahead (deadline today 23:59 IST).

**30 Nov 13:15 IST**
- Done since last check: **fixed "Give consent and register voice" doing nothing** (user report): no /voices request had reached the backend, because the form refused recordings over 30 s (natural reading with pauses) and showed the reason out of view. Now: silence trimmed per take, the first whole sentences that fit (<=28 s) are used, registration from >=8 s of speech, errors shown under the button, Safari-safe decode. E2E in Edge (Hindi, ~36 s raw): registered, XTTS sample, ECAPA 0.497; test voices revoked. Deployed to production + desktop.
- In progress: nothing; no LoRA training running.
- Blockers: none; user to re-record on the site (recordings from before the fix were only in that browser tab).

**30 Nov 13:25 IST**
- Done since last check: user is shutting the desktop down: everything committed and pushed (main + branch `overnight` in sync with GitHub); raw result JSONs from the overnight run copied into eval/results/30nov/ (statistics only). Not on GitHub by design: data/ (recordings, voices, adapters, TORGO), models/, .env, media/ demo videos (all local on the desktop).
- In progress: nothing; no LoRA training running.
- Blockers: while the desktop is off, the live site runs in cloud fallback (stock voice, no cloning).

**30 Nov 13:11 IST**
- Done since last check: nothing new; everything committed and pushed (main = origin/main) ahead of the desktop shutdown.
- In progress: no LoRA training running (0 training processes; no stall/crash). Desktop still up: backend healthy, live model v2.
- Blockers: none. Once the desktop is off, the site runs in cloud fallback; on restart, start backend + tunnel and update the site's backend URL.

**30 Nov 13:50 IST**
- Done since last check: desktop rebooted at 13:16 (user shutdown); brought the live stack back: Ollama, backend (local, live model v2), new quick tunnel, Vercel `VITE_API_BASE` updated + redeployed (bundle points at the new tunnel; in-page voice recorder still live), Auto-AVSR worker on :8020. Removed the overnight auto-resume task (plan finished).
- In progress: no LoRA training running (0 training processes; no stall/crash).
- Blockers: user-side only: demo video, own-voice registration on the site (optional), PIN rotation + public flip on the user's go-ahead (deadline today 23:59 IST).

**30 Nov 14:11 IST**
- Done since last check: the user registered their own voice on the site (self consent, 27.2 s, 13:13 IST) under user id "demo" (the site's default), so the in-page recorder fix works for a real user. Live stack healthy after the reboot (backend, tunnel, prod site 200).
- In progress: no LoRA training running (0 training processes; no stall/crash).
- Blockers: none. Note for the user: personal ASR v2 is on user id "dhruv", the voice is on "demo"; to use both, set Settings → User id = dhruv and register the voice there too (voices are not moved between ids, since consent is per id). Remaining: demo video, PIN rotation + public flip on go-ahead (deadline 23:59 IST).

**30 Nov 14:41 IST**
- Done since last check: nothing new (no site activity since the reboot; live stack healthy: backend, tunnel, prod 200).
- In progress: no LoRA training running (0 training processes; no stall/crash). Live model v2.
- Blockers: user-side only: demo video; optional voice re-registration under user id "dhruv"; PIN rotation + public flip on the user's go-ahead (deadline today 23:59 IST).

**30 Nov 15:11 IST**
- Done since last check: nothing new (no site activity; live stack healthy: backend, tunnel, prod 200).
- In progress: no LoRA training running (0 training processes; no stall/crash). Live model v2.
- Blockers: user-side only: demo video; optional voice re-registration under user id "dhruv"; PIN rotation + public flip on the user's go-ahead (deadline today 23:59 IST).

**30 Nov 15:41 IST**
- Done since last check: nothing new (no site activity; live stack healthy: backend, tunnel, prod 200).
- In progress: no LoRA training running (0 training processes; no stall/crash). Live model v2.
- Blockers: user-side only: demo video; optional voice re-registration under user id "dhruv"; PIN rotation + public flip on the user's go-ahead (deadline today 23:59 IST).

**30 Nov 16:11 IST**
- Done since last check: nothing new (no site activity; live stack healthy: backend, tunnel, prod 200).
- In progress: no LoRA training running (0 training processes; no stall/crash). Live model v2.
- Blockers: user-side only: demo video; optional voice re-registration under user id "dhruv"; PIN rotation + public flip on the user's go-ahead (deadline today 23:59 IST).

**30 Nov 16:41 IST**
- Done since last check: demo video prep: downloaded the user's 5 raw takes (Drive) into media/raw_takes (gitignored, originals untouched), transcribed them with our Whisper pipeline, mapped them to the script (PROOF narration, Hindi mumble, part of VOICE BANKING and WHAT'S NEXT covered; MAKE THEM FEEL IT, THE TURN, the post-playback line, ONLY YOU and two closing lines missing), checked the TORGO licence (academic/non-profit only, so TORGO audio will be muted with transcripts shown), found an honest male severe-speaker clip (M01) matching the 110→52 % card.
- In progress: no LoRA training running (0 training processes; no stall/crash). Live stack healthy (backend, tunnel, prod 200).
- Blockers: waiting on the user's re-recorded lines (or a go-ahead to build without them) before rendering media/final/ankahi_demo.mp4; PIN rotation + public flip on go-ahead (deadline 23:59 IST).

**30 Nov 17:11 IST**
- Done since last check: nothing new (no new takes received; still 5 in media/raw_takes).
- In progress: no LoRA training running (0 training processes; no stall/crash). Live stack healthy (backend, tunnel, prod 200).
- Blockers: demo video waits on the user's re-recorded lines or a go-ahead to build without them; PIN rotation + public flip on go-ahead (deadline 23:59 IST, ~6 h 50 min left).

**30 Nov 18:50 IST**
- Done since last check: **demo video rendered**: media/final/ankahi_demo.mp4 (local, not committed): 2:22.6, 1920x1080, 30 fps, H.264/AAC, -16.1 LUFS; real footage only (user's takes, real app screen recordings, webcam take); TORGO audio muted (academic licence) with waveform + transcript; captions checked against speech (median offset 0.19 s); music silent in the opening and during the cloned-voice playback. Build: scripts/build_demo_video.py.
- In progress: nothing; no LoRA training running.
- Blockers: user to review/upload the video; PIN rotation + public flip on go-ahead (deadline 23:59 IST).

**30 Nov 18:00 IST**
- Done since last check: demo video delivered: 720p preview (13 MiB) sent in chat; 1080p master at media/final/ankahi_demo.mp4 on the desktop (2:22.6, -16.1 LUFS, real footage only).
- In progress: no LoRA training running (0 training processes; no stall/crash). Live stack healthy (backend, tunnel, prod 200).
- Blockers: user to review and upload the video (optional: re-record THE TURN / "Not a robot voice" lines for a ~5-min re-render); PIN rotation + public flip on go-ahead (deadline 23:59 IST).

**30 Nov 18:45 IST**
- Done since last check: demo video v2 (2:36, -15.7 LUFS): standing takes from the "Helloo" folder (FEEL 165630, VOICE BANKING 170000 upright via -noautorotate, WHAT'S NEXT 170259 second attempt, end 170438); live Hindi = the user's vertical seated take (155210) as a portrait panel beside a real app replay of that take, one continuous recording; music removed, basic generated SFX (clicks, chime, whooshes). Product fix found while making it (d7c3dce): the router now consults the phrase bank even when ASR is confident and offers a clear, different bank match as option 2 with a confirm (tests pass, live backend restarted). Found: XTTS Hindi babbles on ~1 in 3 attempts (needs an output check + retry). 720p preview in chat, 540p in Drive.
- In progress: no LoRA training running.
- Blockers: user review of v2; PIN rotation + public flip on go-ahead (deadline 23:59 IST).

**30 Nov 18:41 IST**
- Done since last check: demo video v2 delivered (720p preview in chat, 540p in Drive "Helloo", 1080p master on the desktop); router phrase-bank fix live.
- In progress: no LoRA training running (0 training processes; no stall/crash). Live stack healthy (backend, tunnel, prod 200).
- Blockers: user review of v2; decision on the XTTS Hindi output check + retry (~20 min); PIN rotation + public flip on go-ahead (deadline 23:59 IST).

**30 Nov 19:13 IST**
- Done since last check: demo video v3 (2:36, -15.5 LUFS): pure black background, glass-style text cards/captions/labels (scripts/demo_text.py), TORGO speaker audible in the opening (user's decision; non-profit use, cited on screen). 720p preview in chat, 540p in Drive "Helloo", 1080p master on the desktop; build scripts pushed.
- In progress: no LoRA training running (0 training processes; no stall/crash). Live stack healthy (backend, tunnel, prod 200).
- Blockers: user review of v3; decision on the XTTS Hindi output check + retry; PIN rotation + public flip on go-ahead (deadline 23:59 IST, ~4 h 45 min left).

**30 Nov 19:41 IST**
- Done since last check: nothing new (waiting on the user's review of demo v3).
- In progress: no LoRA training running (0 training processes; no stall/crash). Live stack healthy (backend, tunnel, prod 200).
- Blockers: user review of v3; decision on the XTTS Hindi output check + retry; PIN rotation + public flip on go-ahead (deadline 23:59 IST, ~4 h 15 min left).

**30 Nov 20:11 IST**
- Done since last check: nothing new (waiting on the user's review of demo v3).
- In progress: no LoRA training running (0 training processes; no stall/crash). Live stack healthy (backend, tunnel, prod 200).
- Blockers: user review of v3; decision on the XTTS Hindi output check + retry; PIN rotation + public flip on go-ahead (deadline 23:59 IST, ~3 h 45 min left; public repo is a submission requirement).

**30 Nov 20:44 IST**
- Done since last check: demo video v4 (2:39, -15.6 LUFS) in the user's reference aesthetic: warm black with amber glow, bold tightly-tracked headlines, frosted glass cards/captions, cream pill button, centred layout, chapter chips; live demo now opens with the user's intro (161201) and the idle "working" time is cut. 720p in chat, 540p in Drive "Helloo", 1080p on the desktop; scripts pushed.
- In progress: no LoRA training running (0 training processes; no stall/crash). Live stack healthy (backend, tunnel, prod 200).
- Blockers: user review of v4; PIN rotation + public flip on go-ahead (required for submission; deadline 23:59 IST, ~3 h 15 min left); optional XTTS Hindi output check + retry.

**30 Nov 21:11 IST**
- Done since last check: nothing new (waiting on the user's review of demo v4 and the go-public decision).
- In progress: no LoRA training running (0 training processes; no stall/crash). Live stack healthy (backend, tunnel, prod 200).
- Blockers: PIN rotation + public flip on the user's go-ahead (required for submission; deadline 23:59 IST, ~2 h 50 min left); user review of v4; optional XTTS Hindi output check + retry.
