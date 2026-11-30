# Demo replay recordings (item 4, 30 Nov ~06:00)

Recorded in the real app (branch `overnight` build, backend on :8001 from the worktree) with `scripts/demo_record.mjs`:
system Edge driven by Playwright, the clip replayed through the browser's fake microphone (the normal hold-to-talk →
upload → ASR → correction → top-3 → speak path), 1920×1080 H.264 + AAC (input clip and spoken reply muxed in).
Files: `media/demo_raw/<scenario>/<scenario>.mp4` (+ screenshots, responses.json). **Not committed** (gitignored).

| # | File | Input | Base model heard | Ankahi | Notes |
|---|---|---|---|---|---|
| a | `a_torgo_f01/a_torgo_f01.mp4` (34 s) | TORGO F01 (severe dysarthria), "Usually minus several buttons", unseen test prompt | "You're going to buy several buckets." | **"usually minus several buttons"** (exact) | Ankahi = demo user `TORGO_F01`: v2 recipe on 5 min of F01 only |
| b | `b3_saans_phrasebank/b3_saans_phrasebank.mp4` (39 s) | phrase bank pb04 take 2 (mumbled), "साँस लेने में तकलीफ़ हो रही है" | "स्वस्थ रहने में हुई सफ़्फ़ेव और बढ़ी है" | **"साँस लेने में तकलीफ़ हो रही है"** (exact, via the phrase bank), then spoken | Bank enrolled with take 1 only (demo-only index `data/phrasebank_index_demo/dhruv`), so the replayed take is not in the bank. Spoken in the consented **public** Hindi test voice: the user's own voice has no ConsentRecord yet (consent not bypassed); caption + UI say so |
| c | `c3_name_vocab/c3_name_vocab.mp4` (28 s) | phrase bank pb01 take 2 (mumbled), "Hello, my name is Dhruv Mathur" | "Hello, my name is Joe Walter." | **"Hello, my name is Dhruv Mathur."** | Ankahi run has "Dhruv Mathur" in Settings → Personal vocabulary (a user types their name once); base run has none |

Also kept for honesty (not for the video): `b_saans_hi` (the acted-slurred eval clip of the same "saans" sentence:
Ankahi wrong, none of the top 3 right) and `c_name_hi` (held-out Hindi "मेरा नाम ध्रुव माथुर है": base and Ankahi both
wrong). Without the personal vocabulary, the English name take also fails ("Luke Walter"). `b_phone_check` = the
414 px layout with real candidates (item 6 check).

Live-system note: the live backend (:8000) has **no enrolled phrase bank** (`data/phrasebank_index` does not exist),
so on the live site the phrase-bank route never fires. Enrolling it is a one-command product decision for the user
(enrol take 1+2 of each phrase into `data/phrasebank_index/dhruv`), not done overnight.

UI fix found while recording (branch): a third-party (consented, not the speaker's own) voice was labelled "your cloned
voice"; it now says "cloned voice of <owner>, with their consent", and a missing server label no longer wipes the stored
owner label.

To re-record: start the worktree backend on :8001 (with `ANKAHI_PHRASEBANK_DIR=data/phrasebank_index_demo`), export
`ANKAHI_API_TOKEN` from `.env`, `node scripts/demo_record.mjs media/demo_raw/scenarios.json` (scenarios*.json there).
