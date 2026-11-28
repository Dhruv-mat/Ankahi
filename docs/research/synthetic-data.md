# Synthetic damaged-speech data: noise, Sarvam TTS, Sarvam terms (verified 2026-11-29)

## 1. Background noise

No hospital-ward corpus with a clean permissive licence was found (Freesound hospital clips not checked per clip: could not verify). Closest: corridor + cafeteria + office babble.

| Source | URL | Size | Licence | Verdict |
|---|---|---|---|---|
| DEMAND (Thiemann, Ito, Vincent 2013) | https://zenodo.org/records/1227121 | 7.4 GB total; 16 kHz zips 78-130 MB each | Zenodo "Rights" says CC BY 4.0; description text says CC BY-SA 3.0. Inconsistent: attribute and treat as CC BY(-SA). Commercial use allowed either way. | ADOPT (primary) |
| MUSAN noise (Snyder, Chen, Povey 2015, arXiv:1510.08484) | https://openslr.org/17/ ; HF mirror https://huggingface.co/datasets/FluidInference/musan | OpenSLR musan.tar.gz ~11 GB (music+speech+noise, no noise-only split); HF mirror says 585 MB total | CC BY 4.0 / public domain, per-folder LICENSE files, no NC | ADAPT (secondary, extra variety) |
| WHAM!, ESC-50, FSD50K | not checked | | WHAM! is reported CC BY-NC (could not verify); ESC-50 is CC BY-NC | REJECT unless verified |

**Primary: DEMAND 16 kHz zips** (about 350 MB for four):
- https://zenodo.org/records/1227121/files/OHALLWAY_16k.zip (77.9 MB, corridor)
- .../PCAFETER_16k.zip (107.4 MB, cafeteria babble)
- .../OOFFICE_16k.zip (89.0 MB), .../OMEETING_16k.zip (82.7 MB)
(Optionally PRESTO_16k, restaurant, 111 MB, for heavier babble.)
Each zip has 16 mono channel WAVs of ~5 min, 16 kHz. Filter: use OHALLWAY + PCAFETER as "ward corridor/crowd", OOFFICE/OMEETING as "quiet ward"; pick one channel (e.g. ch01) per file, or random channels for variety; cut random 30 s windows; mix at SNR 5-20 dB; hold out windows for eval vs adapter-train to avoid leakage.
Attribution: "Noise from DEMAND (Diverse Environments Multichannel Acoustic Noise Database), Thiemann, Ito & Vincent, 2013, Zenodo doi:10.5281/zenodo.1227121, CC BY 4.0."

## 2. Sarvam Bulbul TTS (docs.sarvam.ai, https://docs.sarvam.ai/api-reference-docs/text-to-speech/convert)

- Models: `bulbul:v3` (default if omitted, 37 speakers), `bulbul:v4-flash` (200+ personas named `<name>_<lang>_<style>`, default `shubh_enhi_ads`). Speakers are NOT shared between models; mismatch gives 400 listing valid ones. Speaker is case-sensitive.
- v3 speakers: shubh, aditya, ritu, priya, neha, rahul, pooja, rohan, simran, kavya, amit, dev, ishita, shreya, ratan, varun, manan, sumit, roopa, kabir, aayan, ashutosh, advait, anand, tanya, tarun, sunny, mani, gokul, vijay, shruti, suhani, mohit, kavitha, rehan, soham, rupali.
- Language restriction: docs state both models accept all 11 language codes (incl. hi-IN, en-IN, ta-IN); no per-speaker language list found for v3, so any v3 speaker works for hi/en/ta (quality per speaker per language not verified; v4-flash personas encode language in the name).
- Max `text`: 2,500 chars (v3 doc page). Sample rates: 8000, 16000, 22050 (default), 24000, 32000, 44100, 48000 (REST); streaming only 8k/16k/22.05k/24k. Use 16000 for ASR data.
- Params: pace 0.5-2.0 (1.0), pitch -0.5-0.5 (0), loudness 0.1-2.5 (1.0), temperature 0.01-1.0 (0.6), `output_audio_codec` (wav default; mp3, linear16, mulaw, alaw, opus, flac, aac), `enable_preprocessing` bool, `dict_id`, `enable_cached_responses` (beta).
- Rate limit (REST): 60 req/min pay-as-you-go, 200 Pro, 1000 Growth; 429 on exceed, retry 503 with backoff (https://docs.sarvam.ai/api-reference-docs/ratelimits).
- Price (https://www.sarvam.ai/api-pricing): v3 INR 30 per 10K chars (pay-go); v4-flash INR 20 per 10K chars.
- Request:
```
POST https://api.sarvam.ai/text-to-speech
api-subscription-key: <key>
Content-Type: application/json
{"text":"...","language_code":"hi-IN","model":"bulbul:v3","speaker":"shubh","pace":1.0,"speech_sample_rate":16000,"output_audio_codec":"wav"}
```
Response 200: `{"request_id": "...", "audios": ["<base64 wav>"]}`; decode `audios[0]`.

## 3. Sarvam terms (https://www.sarvam.ai/terms-of-service)

NOT silent, and it is a red flag. Section 10.5(a) prohibits using the Offerings or any "output or other information received or derived from the Offerings" to "develop, train, test, fine-tune or otherwise improve any machine learning algorithm" or to build competing products, "except as expressly permitted by us in writing". (Paraphrase from fetched summary; verify wording on the live page.) This covers training AND testing, so using TTS output for our ASR adapters and even as evaluation data is prohibited absent written permission; non-commercial status does not exempt it. Also s10.2 bars commercially exploiting audio Output standalone; s17.4 assigns output rights to the user "to the extent possible".
Recommendation: get written permission (email Sarvam) or use another TTS (e.g. XTTS v2 / IndicF5 / Piper / MMS-TTS, licences to check) for the synthetic set. Not legal advice.

## Decision (29 Nov 2026, user)
- Sarvam ToS v2.0 §10.5(a), verified verbatim on https://www.sarvam.ai/terms-of-service (effective 29 Jul 2026): "you must not … use the Offerings, or any content, data, output or other information received or derived from the Offerings, to directly or indirectly develop, train, test, fine-tune or otherwise improve any machine learning algorithm or artificial intelligence system … except as expressly permitted by us in writing". No research/non-commercial/benchmark exception.
- Therefore: **Bulbul TTS is NOT used for the synthetic dataset.** Synthetic speech comes from **AI4Bharat Indic Parler-TTS (Apache-2.0)**.
- The Sarvam STT baseline stays as an informal comparison column with a caveat footnote; Sarvam outputs are never used to train, tune or select our models.
- §17.5: Sarvam may use inputs/outputs to train its own models (subject to its privacy policy/consent), which is a privacy consideration for cloud fallback with real patients.

## 4. Build notes: Indic Parler-TTS and DEMAND as used (29 Nov 2026)

- **Indic Parler-TTS** (`ai4bharat/indic-parler-tts`, verified on the HF model page): licence Apache-2.0; repo is **gated** (`gated: auto`, sharing HF username + email with the authors; the account must click "Agree and access repository" once on the model page, no manual review). Languages: 20 Indic languages + English incl. hi, ta, en. Speakers on the card: English Thoma, Mary, Swapna, Dinesh, Meera, Jatin, Aakash, Sneha, Kabir, Tisha, Chingkhei, Thoiba, Priya, Tarun, Gauri, Nisha, Raghav, Kavya, Ravi, Vikas, Riya (recommended: Thoma, Mary); Hindi Rohit, Divya, Aman, Rani (recommended Rohit, Divya); Tamil Kavitha, Jaya (recommended Jaya). So the card lists only 4 Hindi and 2 Tamil named speakers. Install per the card: `pip install git+https://github.com/huggingface/parler-tts.git`, which pins `transformers==4.46.1`; separate venv `.venv-parler` (torch 2.11+cu128, parler-tts 0.2.2). The card notes a successor, Indic-Speak (not evaluated here).
- **DEMAND** (Thiemann, Ito & Vincent 2013, doi:10.5281/zenodo.1227121): Zenodo API lists licence `cc-by-4.0`, the description text says CC BY-SA 3.0; both recorded, attributed. Downloaded the 16 kHz zips of OHALLWAY, PCAFETER, OOFFICE, OMEETING (350 MB) to `data/synthetic/noise/demand/` (gitignored). Attribution: "Noise from DEMAND (Diverse Environments Multichannel Acoustic Noise Database), Thiemann, Ito & Vincent, 2013, Zenodo doi:10.5281/zenodo.1227121, CC BY 4.0 (record text: CC BY-SA 3.0)". Mixtures are derivative material; the noise itself is not redistributed.
- Pipeline scripts: `scripts/synth_tts_parler.py`, `scripts/synth_degrade.py`, `scripts/synth_manifest.py`, `scripts/synth_dataset_check.py`, `scripts/synth_asr_sanity.py`, shared `scripts/synth_common.py`.
- Everything under `data/synthetic/` is SYNTHETIC; never use it for headline metrics.
- **Outcome (29 Nov 2026):** the Indic Parler-TTS gate stayed closed for the token's HF account (403 for 15+ min after the user reported accepting; possibly accepted on another account). Fallback used: English with `parler-tts/parler-tts-mini-v1` (Apache-2.0, ungated; Jon, Lea, Gary, Jenna, Mike, Laura); Tamil with IndicF5 cloning 6 public FLEURS ta_in train voices via `ankahi.tts.speak` with per-voice consent records (ids in data/synthetic/README.md). Hindi pending: `speak(.., "hi")` routes to XTTS v2 (CPML, non-commercial), not used for this dataset without a decision. 504 en and 486/505 ta clean clips (19 ta rejected by the cut-off-end check, logged in data/synthetic/clean_failures.jsonl).
