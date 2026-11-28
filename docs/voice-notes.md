# Voice notes (voice-engineer, M3)

Covers voice cloning (`ankahi/tts/`), consent (`ankahi/consent/`) and speaker similarity
(`ankahi/tts/similarity.py`). The numbers come from `scripts/tts_eval.py` and are stored in `logs/tts_eval.json`.
The evaluator writes the results; this file does not.

## Licences

- **XTTS v2 weights: Coqui Public Model License (CPML). Non-commercial only, and this covers outputs too.**
  We accepted it (`COQUI_TOS_AGREED=1`, set in `ankahi/tts/__init__.py`) on 2026-11-27 for a
  **non-commercial hackathon demo** at the user's explicit request. Do not use it for prizes with commercial
  terms, startups, paid pilots or government-funded deployments. No commercial licence can be bought (Coqui shut down in 2024).
  Licence text: `models/tts/xtts_v2/LICENSE.txt` and https://huggingface.co/coqui/XTTS-v2/blob/main/LICENSE.txt.
  Weights come from the `tts-hub/XTTS-v2` mirror, the same source coqui-tts 0.28 uses (about 1.9 GB, in `models/tts/xtts_v2/`).
- coqui-tts code (idiap fork, v0.28.0) is MPL-2.0.
- SpeechBrain ECAPA (`speechbrain/spkrec-ecapa-voxceleb`) is Apache-2.0. It is copied to `models/speechbrain/`.
- IndicF5 is MIT according to the HF model card. The GitHub repo has no LICENSE file. The model is gated (see below).

## Public test voices (not the user's voice)

All are stored in `data/public_voices/` (gitignored), next to a `.json` with attribution and transcript. Fetch them with
`scripts/tts_fetch_voices.py`, which streams only a few MB of parquet.

| Name | Source | Licence | Clip |
|---|---|---|---|
| `en_ljspeech.wav` (11.8 s) | LJSpeech-1.1, Keith Ito 2017 (https://keithito.com/LJ-Speech-Dataset/), via the HF mirror `MikhailT/lj-speech` | Public domain (the mirror card says CC-BY-4.0) | LJ001-0001 + LJ001-0002 joined; single female reader |
| `hi_fleurs.wav` (10.6 s) | Google FLEURS (Conneau et al. 2022), `google/fleurs` hi_in **test**, from the `refs/convert/parquet` branch | **CC-BY-4.0**: attribute "Google FLEURS" | sentence id **1666**, audio file **10107687492910459268.wav**, female speaker (FLEURS publishes no speaker id) |
| `ta_fleurs_ref.wav` (13.6 s) | Google FLEURS ta_in **test**, same parquet branch; fetched by `scripts/tts_fetch_ta_voices.py` | **CC-BY-4.0**: attribute "Google FLEURS" | sentence id **1771**, audio file **10151944176129497809.wav**, female; the IndicF5 reference. Impostors: `ta_fleurs_imp_f.wav` (id 1752, `10278812186982315493.wav`, female) and `ta_fleurs_imp_m.wav` (id 1792, `10015420708072669120.wav`, male) |

The hi and en voices are both female, so that impostor baseline is harder than it would be with a male/female pair.
Consent records `data/consent/public_en_ljspeech.json`, `public_hi_fleurs.json` and `public_ta_fleurs_ref.json` have
`speaker_is_user=false` and `purpose="test voice, public licence"`.

## Consent behaviour (hard rules)

- `ankahi.consent.grant(user_id, voice_owner_name, speaker_is_user, purpose)` writes `data/consent/<user_id>.json`.
  `get`, `is_valid(user_id, consent=None)` and `revoke(user_id)` are also provided.
- `register_voice` raises **PermissionError** in these cases:
  - the consent argument is None;
  - no consent record is stored;
  - the stored record is revoked;
  - the record belongs to another user;
  - the supplied record does not match the stored one (owner name and `granted_at`).

  The API layer must call `grant()` first. Registering never creates consent implicitly.
- `speak` re-reads the stored record on **every** call. It refuses before any model is loaded.
- `revoke(user_id)` / `revoke_voice(voice_id)` set `revoked_at` and **delete every `data/voices/<voice_id>/`
  owned by that user**: `ref.wav`, `ref.txt`, `meta.json` and the cached `xtts_latents.pt`. They also drop the latents held in memory.
  Consent is stored per user, so revoking one voice revokes all of that user's voices.
- Re-enabling a voice after revoking needs a fresh `grant()` and a fresh registration.
- User and voice ids must match `[A-Za-z0-9_.-]{1,64}`, which blocks path traversal.
- Every output is labelled synthetic:
  - `SpeakResult.synthetic` is always `True` (the pydantic `Literal[True]` rejects anything else).
  - Each WAV has a RIFF LIST/INFO chunk: `INAM=SYNTHETIC`, `ICMT="SYNTHETIC SPEECH: AI-generated voice clone (Ankahi); engine=…; voice_id=…"`, and `ISFT`.

## Engine settings

- hi and en use XTTS v2 through `TTS.api.TTS(model_path=models/tts/xtts_v2)`. Inference calls `model.inference(text, lang,
  gpt_cond_latent, speaker_embedding, temperature=0.7)`, with text splitting on for inputs over 150 characters. Output is 24 kHz mono PCM16.
- At registration the reference is checked (6-30 s after trimming leading and trailing silence) and peak-normalised.
  It is stored at 24 kHz. The XTTS conditioning latents are computed once and cached in `xtts_latents.pt`.
- Only one engine is resident at a time. Switching languages between XTTS and IndicF5 unloads the other engine (for IndicF5 that stops the worker process); `tts.unload()` frees VRAM.
- `timed("tts")` covers inference only, not model loading. `speak(..., seed=)` gives reproducible samples.
- Similarity is the cosine of ECAPA embeddings on audio resampled to 16 kHz. It runs on CPU by default
  (`ANKAHI_SIM_DEVICE=cuda` to change that).

### Windows workarounds (no lockfile changes)

1. **`six` missing**: coqui-tts 0.28 imports `six` (it only uses `six.string_types`) but does not declare it.
   `_six_shim()` registers a stub module when `six` is absent. The proper fix is to add `six` to dependencies (see QUESTIONS).
2. **torchcodec**: torchaudio 2.11 `load()` goes through torchcodec, which needs the FFmpeg *shared* DLLs. The
   winget FFmpeg is a static build, so `libtorchcodec_core*.dll` fails to load. XTTS's `load_audio` is
   replaced with a soundfile + librosa reader (our references are WAV).
3. **Symlinks (WinError 1314)**: `snapshot_download` into the HF cache failed. XTTS is downloaded with
   `local_dir=` instead. SpeechBrain uses `LocalStrategy.COPY`, which works on 1.1.2.

## IndicF5 (Tamil): working, separate venv (stretch goal; TTS/cloning demo only, no Tamil eval recordings)

Status 2026-11-29: installed, loads, clones a public Tamil voice, wired into `ankahi.tts` for `lang="ta"`.
**The Tamil output has not been listened to by a native speaker. Only speaker similarity was measured, not intelligibility or naturalness. Do not quote Tamil quality until someone has listened.**

### Licence and access
- `ai4bharat/IndicF5` is gated (`gated: auto`); the HF account behind `HF_TOKEN` in `.env` has access. The token is passed to the worker
  through its environment only (never on a command line, never logged).
- The HF model card says MIT; the GitHub repo has no LICENSE file. The terms of use require explicit permission for every cloned voice,
  which our consent record covers. Weights are about 1.4 GB (`models/hf/`); the vocoder is `charactr/vocos-mel-24khz`.

### Why a separate venv
`f5_tts` pins `transformers<4.50` and `numpy<=1.26.4`; the main venv needs transformers 4.57 for the ASR n-best. IndicF5 therefore runs in
`.venv-indicf5` (gitignored), as a persistent worker process. The main venv, `pyproject.toml` and `uv.lock` are untouched.

### Install (Windows, Python 3.11; log in `logs/indicf5_install.log`)
```
py -3.11 -m uv venv .venv-indicf5 --python 3.11
py -3.11 -m uv pip install --python .venv-indicf5/Scripts/python.exe torch torchaudio --index-url https://download.pytorch.org/whl/cu128
py -3.11 -m uv pip install --python .venv-indicf5/Scripts/python.exe git+https://github.com/AI4Bharat/IndicF5.git
py -3.11 -m uv pip install --python .venv-indicf5/Scripts/python.exe "transformers<4.50" "numpy<=1.26.4" "pyarrow<20" "datasets<4" python-dotenv
```
The plain install resolves `transformers` 5.x, which the model's remote code does not support, hence the explicit pins. The `pyarrow<20` and
`datasets<4` pins are needed because numpy 1.26 cannot import pyarrow 26, and datasets 4 needs a newer huggingface_hub than transformers 4.49 allows.
Resulting versions: torch 2.11.0+cu128, torchaudio 2.11.0+cu128, transformers 4.49.0, numpy 1.26.4, pyarrow 19.0.1, datasets 3.6.0,
huggingface-hub 0.36.2, f5-tts at IndicF5 commit 13f7c4d. Then:
```
py -3.11 -m uv run python scripts/tts_fetch_ta_voices.py     # public FLEURS ta_in test voices + consent record
py -3.11 -m uv run python scripts/tts_indicf5_eval.py        # smoke test + similarity -> logs/tts_indicf5_eval.json
```

### Integration
- `ankahi/tts/indicf5_worker.py` runs under `.venv-indicf5` (stdlib imports only at module level; the model stack is imported lazily; it never imports `ankahi`).
  Protocol: UTF-8 JSON lines, one request on stdin and one response on stdout (`load`, `synth`, `ping`, `shutdown`). The real stdout is
  reserved for the protocol; library prints go to stderr (`logs/indicf5_worker.log`). Audio comes back as base64 PCM16 at 24 kHz.
- `ankahi/tts/indicf5.py` is the client: it starts the worker lazily, reuses it, restarts it after a crash (and retries the request once after reloading),
  kills it on timeout (`LOAD_TIMEOUT_S=900`, `SYNTH_TIMEOUT_S=120`), and stops it in `tts.unload()` (so only one TTS engine holds the GPU).
- `speak(text, "ta", voice_id)` keeps every consent check: consent is re-read on every call, again right before the reference path is handed
  to the worker, and the worker never caches the reference (it re-reads the path on each request). It returns `engine="indicf5"`, `synthetic=True`,
  the SYNTHETIC WAV tag and `timing` (synthesis only, model load excluded). `tts.last_worker_info` holds the worker stats (synth_ms, peak VRAM).
- If `.venv-indicf5` or `HF_TOKEN` is missing, `speak(..., "ta", ...)` raises `NotImplementedError` with the install steps.
- `register_voice(..., for_langs=("ta",))`: requires a non-empty `ref_text` and a reference of at most 15 s (a Tamil-only voice also skips the XTTS latent precompute).
  Without `for_langs` the behaviour is unchanged, but `speak(..., "ta")` still refuses a voice that has no stored transcript.
- Privacy detail: `f5_tts` writes a trimmed copy of the reference to a temp file and never deletes it. The worker redirects `tempfile` to a private
  directory that is emptied after every request and removed on exit, so revoking a voice leaves no copy in `%TEMP%`.

### Windows workarounds (inside the worker)
1. torchaudio 2.11 `load()` needs torchcodec plus FFmpeg shared DLLs; `torchaudio.load` is replaced with a soundfile reader (same fix as for XTTS).
2. The remote model code wraps both networks in `torch.compile`; with no triton/MSVC on this machine `torch._dynamo.config.suppress_errors=True` makes it fall back to eager.

### Results (2026-11-29, RTX 4070 Ti SUPER, `logs/tts_indicf5_eval.json`)
Reference: Google FLEURS ta_in test, sentence id 1771, audio file `10151944176129497809.wav`, female, 13.6 s, CC-BY-4.0 (attribute "Google FLEURS");
exact transcript from the FLEURS `raw_transcription`. Impostors: FLEURS ta_in female (id 1752, `10278812186982315493.wav`) and male (id 1792, `10015420708072669120.wav`).
Samples: `data/tts_samples/ta_01.wav`, `ta_03.wav`, `ta_09.wav` (prompts.csv ta 01, 03, 09). **n = 3 sentences, one reference voice.**

| Measure | Value |
|---|---|
| Cold start (worker spawn + model load, weights already on disk) | 10.6 s |
| Warm synthesis per sentence | 4.8 s, 4.8 s, 6.5 s (mean 5.4 s) for 3.2 s, 3.3 s, 7.7 s of audio |
| Real-time factor | mean 1.28 (1.53, 1.47, 0.84): short sentences are slower than real time |
| Peak VRAM (torch allocated, worker) | 1.46 GB (reserved 1.5 GB) |
| ECAPA cosine, synth vs own reference | mean 0.79 (0.77, 0.79, 0.81) |
| vs same-gender impostor (other FLEURS female) | mean 0.18 (real ref vs that impostor: 0.19) |
| vs cross-gender impostor (FLEURS male) | mean 0.10 (real ref vs that impostor: 0.12) |

- Similarity is much higher than XTTS got on hi/en (0.42), and the impostor scores match the real-vs-real baseline. Part of the margin is that the
  reference clip is conditioned on directly (F5 prompt continuation), so it can be high even if the speech content is wrong.
- Latency does not meet the 3 s end-to-end budget for Tamil: about 5 s per short sentence (32 flow steps, eager mode, and the 13.6 s reference is part of every
  forward pass). A shorter reference (6-8 s) or fewer flow steps would help; not tuned. The backend was serving a live session at the same time, so the GPU was shared.

### Limitations
- **No native-speaker listen check yet** (see above). Listen for dropped or repeated words, wrong retroflex sounds and odd prosody on the three samples.
- The reference must be at most 15 s with an exact matching transcript; `f5_tts` clips longer audio but not the text.
- The Tamil path is a stretch goal for the demo (TTS only); there are no Tamil ASR eval recordings.
- Placeholders such as `{PERSON}` in prompts.csv must be filled in before synthesis.
- The first call after a worker start reloads the model (about 10 s), and the first synthesis after that is slower (warm-up 5.4 s in the run above).
- Tests: `tests/test_tts.py` uses a fake worker (no GPU) for the protocol, consent, crash restart, timeout and error handling, plus a GPU-marked real IndicF5 test
  (skipped if `.venv-indicf5`, `HF_TOKEN` or the FLEURS Tamil reference is missing).

## Last eval (2026-11-27, RTX 4070 Ti SUPER, shared GPU)

The full details are in `logs/tts_eval.json`, and the samples are in `data/tts_samples/` (each WAV is tagged synthetic).

- ECAPA cosine, synthetic speech vs its own reference: **mean 0.42** (en_ljspeech 0.43, hi_fleurs 0.41; hi_fleurs speaking Hindi 0.52).
  Against the impostor reference: **mean 0.06**. Real reference A vs real reference B: 0.076.
- The weakest case is the hi_fleurs voice speaking English (mean 0.30, one sample at 0.11), because the voice crosses languages.
- Warm XTTS latency per sentence:
  - mean 987 ms, median 839 ms, max 1.93 s;
  - RTF 0.27 (en about 0.35-0.68 s, hi about 1.0-1.9 s).
- VRAM: torch peak 2.1 GB for XTTS. ECAPA runs on CPU.
- Hindi outputs run 3.7-6.7 s for short sentences. Some may contain extra or garbled speech. Have a person listen before quoting quality.
