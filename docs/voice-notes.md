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

Both voices are female, so the impostor baseline is harder than it would be with a male/female pair.
Consent records `data/consent/public_en_ljspeech.json` and `public_hi_fleurs.json` have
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
- Only one engine is resident at a time. Switching languages between XTTS and IndicF5 unloads the other engine; `tts.unload()` frees VRAM.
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

## IndicF5 (Tamil): BLOCKED

- `ai4bharat/IndicF5` has `gated: "auto"`. Without a token, `resolve/main/config.json` returns **401**. No `HF_TOKEN` is set,
  so we did not try to get around the gate.
- To unblock: the user accepts the conditions at https://huggingface.co/ai4bharat/IndicF5 and adds `HF_TOKEN=` to `.env`.
- The code path is in place in `ankahi/tts/__init__.py` (`_load_indicf5`, and the `ta` branch of `speak`):
  - it loads `AutoModel.from_pretrained(..., trust_remote_code=True, token=HF_TOKEN)` and calls `model(text, ref_audio_path, ref_text)` at 24 kHz;
  - the reference transcript (`ref_text`) is required at registration.

  Until it is unblocked, `speak(..., "ta", ...)` raises `NotImplementedError` with these instructions.
- Extra dependencies come from `pip install git+https://github.com/ai4bharat/IndicF5.git` (package `f5_tts`):
  - packages: cached_path, ema_pytorch, hydra-core, jieba, pypinyin, pydub, torchdiffeq, transformers_stream_generator, vocos, wandb, x_transformers, matplotlib, click, tomli;
  - **requirements.txt pins `numpy<=1.26.4` and `transformers<4.50`**, which conflicts with our transformers 4.57 pin (needed for ASR n-best). Expect to need a **separate venv** for IndicF5, or an unpinned install that we test ourselves.
- Licence: MIT on the HF card; the GitHub repo has no LICENSE file. The terms of use require explicit permission for every cloned voice.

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
