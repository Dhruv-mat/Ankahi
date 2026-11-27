# Ankahi: research verification (Phase 0)

Every paper, repo and model from the original brief was checked against primary sources on 27 Nov 2026.
Detailed notes (citations, licences, sizes, quotes):
- [research/asr.md](research/asr.md): ASR, personalisation, datasets, Sarvam
- [research/correction-vision-voice.md](research/correction-vision-voice.md): LLM correction, vision, voice cloning, similarity
- [research/agent-architecture.md](research/agent-architecture.md): Anthropic agent guidance and the subagent format

**Broken links:** no dead project links. Two minor defects: `coqui.ai/cpml` (licence page) returns 404, and the Gramvaani benchmark link in the Vistaar README is malformed markdown.
**Citation corrections:** see the "Claim holds?" column. The important ones are Vistaar vs large-v3, MONA LISA's "LISA" expansion, the XTTS language count, and Whisper n-best behaviour.

## Summary table

| # | Item | Exists | Claim holds? | Licence | Verdict |
|---|---|---|---|---|---|
| 1 | Shor et al., *Personalizing ASR for Dysarthric and Accented Speech with Limited Data*, Interspeech 2019 (Project Euphonia) | yes | **Partly.** 62% relative WER gain for ALS speech, 35% for accented speech. 5 min of data gives ~71% of the gain, 10 min ~80%. Models were RNN-T/LAS, not Whisper. Fine-tuning encoder-side layers worked best. | paper | **ADOPT** as rationale for 5-min per-user personalisation |
| 2 | TORGO (Rudzicz et al., 2012, LDC2012S02) | yes | yes. 8 dysarthric + 7 control speakers, 2 mic types | academic / non-profit only | **ADAPT**: use the HF mirror `abnerh/TORGO-database` (1.56 GB) instead of the 9.6 GB original; build a speaker-held-out split |
| 3 | huggingface/peft + HF "Fine-Tune Whisper" blog + PEFT int8 Whisper notebook | yes | yes. Whisper modules `q_proj, k_proj, v_proj, out_proj, fc1, fc2`; PEFT has no default Whisper mapping, so pass `target_modules` explicitly | Apache-2.0 | **ADOPT** for M5 lite |
| 4 | AI4Bharat Vistaar / IndicWhisper | yes | **Partly.** IndicWhisper is a **whisper-medium** fine-tune (HF format). The paper does *not* compare with large-v3, which came later. Reported avg WER: hi ~13.6, ta ~25.3 | MIT | **ADOPT** for hi/ta; we run the hi/ta vs large-v3 benchmark ourselves in M1 |
| 4b | AI4Bharat IndicConformer | yes | no n-best / beam output, gated | n/a | **REJECT** (no n-best) |
| 5 | transformers Whisper `generate(num_beams, num_return_sequences, output_scores)` | yes | **No, as stated.** `WhisperForConditionalGeneration.generate` returns *identical copies* of the top beam (reproduced on 4.57.6). Calling generic `GenerationMixin.generate` with explicit decoder prompt ids gives distinct hypotheses + `sequences_scores`. Only for clips ≤ 30 s | Apache-2.0 | **ADAPT**: use the generic generate path; utterances are short anyway |
| 6 | SYSTRAN/faster-whisper v1.2.1 | yes | no n-best exposed. Windows needs CUDA 12 + cuDNN 9 | MIT | **REJECT** for the main path (maybe a top-1 speed baseline later) |
| 7 | openai/whisper-large-v3 / large-v3-turbo | yes | large-v3 ~10 GB VRAM with beams, turbo ~6 GB | MIT | **ADOPT turbo** for English (and as LoRA base); large-v3 only as a hi/ta benchmark comparison |
| 8 | Chen et al., *HyPoradise*, NeurIPS 2023 Datasets & Benchmarks (arXiv:2309.15701) | yes | yes. Top-5 n-best -> LLM. Example (CHiME-4): top-1 11.1%, oracle 9.1%, LLM-corrected 6.6%. **Caveat:** on clean audio the LLM can slightly *hurt* | MIT (code/data) | **ADOPT** prompt format and the oracle/top-1/corrected reporting |
| 9 | Benster et al., *A Cross-Modal Approach to Silent Speech with LLM-Enhanced Recognition* (MONA LISA), arXiv:2403.05583, Stanford | yes | **Partly.** LISA = "**LLM Integrated Scoring Adjustment**". The LLM chooses among n-best hypotheses rather than rewriting freely. Preprint, no venue | preprint | **ADAPT** as the conservative `select` mode |
| 10 | Gaddy & Klein, EMNLP 2020 (Best Paper) + ACL 2021; dgaddy/silent_speech | yes | yes | MIT | **REJECT** for this build (needs EMG); cite as future work |
| 11 | Kapur et al., *AlterEgo*, IUI 2018 (MIT Media Lab) | yes | yes | paper | background / future work |
| 12 | MediaPipe Face Landmarker (google-ai-edge/mediapipe 1.2.3) | yes | yes. Use the **Tasks** API (`mp.solutions.face_mesh` removed). Lips 13/14 + 78/308 or the `jawOpen` blendshape. Windows wheels for Py 3.11. Runs in browser via `@mediapipe/tasks-vision` | Apache-2.0 | **ADOPT**, VAD runs in the browser |
| 13 | AV-HuBERT (Shi et al., ICLR 2022) | yes | yes, but the repo is archived, English-only, needs fairseq + Py 3.8 | **non-commercial** | **REJECT** |
| 14 | XTTS (Casanova et al., Interspeech 2024) + idiap/coqui-ai-TTS (`pip install coqui-tts` 0.28.0) | yes | **Partly.** Paper: 16 languages; v2 release: 17. **Hindi yes, Tamil no.** Needs ~6 s of reference minimum (we use 10-30 s) | code MPL-2.0; **weights CPML: non-commercial, including outputs** | **ADOPT** for hi/en; disclose the licence in the deck |
| 15 | AI4Bharat IndicF5 (HF `ai4bharat/IndicF5`, gated) | yes | yes. Tamil supported; clones from reference audio **+ its transcript**. ~1.4 GB, ~3-4 GB VRAM | MIT on the HF card only, no LICENSE file in the GitHub repo | **ADOPT** for ta (accept the HF gate) |
| 15b | Indic Parler-TTS | yes | cannot clone voices | Apache-2.0 | **REJECT** for cloning |
| 16 | SpeechBrain ECAPA (`spkrec-ecapa-voxceleb`) / Resemblyzer | yes | yes. ECAPA hits WinError 1314 (symlinks) unless Windows Developer Mode is on | Apache-2.0 | **ADOPT ECAPA**, Resemblyzer as fallback |
| 17 | Sarvam AI | yes | **Name change:** "saarika" is gone from the STT docs. Current models are **saaras:v4** (STT) and **bulbul:v3** (TTS); `sarvam-m` LLM. hi/ta/en-IN supported. ₹100 free credit, then ~₹0.49/min STT and ~₹2-3 per 1k characters TTS. No n-best | commercial API | **ADAPT** as the fallback only |

## Decisions this forces

1. **n-best:** bypass Whisper's own `generate()` and call `GenerationMixin.generate` with explicit decoder prompt ids. Cap utterances at 30 s (short-utterance AAC use, so that's fine).
2. **ASR models:** IndicWhisper (medium) for hi/ta and whisper-large-v3-turbo for en, both HF transformers. M1 benchmarks IndicWhisper against large-v3 on the user's hi/ta clips.
3. **Correction:** two modes, `select` (LISA-style) and minimal `edit` (HyPoradise-style). Because of the HyPoradise caveat, we report whether correction *hurts* on cleaner clips.
4. **Voice:** XTTS v2 for hi/en and IndicF5 for ta. The CPML non-commercial licence goes on a deck slide and in the README.
5. **TORGO:** HF mirror subset only; never the 9.6 GB original.
6. **Reporting:** follow HyPoradise with three numbers per condition: top-1, oracle n-best, corrected.

## Downloads (none over 5 GB individually)
| Item | Size |
|---|---|
| PyTorch CUDA wheels | ~2.5 GB |
| IndicWhisper hi | 4.26 GB zip (just under the limit) |
| IndicWhisper ta | 1.41 GB |
| whisper-large-v3 (benchmark only) | ~3.1 GB |
| whisper-large-v3-turbo | ~1.6 GB |
| Gemma-3-12B Q4 (Ollama) | ~8 GB **(over 5 GB, approved by the user in Phase 0 Q&A)** |
| XTTS v2 | ~1.9 GB |
| IndicF5 | ~1.4 GB |
| TORGO HF mirror | 1.56 GB |
