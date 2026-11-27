# Ankahi research notes: LLM correction, visual VAD, voice cloning

Checked 2026-11-27 against arXiv, ACL Anthology, ICLR, GitHub, Hugging Face, PyPI and npm.
Verdicts assume a solo 3-day build on Windows 11, an RTX 4070 Ti Super (16 GB) and Python 3.11.

Legend: Claim = does the source say what we said it says (yes / partly / no). Verdict = ADOPT / ADAPT / REJECT.

---

## 1. HyPoradise (n-best -> LLM correction)

- **Citation (verified):** Chen Chen, Yuchen Hu, Chao-Han Huck Yang, Sabato Marco Siniscalchi, Pin-Yu Chen, Eng Siong Chng. "HyPoradise: An Open Baseline for Generative Speech Recognition with Large Language Models". NeurIPS 2023, **Datasets and Benchmarks Track**. arXiv:2309.15701.
- **URLs:** https://arxiv.org/abs/2309.15701 (works); code https://github.com/Hypotheses-Paradise/Hypo2Trans (MIT); dataset https://huggingface.co/datasets/PeacefulData/HyPoradise-v0 (has a separate legal agreement).
- **Claim:** yes. It exists and says what we said.
- **Setup:** top-5 hypotheses after removing duplicates, taken from beam search (beam 60) on WavLM and Whisper-Large. Correction is done two ways: in-context learning with GPT-3.5, and fine-tuned or LoRA LLaMA ("H2T").
- **Oracle vs top-1 gap (from the paper):**
  - LibriSpeech test-clean: 1-best 1.8%, n-best oracle (o_nb) 1.0%, compositional oracle (o_cp) 0.6%.
  - test-other: 1-best 3.7%, o_nb 2.7%, o_cp 1.6%.
  - CHiME-4: 1-best 11.1%, o_nb 9.1%, H2T-LoRA 6.6% (40.5% relative reduction). This beats the re-ranking upper bound.
  - On clean LibriSpeech the fine-tuned LLM barely helps (1.7%), and on test-other it slightly hurts (3.8%).
- **Prompt template (ICL)** to reuse:
  > "Below is a best-hypothesis transcribed from an automatic speech recognition system. Write a response to predict the true transcription using tokens from other-hypotheses. ### best-hypothesis: {1} ### other-hypothesis: {2..5} ### Response:"
- **Takeaways for Ankahi:**
  - Feed Whisper's top-5 (deduplicated) as "best plus others".
  - Generative correction can recover tokens that appear in no hypothesis (the paper's example is "xinnepec" -> "Sinopec"). That is good for dysarthric speech but also a risk of hallucination.
  - Gains are largest when the baseline WER is high (noisy or atypical speech, which is our case) and can be negative when it is already low. So gate the LLM on Whisper confidence, or show the raw text next to the corrected text.
  - Few-shot examples help.
- **Verdict: ADOPT** the prompt pattern and the n-best format with an API or local LLM. Do not train H2T.

## 2. MONA LISA (Benster et al.)

- **Citation (verified):** Tyler Benster, Guy Wilson, Reshef Elisha, Francis R. Willett, Shaul Druckmann. "A Cross-Modal Approach to Silent Speech with LLM-Enhanced Recognition". arXiv:**2403.05583** (correct ID), March 2024, cs.HC. Stanford. It is an arXiv preprint; I found no peer-reviewed venue.
- **URLs:** https://arxiv.org/abs/2403.05583 (works); code https://github.com/tbenst/silent_speech (MIT on GitHub; the arXiv paper itself is CC BY 4.0).
- **Claim:** partly. **Correction:** LISA stands for "LLM **Integrated Scoring Adjustment**", not "LLM integrated speech recognition". MONA stands for "Multimodal Orofacial Neural Audio".
- **How LISA works:**
  - An ensemble of 10 MONA models each produces beam-search hypotheses (4-gram LM; beam 150 during training, 5000 at inference).
  - The LLM receives the candidates, listed from most to least likely, and **selects** the most accurate, contextually and grammatically correct one. It does **not** freely rewrite.
  - LLMs tried: gpt-3.5-turbo-16k, gpt-4-0125-preview, and GPT-3.5 fine-tuned on about 100 validation examples. The fine-tuned GPT-3.5 was best.
- **Results:** Gaddy silent EMG WER 28.8% -> 12.2%; vocal EMG 23.3% -> 3.7%; Brain-to-Text '24 9.8% -> 8.9%.
- **Takeaway:** for an accessibility product, "select from the n-best" is a safe, low-hallucination mode. Use it alongside HyPoradise-style "generate" mode, for example: select first, then allow edits only when confidence is low.
- **Verdict: ADAPT.** Use the selection prompt as a conservative correction mode. Ignore the EMG pipeline.

## 3. Gaddy and Klein (background)

- "Digital Voicing of Silent Speech", David Gaddy and Dan Klein, EMNLP 2020, pp. 5521-5530, **Best Paper**. https://aclanthology.org/2020.emnlp-main.445/ (works).
- "An Improved Model for Voicing Silent Speech", Gaddy and Klein, ACL-IJCNLP 2021 (Volume 2: Short Papers). https://aclanthology.org/2021.acl-short.23.pdf (works), arXiv:2106.01933.
- Repo: https://github.com/dgaddy/silent_speech. MIT licence. EMG-to-speech; about 36% WER (voicing) and about 28% WER (EMG-to-text CTC). Needs EMG hardware.
- **Claim:** yes. **Verdict: REJECT** for the build (needs EMG). Cite as background only.

## 4. AlterEgo (background)

- Arnav Kapur, Shreyas Kapur, Pattie Maes. "AlterEgo: A Personalized Wearable Silent Speech Interface". IUI 2018 (23rd Int. Conf. on Intelligent User Interfaces), pp. 43-53. DOI 10.1145/3172944.3172977. MIT Media Lab.
- URLs: https://dl.acm.org/doi/10.1145/3172944.3172977 and https://www.media.mit.edu/publications/alterego-IUI/
- Reports 92% median word accuracy on a small, closed vocabulary (not open vocabulary). Uses neuromuscular sensors; no public code.
- **Claim:** yes. **Verdict: REJECT** for the build. Background only.

## 5. MediaPipe Face Landmarker (visual VAD)

- **Repo:** https://github.com/google-ai-edge/mediapipe. Apache-2.0.
- **PyPI:** `mediapipe` latest is **1.2.3** (2026-11-11). Wheels for Python 3.9-3.14, including **Windows x86-64**, so Python 3.11 on Windows is fine.
- **Important API change:** the legacy `mp.solutions.face_mesh` API has been **removed** (no `solutions` package in wheels from 0.10.30 / 1.x onward). Old tutorials will fail with `AttributeError: module 'mediapipe' has no attribute 'solutions'`. Use the Tasks API:
  ```python
  import mediapipe as mp
  from mediapipe.tasks.python import vision, BaseOptions
  opts = vision.FaceLandmarkerOptions(
      base_options=BaseOptions(model_asset_path="face_landmarker.task"),
      running_mode=vision.RunningMode.VIDEO,        # or LIVE_STREAM with result_callback
      output_face_blendshapes=True, num_faces=1)
  lm = vision.FaceLandmarker.create_from_options(opts)
  res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)
  ```
  - The model file is `face_landmarker.task`. The docs now point to https://huggingface.co/litert-community/MediaPipe-FaceLandmarker. The older storage.googleapis.com URL may still work.
  - Output is 478 landmarks plus 52 blendshapes.
- **Lip indices for mouth aspect ratio (MAR)** (same topology as Face Mesh):
  - Inner-lip centre: 13 (upper) and 14 (lower).
  - Mouth corners: 78 (left) and 308 (right).
  - Extra vertical pairs on the inner contour: 81/178, 82/87, 311/402, 312/317.
  - `MAR = mean(|p13-p14|, |p82-p87|, |p312-p317|) / |p78-p308|`.
  - Alternative: the `jawOpen` blendshape score, which needs no geometry. Use MAR variance over about 300 ms rather than a threshold on openness, because talking is lip *motion*.
- **Browser:** yes. `npm install @mediapipe/tasks-vision` (latest 1.2.3, Apache-2.0) has the same FaceLandmarker with a GPU delegate, `runningMode: "VIDEO"` and `detectForVideo(video, timestampMs)`. Running the visual VAD in the frontend means no webcam video goes to the backend, which helps privacy, and only VAD flags or timestamps need to be sent.
- **Claim:** yes (with the API-change caveat). **Verdict: ADOPT.** Use tasks-vision in the browser, with Python Tasks as a fallback.

## 6. AV-HuBERT

- **Citation (verified):** Bowen Shi, Wei-Ning Hsu, Kushal Lakhotia, Abdelrahman Mohamed. "Learning Audio-Visual Speech Representation by Masked Multimodal Cluster Prediction". ICLR 2022. arXiv:2201.02184. https://www.iclr.cc/virtual/2022/poster/6707
- **Repo:** https://github.com/facebookresearch/av_hubert. **Archived (read-only) since 2024-09-01.**
- **Licence:** a custom "AV-HuBERT LICENSE AGREEMENT", **non-commercial research only**. It explicitly bars commercial or production use and also restricts biometric processing and surveillance uses.
- **Practicality:** pinned fairseq submodule (commit afc77bd) and Python 3.8. The models are LRS3-trained, so English only (separate multilingual AVSR work exists, but not for Hindi or Tamil). No Windows support; fairseq builds on Windows are painful. Checkpoints are about 1-2 GB each.
- **Claim:** yes. **Verdict: REJECT** (licence, English only, archived, fairseq on Windows).

## 7. XTTS v2 (Coqui)

- **Citation (verified):** Edresson Casanova, Kelly Davis, Eren Gölge, Görkem Göknar, Iulian Gulea, Logan Hart, Aya Aljafari, Joshua Meyer, Reuben Morais, Samuel Olayemi, Julian Weber. "XTTS: a Massively Multilingual Zero-Shot Text-to-Speech Model". INTERSPEECH 2024. arXiv:2406.04904.
- **Languages:** the paper reports 16 languages; the released **XTTS-v2 checkpoint lists 17**: en, es, fr, de, it, pt, pl, tr, ru, nl, cs, ar, zh-cn, ja, hu, ko, **hi**. Hindi is supported. **Tamil is not supported.**
- **Reference clip:** about 6 s minimum, per the model card. In practice 6-15 s of clean speech; several clips can be passed.
- **Model licence (red flag):** the **Coqui Public Model License (CPML) is non-commercial only**, and it covers model **outputs** too.
  - No "direct or indirect payment"; even projects "directly funded by government grants" are excluded.
  - Coqui shut down in January 2024, so no commercial licence can be bought.
  - A free hackathon demo is OK. A prize, startup or paid pilot would conflict.
  - The old https://coqui.ai/cpml link is **broken (404)**; use https://huggingface.co/coqui/XTTS-v2/blob/main/LICENSE.txt
- **Maintained fork:** https://github.com/idiap/coqui-ai-TTS. Code is MPL-2.0 (the code licence is fine; only the weights are CPML).
  - pip name `coqui-tts`; latest **v0.28.0 (2026-10-19)**; Python >=3.10,<3.15.
  - Prebuilt **Windows wheels** are published.
  - Since 0.27.4 **PyTorch is not bundled**, so install the CUDA torch first.
  - Weights about 1.9 GB; runs comfortably in 16 GB of VRAM.
- **Claim:** yes (16 vs 17 languages nuance). **Verdict: ADOPT for Hindi and English**, labelled non-commercial demo. Not usable for Tamil.

## 8. AI4Bharat IndicF5 (Tamil cloning)

- **Exists:** yes. https://huggingface.co/ai4bharat/IndicF5. **Gated** (accept conditions and log in with an HF token).
- **Languages:** 11: as, bn, gu, hi, kn, ml, mr, or, pa, **ta**, te. **Tamil yes.** English is not listed.
- **Cloning:** zero-shot from **reference audio plus the reference transcript plus the target text**. Usage: `AutoModel.from_pretrained("ai4bharat/IndicF5", trust_remote_code=True)`, then `model(text, ref_audio_path=..., ref_text=...)`. Output is 24 kHz.
  - Use a reference of about 6-11 s; F5 recommends 15 s or less.
  - Ankahi needs a transcript of the user's enrolment clip. Have them read a fixed prompt sentence so we already know the text.
- **Licence:** MIT on the HF card. **The GitHub repo (https://github.com/AI4Bharat/IndicF5) has no LICENSE file.** Rely on the HF card. It is trained on Indic data (Rasa, IndicTTS, LIMMITS, IndicVoices-R), not on Emilia, so it does not inherit the original F5-TTS CC-BY-NC weights.
- **Size, VRAM and speed:**
  - About 0.35-0.4B parameters, about 1.4 GB in fp16; it should fit in about 3-4 GB of VRAM.
  - Third-party reports: a few seconds for a 15 s line on an RTX 5070 Ti; CPU is unusable (about 200-320 s).
  - Not officially documented.
- **Install:** `pip install git+https://github.com/ai4bharat/IndicF5.git`. The README recommends Python 3.10; 3.11 should work but is untested officially. Put it in a separate venv from coqui-tts to avoid torch and transformers conflicts.
- **Note:** the IndicF5 card now recommends "Indic-Speak" (https://huggingface.co/bodhan-ai/indic-speak, which is **bodhan-ai, not AI4Bharat**). Indic-Speak does **not** clone voices (preset voices only), so it is unsuitable.
- **Indic Parler-TTS** (ai4bharat/indic-parler-tts) is controlled by a text description and **does not clone** a reference voice. It confirms the claim and is unsuitable for "own voice".
- **Tamil cloning alternatives:**
  - `dheeyantra/dhee-indic-f5` (IndicF5 fine-tune, steadier cloning).
  - `ragunath-ravi/indic5` (Tamil adapter fine-tune of IndicF5).
  - `multilingual-tts/F5-TTS-OpenBible-Tamil` (F5 trained from scratch on Open Bible).
  - Check each licence before use (not verified here).
  - https://github.com/2boysfromtown/indic-voice-clone shows IndicF5 working on Windows 11 with a 16 GB GPU.
- **Claim:** yes. **Verdict: ADOPT for Tamil** (and optionally Hindi). Budget half a day for gated download and environment setup.

## 9. Speaker similarity

- **Resemblyzer:** https://github.com/resemble-ai/Resemblyzer. Apache-2.0. `pip install resemblyzer`.
  - 256-d d-vector (GE2E). Very simple API: `VoiceEncoder().embed_utterance(preprocess_wav(path))`, then a dot product.
  - Not updated since 2023-10.
  - Windows pitfall: the `webrtcvad` dependency needs MSVC build tools. Fix: `pip install webrtcvad-wheels` first.
  - Optimised for English; weaker as a metric.
- **SpeechBrain ECAPA:** https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb. Apache-2.0. VoxCeleb1 EER 0.80%.
  - `from speechbrain.inference.speaker import SpeakerRecognition` (the old path was `speechbrain.pretrained`). Then `verify_files(a, b)` returns (score, prediction). Input is 16 kHz mono.
  - Windows pitfall: `[WinError 1314]` symlink privilege error when fetching models. Fixes: enable Developer Mode or the symlink privilege, or pass `local_strategy=LocalStrategy.COPY` / `savedir`. Issue #2836 reports that the COPY parameter was dropped in some versions.
- **Recommendation:** use **ECAPA** as the reported metric (stronger, standard in TTS papers, language-agnostic enough for hi/ta). Use Resemblyzer as a fallback if SpeechBrain fights you on Windows. Both are small (<100 MB).
- **Verdict:** ADOPT ECAPA (enable Developer Mode first); Resemblyzer is the backup.

---

## Broken links and wrong citations

- **Wrong expansion:** "LISA" = LLM Integrated **Scoring Adjustment**, not "LLM integrated speech recognition".
- **Broken:** https://coqui.ai/cpml returns 404. Use the HF LICENSE.txt.
- **Nuance:** XTTS paper = 16 languages; the XTTS-v2 release = 17 (Hindi added). No Tamil.
- **Nuance:** MONA LISA is an arXiv preprint (no peer-reviewed venue found).
- **Nuance:** the IndicF5 GitHub repo has no LICENSE file (MIT is only on the HF card).
- **Stale tutorials:** `mp.solutions.face_mesh` no longer exists in current mediapipe.
- **Archived:** facebookresearch/av_hubert (2024-09-01).
- **Redirect:** ai.google.dev/edge/mediapipe now goes to developers.google.com/edge/mediapipe.

## Licence red flags

- **XTTS v2 weights (CPML):** non-commercial, including outputs. No commercial licence is available (Coqui is defunct).
- **AV-HuBERT:** non-commercial research only, with restrictions on biometric use.
- **HyPoradise dataset:** separate legal agreement. Not needed if we only reuse the prompt.
- **IndicF5:** gated. The MIT licence is stated only on HF.
- Everything else is Apache-2.0, MIT or MPL-2.0.

## Downloads

None is above 5 GB. Approximate sizes: XTTS-v2 about 1.9 GB, IndicF5 about 1.4 GB, ECAPA about 80 MB, Face Landmarker about 4 MB. AV-HuBERT large checkpoints (about 1-2 GB each) are rejected anyway. CUDA PyTorch wheels are about 2.5 GB and are needed for each venv if XTTS and IndicF5 are kept separate.
