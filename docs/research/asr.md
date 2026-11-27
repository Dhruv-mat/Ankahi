# ASR research notes: Ankahi

Verified 2026-11-27. Links were checked with `curl -I` / WebFetch. Unless a note says otherwise, every link below returned HTTP 200.
Hardware target: RTX 4070 Ti Super 16 GB, Windows 11, Python 3.11.

---

## 1. Shor et al. 2019 (Project Euphonia)

- **Citation:** Joel Shor, Dotan Emanuel, Oran Lang, Omry Tuval, Michael Brenner, Julie Cattiau, Fernando Vieira, Maeve McNally, Taylor Charbonneau, Melissa Nollstadt, Avinatan Hassidim, Yossi Matias. "Personalizing ASR for Dysarthric and Accented Speech with Limited Data." *Interspeech 2019*, pp. 784-788. DOI 10.21437/Interspeech.2019-1427.
- **URL:** https://www.isca-archive.org/interspeech_2019/shor19_interspeech.html (PDF: https://www.isca-archive.org/interspeech_2019/shor19_interspeech.pdf)
- **Does the claim hold?** Yes, with details. The authors fine-tune per speaker on small amounts of data.
  - The base models are a Google **RNN-T** (bidirectional, 49.6M params) and **LAS**, trained in Lingvo. Neither is Whisper.
  - Data: ALS speakers (ALS-TDI, speech FRS 1-3, 17 speakers, 22.1 h) and L2-ARCTIC accented speech (about 1 h per speaker).
  - Gains: **62% relative WER reduction (ALS)** and **35% (accented)**. Absolute WER: 10.8% for mild dysarthria (FRS 3), 20.9% for severe (FRS 1-2), 8.5% for heavy accent.
  - **5 minutes of data gives 71% of the relative improvement, and 10 minutes gives 80%.** Some secondary sources say "76%", which is wrong. The paper says 71%.
  - Fine-tuning only a subset of layers (the encoder, or the layers closest to the input) often beats full fine-tuning. Training only the input-side layers gave about 90% of the total gain. This supports encoder-side LoRA/adapters.
- **Licence:** paper only. No code or data was released.
- **Verdict: ADOPT (as citation / design rationale).** It justifies a "5-10 min per-user enrolment, then fine-tune the encoder side" story. Do not claim it used Whisper.

## 2. TORGO dataset

- **Citation:** Rudzicz, F., Namasivayam, A.K., Wolff, T. (2012). "The TORGO database of acoustic and articulatory speech from speakers with dysarthria." *Language Resources and Evaluation* 46(4):523-541. Also on LDC as **LDC2012S02** (https://catalog.ldc.upenn.edu/LDC2012S02).
- **Official page:** https://www.cs.toronto.edu/~complingweb/data/TORGO/torgo.html
- **Licence:** "free for academic (non-profit) purposes", and you must cite. **Not a commercial licence.** A hackathon demo is fine. A product is not.
- **Download sizes (HTTP Content-Length checked):**

  | File | Contents | Size |
  |---|---|---|
  | F.tar.bz2 | 3 dysarthric females | 1.14 GB |
  | FC.tar.bz2 | 3 female controls | 2.53 GB |
  | M.tar.bz2 | 5 dysarthric males | 2.51 GB |
  | MC.tar.bz2 | 4 male controls | 3.40 GB |
  | **Total** | | **~9.6 GB compressed, ~18 GB extracted (>5 GB FLAG)** |

- **Structure:** 8 dysarthric speakers (cerebral palsy or ALS) and 7 controls. IDs look like F01, FC02, M04. Each speaker has session directories.
  - Audio comes from two mics: an array mic (`wav_arrayMic`, 44.1 kHz) and a head-mounted mic (`wav_headMic`).
  - Each session also has `prompts/`, phonetic transcriptions, and EMA articulatory data (pos/rawpos).
  - Prompt types: non-words, short words (digits, commands, intelligibility lists), restricted sentences (phoneme-rich), and unrestricted picture descriptions.
  - About 5.5 h is dysarthric and about 8 h is control.
- **HF mirrors:**
  - https://huggingface.co/datasets/abnerh/TORGO-database is the best option. Parquet, **1.56 GB**, 16,552 clips at 16 kHz, columns `audio, transcription, speech_status, gender, duration, severity`. Speaker and mic type are encoded in the file name. There is a single train split, so you must build your own speaker-held-out split. Same academic-only licence. Only short words and restricted sentences are included.
  - https://huggingface.co/datasets/jmaczan/TORGO has 2,754 rows and is about 299 MB. Good for a smoke test.
  - Others: SANJAYKISHORE/TORGO-database, birgermoell/dysarthria.
- **Verdict: ADAPT.** Use the abnerh HF mirror (1.56 GB) filtered to dysarthric speakers. Skip the 9.6 GB original. It is English only, so it covers English evaluation and the demo, not hi/ta.

## 3. PEFT / LoRA for Whisper

- **PEFT repo:** https://github.com/huggingface/peft (Apache-2.0).
- **HF blog:** "Fine-Tune Whisper For Multilingual ASR with 🤗 Transformers", Sanchit Gandhi, 3 Nov 2022. https://huggingface.co/blog/fine-tune-whisper. It is a full fine-tune (not LoRA) of whisper-small on Common Voice 11 **Hindi**. WER went from 63.5 to 32.0 after 4k steps with lr 1e-5, batch 16, fp16 and gradient checkpointing.
- **PEFT int8/LoRA Whisper resources (all live):**
  - Notebook: https://github.com/huggingface/peft/blob/main/examples/int8_training/peft_bnb_whisper_large_v2_training.ipynb
  - Docs task guide: https://huggingface.co/docs/peft/main/en/task_guides/int8-asr
  - AdaLoRA script: https://github.com/huggingface/peft/blob/main/examples/int8_training/peft_adalora_whisper_large_training.py
  - Community: https://github.com/Vaibhavs10/fast-whisper-finetuning and https://github.com/openai/whisper/discussions/988
- **target_modules, confirmed from `modeling_whisper.py` on transformers main:**
  - `WhisperAttention` has `q_proj`, `k_proj` (no bias), `v_proj` and `out_proj`.
  - The FFN has `fc1` and `fc2`.
  - These names are the same in encoder self-attention, decoder self-attention and decoder cross-attention (`encoder_attn`). So `["q_proj","v_proj"]` matches all three.
  - The PEFT notebook uses `LoraConfig(r=32, lora_alpha=64, target_modules=["q_proj","v_proj"], lora_dropout=0.05, bias="none")`.
  - **Gotcha:** PEFT has **no default "whisper" entry** in `TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING`, so you must pass `target_modules` explicitly.
  - To adapt only the encoder (as in Shor et al.), use a regex: `target_modules=r".*encoder\.layers.*\.(q_proj|v_proj)"`.
- **16 GB notes:**
  - bf16/fp16 LoRA on large-v3-turbo or whisper-medium fits easily with batch 4-8 plus gradient checkpointing.
  - int8 (bitsandbytes) is not needed on 16 GB.
  - With gradient checkpointing plus PEFT, call `model.enable_input_require_grads()` (or the conv1 forward-hook trick from the notebook).
- **Verdict: ADOPT.** Use LoRA on q/v (optionally k/out/fc1/fc2) of turbo or IndicWhisper-medium.

## 4. AI4Bharat Vistaar / IndicWhisper, and newer AI4Bharat ASR

- **Paper:** Kaushal Santosh Bhogale, Sai Sundaresan, Abhigyan Raman, Tahir Javed, Mitesh M. Khapra, Pratyush Kumar. "Vistaar: Diverse Benchmarks and Training Sets for Indian Language ASR." *Interspeech 2023*. arXiv:2305.15386. https://arxiv.org/abs/2305.15386
- **Repo:** https://github.com/AI4Bharat/vistaar. **MIT** licence, explicitly covering the fine-tuned models.
- **Checkpoints:** **HF transformers** format (not fairseq), fine-tuned from **whisper-medium**. The README path is `hindi_models/whisper-medium-hi_alldata_multigpu`. They are distributed as zips on E2E object storage, **not on the HF Hub**:
  - Hindi: https://indicwhisper.objectstore.e2enetworks.net/hindi_models.zip returns 200, **4.26 GB**
  - Tamil: https://indicwhisper.objectstore.e2enetworks.net/tamil_models.zip returns 200, **1.41 GB**
  - Both were still downloadable on 2026-11-27.
- **Reported WER:** The comparison is **NOT against whisper-large-v3**. The paper (May 2023) predates large-v3 (Nov 2023). The baselines are Google STT, Azure STT, IndicWav2vec, and NVIDIA NeMo medium/large.
  - Hindi average: IndicWhisper **13.6** vs Azure 20.0, IndicWav2vec 21.0, Google 23.9, Nvidia-large 18.6. Per set: Kathbath 10.3, FLEURS 11.4, CommonVoice 15.0, IndicTTS 7.6.
  - Tamil average: about **25.3** (FLEURS 25.2, Kathbath 24.2).
  - So the claim "vs whisper-large-v3" is **not supported**. Measure it yourself on a few clips.
- **README broken link:** the Gramvaani benchmark link is malformed markdown: `[link]((https://indicwhisper.objectstore.e2enetworks.net/vistaar_benchmarks)/gramvaani.zip)`. The intended URL is probably `https://indicwhisper.objectstore.e2enetworks.net/vistaar_benchmarks/gramvaani.zip`.
- **n-best:** It is a standard HF Whisper model, so the section 5 workaround applies. Set `generation_config.forced_decoder_ids = None` when passing an explicit prompt.
- **IndicConformer:** https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual (MIT, **gated**: you must accept the terms).
  - A 600M hybrid CTC+RNNT Conformer covering 22 Indian languages, including hi and ta.
  - Loaded via `AutoModel.from_pretrained(..., trust_remote_code=True)`, which uses ONNX underneath and pins `onnxruntime-gpu==1.20.1`.
  - Hindi WER on Vaani is 13.2. No Tamil number is on the card.
  - The remote-code wrapper only exposes greedy `ctc` / `rnnt` decoding. **There is no beam search or n-best.** Getting n-best would mean NeMo checkpoints plus NeMo beam decoding (heavy on Windows).
  - It does not cover English.
  - The model card itself points to "Indic-Transcribe" as a better successor.
- **Verdict:**
  - **IndicWhisper hi/ta: ADOPT** as the primary hi/ta ASR. It shares the Whisper + LoRA + n-best code path.
  - **IndicConformer: REJECT** for the core path (no n-best, ONNX/remote code, gated). It could serve as an optional extra greedy hypothesis for the LLM.

## 5. transformers Whisper n-best

- **Docs:** https://huggingface.co/docs/transformers/model_doc/whisper and https://huggingface.co/docs/transformers/main_classes/text_generation
- **Claim "num_beams + num_return_sequences + output_scores + return_dict_in_generate gives n-best with sequences_scores": PARTLY. It is broken via `WhisperForConditionalGeneration.generate()`.**
  - In `generation_whisper.py`, `_expand_variables_for_generation` handles `num_return_sequences>1` by repeating the input N times and then setting `num_return_sequences=1`. This happens for both short-form and long-form audio.
  - With deterministic beam search you get **N identical copies of the top-1** with identical `sequences_scores`.
  - **Verified locally** on transformers 4.57.6 with whisper-tiny, num_beams=5, num_return_sequences=5: 5 identical strings, scores `[-1.2073]*5`.
  - Related issues: https://github.com/huggingface/transformers/issues/32373 (sequences_scores lost in `_stack_split_outputs`, closed) and https://github.com/huggingface/transformers/issues/33445 (beam search / num_return_sequences, closed). Both were resolved into the current repeat-input behaviour.
- **Workaround (verified locally, gives distinct hypotheses):** call the generic `GenerationMixin.generate` with an explicit decoder prompt:
  ```python
  from transformers.generation import GenerationMixin
  tok = processor.tokenizer
  prompt_ids = [tok.convert_tokens_to_ids(t) for t in
                ["<|startoftranscript|>", "<|hi|>", "<|transcribe|>", "<|notimestamps|>"]]
  prompt = torch.tensor([prompt_ids], device=model.device)
  out = GenerationMixin.generate(
      model, input_features=feats, decoder_input_ids=prompt,
      num_beams=8, num_return_sequences=8, output_scores=True,
      return_dict_in_generate=True, max_new_tokens=128, length_penalty=1.0)
  texts = processor.batch_decode(out.sequences, skip_special_tokens=True)
  scores = out.sequences_scores  # length-normalised log-prob, sorted best-first
  ```
  Test output: 5 distinct strings with scores of -1.207, -1.293, -1.361, -1.422 and -1.429.
- **Gotchas:**
  - It is short-form only (<=30 s, 3000 mel frames). Chunk or VAD upstream.
  - In long-form Whisper generate, `return_dict_in_generate` requires `return_segments=True`. Avoid long-form for n-best.
  - `sequences_scores` = sum logprob / (len ** length_penalty). Short or truncated hypotheses can rank high, so rescore or filter.
  - Beams are often near-duplicates that differ only in punctuation or case. Normalise and dedupe, and request 8-10 beams to get 3-5 distinct ones.
  - The explicit prompt replaces `language=` / `task=`. Clear `forced_decoder_ids` on older checkpoints such as IndicWhisper. `suppress_tokens` / `begin_suppress_tokens` from generation_config are still applied.
  - With a PEFT-wrapped model, call it on the merged model or on `peft_model.base_model.model`.
- **Verdict: ADAPT.** Wrap this in one helper with a unit test asserting more than one distinct hypothesis.

## 6. faster-whisper

- **Repo:** https://github.com/SYSTRAN/faster-whisper. MIT licence. The latest release is **v1.2.1 (2025-10-31)**. It runs on the CTranslate2 backend.
- **n-best: NOT exposed.**
  - `transcribe()` returns one text per segment.
  - Internally it calls `ctranslate2.models.Whisper.generate(..., return_scores=True)` and keeps only `sequences_ids[0]`.
  - `best_of` is only for temperature-sampling fallback.
  - Workaround: call `model.model.generate(features, [prompt], beam_size=5, num_hypotheses=5, return_scores=True)` on the underlying CTranslate2 Whisper. This gives real n-best but needs manual features and prompt.
- **Windows GPU:**
  - Needs **CUDA 12 + cuBLAS 12 + cuDNN 9** (ctranslate2 >= 4.5).
  - Easiest route: `pip install nvidia-cublas-cu12 nvidia-cudnn-cu12==9.*` and put their `bin` directories on PATH. Alternatively, use the DLL bundle from Purfview's whisper-standalone-win (https://github.com/Purfview/whisper-standalone-win/releases) on PATH.
  - Older stacks: `ctranslate2==4.4.0` (CUDA 12 + cuDNN 8) or `3.24.0` (CUDA 11 + cuDNN 8).
  - Beware cuDNN clashes with torch in the same env.
  - Custom fine-tunes (IndicWhisper, merged LoRA) need `ct2-transformers-converter`.
- **Verdict: REJECT for the main path.** There is no n-best API, it adds Windows DLL friction, and every fine-tune needs a conversion step. It is fine as an optional fast top-1 or live preview.

## 7. Whisper large-v3 / large-v3-turbo

- **Models:** https://huggingface.co/openai/whisper-large-v3 and https://huggingface.co/openai/whisper-large-v3-turbo. MIT licence. Code at https://github.com/openai/whisper (MIT).
- **Sizes and VRAM (OpenAI README):**
  - large: 1550M params, ~10 GB VRAM (openai-whisper reference implementation), speed 1x.
  - turbo: 809M params (large-v3 encoder, **4 decoder layers**), ~6 GB VRAM, ~8x faster.
  - In HF fp16, the weights are about 3.1 GB (large-v3) and about 1.6 GB (turbo). Both fit 16 GB for inference, and LoRA training on turbo fits comfortably.
- **Quality notes:**
  - OpenAI says turbo has "minimal degradation", with bigger drops on some languages (examples given: Thai, Cantonese).
  - Turbo is not trained for translation. That is irrelevant here.
  - Hindi is mid-resource for Whisper and Tamil is weak (high WER on FLEURS and Common Voice). IndicWhisper-medium is expected to beat both on hi/ta, but no head-to-head published number was found.
  - Whisper hallucinates on silence and on weak or whispered audio. Use VAD, trim clips, and use the no_speech threshold.
  - English, including Indian English, is strong.
- **Verdict:**
  - **ADOPT large-v3-turbo** for English and as the LoRA personalisation base. Its 4-layer decoder makes beam n-best cheap.
  - For hi/ta, prefer IndicWhisper and fall back to turbo or large-v3 with the language forced.

## Sarvam AI (STT / TTS API)

- **Docs:** https://docs.sarvam.ai. Pricing: https://www.sarvam.ai/api-pricing
- **STT:** "Saarika" is **no longer listed** in the current STT docs. The models are **`saaras:v4` (default)** and `saaras:v3` (legacy).
  - About 23 languages plus `unknown` auto-detect, including hi-IN, ta-IN and en-IN.
  - The REST endpoint is for short clips (<30 s). Longer audio goes through the Batch API.
  - Outputs are transcript, language code and optional chunk timestamps. **There is no n-best and no word confidence.**
- **TTS:** `bulbul:v3` and `bulbul:v4-flash`, plus a separate **voice cloning** SKU. Languages include en-IN, hi-IN, ta-IN and 8 others.
- **Pricing (INR, ex-GST, pay-as-you-go):**
  - STT: about ₹0.49/min (₹0.59/min with diarisation).
  - TTS: Bulbul v3 ₹3.00 per 1k chars, v4-flash ₹2.00 per 1k chars, voice cloning ₹2.00 per 1k chars.
  - **₹100 free credits on signup.**
- **Verdict: ADAPT (fallback / baseline only).** It is useful as a hi/ta STT comparison and as a backup TTS or voice clone. It cannot supply n-best and is a cloud dependency.

---

## Broken links / wrong citations
- Shor et al.: "76% from 5 min" (seen in secondary sources) is wrong. The paper says **71% from 5 min and 80% from 10 min**. The models are RNN-T/LAS, not Whisper.
- Vistaar: there is **no comparison vs whisper-large-v3**. IndicWhisper is whisper-**medium** based. The Gramvaani benchmark link in the README is malformed.
- "Sarvam saarika" is outdated naming. The current names are saaras:v4 (STT) and bulbul:v3 / v4-flash (TTS).
- transformers Whisper `num_return_sequences` does not give real n-best. Use the GenerationMixin workaround.
- No dead links were found. All URLs above returned HTTP 200 on 2026-11-27.

## Large downloads (>5 GB)
- TORGO original: ~9.6 GB compressed / ~18 GB extracted. **Use the HF mirror (1.56 GB) instead.**
- Everything else is below 5 GB: IndicWhisper hi 4.26 GB, ta 1.41 GB, large-v3 ~3.1 GB, turbo ~1.6 GB.
