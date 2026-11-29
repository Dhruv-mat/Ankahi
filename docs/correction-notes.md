# Correction notes (correction-engineer, M2)

Entry point: `ankahi.correct.correct(asr, history=None, vocab=None, backend="ollama") -> Correction`.
Also: `correct_batch(items, backend="ollama", max_workers=1)` (warms the model, then loops over
`ASRResult` or `(ASRResult, history, vocab)` items with a shared keep-alive HTTP client) and
`warmup()` (call once at server start). Nothing is cached on disk. Accuracy is the evaluator's job;
no WER is reported here.

## Files

- `ankahi/correct/__init__.py`: `correct`, `correct_batch`, `warmup`, `CONFIRM_THRESHOLD = 0.6`.
- `ankahi/correct/prompt.py`: template loading, hypothesis weights, JSON schema.
- `ankahi/correct/backends.py`: `OllamaBackend`, `SarvamBackend`, `MockBackend`, `client_url`.
- `ankahi/correct/scoring.py`: reply validation (pydantic), script check, agreement, support, confidence blend.
- `ankahi/correct/bench.py`: latency bench (`python -m ankahi.correct.bench 20`). Output goes to `logs/correct_bench.jsonl`.
- `prompts/correct_v1.md`: system and user prompt.
- `tests/test_correct.py`: 34 tests (24 offline, 10 against live Ollama).

## Prompt design (`prompts/correct_v1.md`)

- **System prompt.** It frames the speaker as having impaired speech (dysarthria, whispered or quiet speech), and the task as recovering the ONE intended sentence. The rules are listed in priority order:
  1. **Select** a hypothesis unchanged (MONA LISA, "LLM Integrated Scoring Adjustment"). A lower-ranked candidate may win if it fits the context better.
  2. Otherwise make a **minimal edit** (HyPoradise) and keep the rest of the best hypothesis.
  3. Only use words that appear in the hypotheses, history or personal vocabulary. A near-miss of a vocabulary word (for example a dropped vowel sign) is replaced by the exact vocabulary spelling.
  4. Keep the same language and script. Never translate or transliterate.
  5. Output one sentence.
  6. Self-reported confidence must be below 0.4 for garbled input.
- **User prompt** contains:
  - the language and script name;
  - the last 3 or fewer turns of conversation;
  - up to 60 vocabulary entries;
  - the numbered hypotheses as `rank. [weight, mean log-prob] text`.
- **Hypothesis weight.** `weight = softmax(8 * mean_logprob)`. The factor of 8 roughly turns the per-token mean into a sequence log-prob, so the weights are not near-uniform.
- **Decoding.** Ollama `/api/chat` with:
  - `format` set to the JSON schema `{sentence, confidence, mode: select|edit, source_rank: int|null}`;
  - `temperature 0`, `num_predict 256`, `keep_alive "5m"`;
  - httpx timeout 15 s (connect timeout 3 s).
- **Post-processing:**
  - The reply is validated with pydantic: non-empty sentence, mode is select or edit, and confidence is a number. A confidence on a 0-100 scale is rescaled; otherwise it is clipped to 0..1.
  - **Script check.** The share of letters in the target script must be at least the top-1 hypothesis's share minus 0.3. This rejects translations and transliterations.
  - Mode and rank are reconciled with the actual text. If the output equals a hypothesis after `metrics.normalize`, it becomes `select` with that rank and the hypothesis text verbatim. Otherwise it is `edit` with `source_rank=None`.
- **Confidence formula.** `conf = (0.45*llm + 0.40*agreement + 0.15*asr_quality) * support`, where:
  - `agreement = sum_i w_i * max(0, 1 - 2*CER(hyp_i, output))`. It uses a **flatter** softmax (scale 2). With scale 8, the top-1 dominates, and a garbage list "agrees" with its own top-1.
  - `asr_quality = exp(weighted mean log-prob)`.
  - `support` = the share of output words found exactly, or with a near match (difflib ratio ≥ 0.75), in the hypotheses, history or vocab.
- **needs_confirm** is true when any of these hold: `conf < 0.6`, `agreement < 0.35`, or `support < 0.8`.
- **Failures.** A parse error, invalid schema, wrong script, timeout, connection error or HTTP error leads to:
  - `mode="fallback_top1"`, `backend="none"`, the top-1 hypothesis text;
  - `confidence = min(0.3, blend(0, agreement, quality, 1))`;
  - `needs_confirm=True`.

  `correct()` never raises for backend failures. It only raises `ValueError` for an unknown backend name.

## Sarvam

- **Real client: `SarvamBackend`. UNTESTED: there is no API key.**
  - Endpoint: `POST https://api.sarvam.ai/v1/chat/completions` with `Authorization: Bearer <SARVAM_API_KEY>`.
  - Request: `response_format: {type: json_schema, json_schema: {name, schema, strict}}`, `temperature 0`, `reasoning_effort "none"`.
  - The reply is parsed from `choices[0].message.content`. `<think>` blocks and code fences are tolerated.
  - The request shape is unit-tested against an `httpx.MockTransport` only.
- **Model name.** On 2026-11-27, docs.sarvam.ai listed `sarvam-105b` and `sarvam-105b-conversations` as the chat models. **`sarvam-m` is no longer in the enum.** The default is `sarvam-105b`; override it with the `SARVAM_CHAT_MODEL` env var.
- **No key.** When `SARVAM_API_KEY` is empty, `MockBackend` is used:
  - it returns the top-1 hypothesis as `select`, rank 0, and logs a warning;
  - the result has `backend="none"` (no LLM ran), `confidence ≤ 0.3` and `needs_confirm=True`.

## Environment finding: Ollama host

The machine has `OLLAMA_HOST=http://0.0.0.0:11435` set system-wide. That is the server's bind address, and the Ollama server really does listen on **11435**, not 11434. `config.OLLAMA_HOST` picks up this value, but on Windows a client cannot connect to `0.0.0.0` (WinError 10049).

`backends.client_url()` handles this. It maps `0.0.0.0` to `127.0.0.1` (and `[::]` to `[::1]`), adds `http://` if missing, and adds the default port `:11434` if none is given. `config.py` was not changed.

## Latency

`python -m ankahi.correct.bench 20` ran on 2026-11-27 on an RTX 4070 Ti Super, which other agents' models were also using (11.4 GB of 16 GB in use).

- Model: gemma3:12b (Q4, 8.2 GB), already warm.
- Inputs: 9 canned cases (en/hi/ta × select, vocab edit, garbage), cycled.

| n | p50 | p90 | max |
|---|---|---|---|
| 20 | **1050 ms** | 1100 ms | 1186 ms |

- **Cold start.** Loading the model takes more than 15 s, so the first call times out and falls back. Call `warmup()` at server start; `correct_batch()` and the live tests already do. With `keep_alive "5m"`, the model is unloaded after 5 idle minutes, and the next call is cold again.
- **Latency budget.** About 1.05 s of correction plus IndicWhisper hi/ta ASR (2.8-3.5 s, from asr-notes) is more than the 3 s end-to-end budget for hi/ta. English (turbo ASR at about 0.2 s) fits. Options:
  - a smaller LLM (gemma3:4b);
  - skipping the LLM when the hypotheses already agree strongly (for example agreement > 0.9 and asr_quality > 0.7), i.e. select top-1 with no call;
  - a longer keep_alive.

## Observed behaviour and failure modes (canned inputs, not an accuracy claim)

- **Works:**
  - select on clean lists (all 3 languages);
  - vocab edits: `Mira → Meera`, `सर्मा → शर्मा`;
  - choosing the lower-ranked hypothesis that contains the vocab word (`கவித → கவிதா`, select rank 1);
  - not inventing an ending for a fragment ("I want to go" was kept, and the "park" vocab entry was not added).
- **Tamil vocab near-miss.** Before the vocab rule was strengthened, gemma3 kept the top-1 `கவித` even though rank 1 had the exact vocab word `கவிதா`. Prompt rule 3 now names dropped vowel signs explicitly, and the case passes. Expect weaker vocab matching in ta than in en/hi.
- **LLM self-confidence is poorly calibrated.** It reports about 0.95 for almost every non-garbage input and about 0.3-0.5 for garbage. The agreement and support terms do most of the discriminating work. The blend weights were set by hand on canned data; the evaluator should tune `CONFIRM_THRESHOLD` and `W_*` on real n-best lists.
- **CER agreement misses meaning flips.** Example: `அம்மா எங்கே` vs `அம்மா இங்கே` ("where is mother" vs "mother is here") differ by one letter. Agreement is 0.80, confidence 0.79, and no confirmation is asked. Single-word negations or substitutions with a small CER can pass without confirmation.
- **Garbage lists.** The model selects top-1 (it never invents). The confidence of 0.38-0.42 comes from low agreement, low ASR quality and low self-report, so `needs_confirm=True`.
- **Script check is relative to the top-1.** If a Hindi n-best list is in Latin script (for example "I want water"), Latin output is accepted, because the hypotheses themselves are in Latin script. A Devanagari transliteration in a lower rank is not preferred.
- **Rank reconciliation.** This was not observed in these runs, but the model could report `edit` for a verbatim hypothesis, or `select` with slightly different punctuation. Post-processing corrects `mode` and `source_rank` from the text, so `source_rank` is reliable.

## v2 constrained pick, OpenAI backend, patient-pick candidates (added 29 Nov)

- **`prompts/correct_v2.md` is the default** (`correct(..., prompt_version="v2")`; `"v1"` stays selectable for comparison). The LLM returns `{choice, edit, confidence}`: `choice` indexes the numbered n-best (0-based), `edit` is null or a minimal edit of that hypothesis. An out-of-range or non-integer `choice` is an invalid reply and falls back to top-1.
- **Minimal-edit guard (`scoring.edit_ok`).** An edit is kept only if word-level edit distance from the chosen hypothesis is at most `max(1, 20% of its words)` and its script matches (no translation). Otherwise the edit is discarded and the hypothesis is used as is (mode `select`). Confidence blend, `LOW_ASR_SCORE` rule, vocab snapping and the fallback are unchanged. A v1-shaped reply is still accepted under v2.
- **Backends:** `ollama`, `sarvam` (sarvam-105b, `reasoning_effort` low) and `openai` all send the schema for the active prompt version as JSON-schema structured output (strict, `additionalProperties: false`).
- **OpenAI backend** (`backend="openai"`): Chat Completions, `temperature 0`, 15 s timeout, `max_completion_tokens 256`, key from `OPENAI_API_KEY` (via `ankahi.config`). No key: `MockBackend` (top-1, confidence at most 0.3, `needs_confirm`, `backend="none"`, warning names `OPENAI_API_KEY`). If the API rejects `temperature` or `reasoning_effort` (400), that parameter is dropped and the call retried once. Request shape is tested against `httpx.MockTransport`; **not yet run against the real API (no key yet).**
- **Model resolution** (`OPENAI_MODEL` empty, key present; first match wins; ids come from `GET /v1/models`, never invented):
  1. `OPENAI_MODEL` if set (currently `gpt-5.6-luna` in `.env`);
  2. `gpt-5.6-luna`;
  3. `gpt-6-luna` (step-up);
  4. any other id containing `luna`;
  5. the cheapest mini/nano (`gpt-5-nano`, `gpt-5.4-nano`, `gpt-4o-mini`, `gpt-4.1-mini`, ...);
  6. no listing available: `gpt-5.6-luna`. (No `tera`/`terra` model exists on this account.)
- **Default: `gpt-5.6-luna`, $0.20 per 1M input tokens and $1.20 per 1M output tokens** (https://developers.openai.com/api/docs/pricing, standard tier, checked 29 Nov 2026). Step-up `gpt-6-luna` is listed at $0.10 / $0.50 (cheaper on paper). At about 400 input and 40 output tokens per utterance that is roughly $0.00013 per correction.
- **Real smoke test (29 Nov, gpt-5.6-luna):** accepted on the first request with `temperature 0`, `reasoning_effort "none"`, `max_completion_tokens 256` and strict `json_schema` (no retry needed). `correct()` latency was 2.5 s (first call, includes connection setup), then 1.4 s and 1.0 s. The vocab case came back as an edit (`Mira` to `Meera`); the Hindi select case came back as select.
- **`top_candidates(asr, correction, k=3) -> list[str]`** for the tap-one-of-three UI: the corrector's sentence first, then the highest-scoring other hypotheses, de-duplicated on `asr.metrics.normalize` text, up to k.

## Skip-the-LLM and agreement-based confirmation (29 Nov, real clips)

Data: `logs/real_nbest.jsonl` (60 real, non-simulated clips: 30 en + 30 hi, 3-8 s; **no Tamil**) with the cached always-LLM Ollama outputs in `logs/corr_cmp_ollama.jsonl`. Reproduce with `python -m ankahi.correct.tune` (no LLM call; writes `logs/correct_tune.json`). "Wrong" = normalised output differs from the reference (30 of 60 clips are wrong for both top-1 and always-LLM). n = 60 is small: treat every number as indicative.

- **Skip rule** (`should_skip`): top-1 score-weighted CER agreement >= 0.85 AND top-1 score >= -0.5 (loop-collapsed stubs sit below -3, so they never skip). Skipped utterances return top-1 (`mode="select"`, `source_rank=0`, `backend="skip"`; vocab snapping still applies) with no LLM call. Never skips under a mock backend. `correct(..., skip=False)` disables it.
- **Threshold choice is in-sample.** Grid over agreement 0.5-0.98 and floor -1.0..-0.2: 0.85 is the lowest agreement threshold with no WER loss vs always-LLM (0.80 already costs 1.8 points WER; 0.5-0.7 cost 1.7-2.4 points). The floor makes no difference between -1.0 and -0.3.
- **Confirm rule (LLM path):** `needs_confirm = mock OR agreement(output) < 0.6 OR support < 0.8 OR top score < LOW_ASR_SCORE OR the LLM moved off top-1` (vocab respelling excluded). The LLM's self-confidence still feeds `confidence` but no longer decides confirmation. Skipped outputs follow the same agreement/support/low-ASR checks.
- **Threshold 0.6 chosen by CV:** per fold, pick the agreement threshold maximising catch rate of wrong outputs subject to false-flag rate <= 15 % on the training folds; evaluated on the held-out fold. Chosen values across folds: 0.6-0.7.
- Numbers are in the handoff block of the run that produced them; see `logs/correct_tune.json`.

## Known limitation: Tamil minimal pairs

Tamil has one-letter meaning flips (எங்கே "where" / இங்கே "here", also negation and case-ending pairs). CER agreement between the two readings is high, the n-best usually contains both, and the skip rule or the agreement-based confirm rule will treat them as the same sentence. A wrong-but-agreeing output is not flagged (this is the main residual error class for hi/en as well, e.g. a consistent mis-hearing across all beams). There is no Tamil data in the 60-clip set, so skip and confirm thresholds are **untuned for Tamil**; the patient-pick UI (top-3 candidates) is the mitigation. Possible later fix: a small list of Tamil minimal pairs that forces confirmation when both readings appear in the n-best.

## Hindi corrector (29 Nov): Gemma vs Sarvam-105B, Hinglish prompt, per-language backend, Hindi biasing

Script: `scripts/hindi_corrector_cmp.py` (stages decode / correct / report); aggregate numbers in `logs/hindi_corrector_cmp.json` (no transcripts);
per-clip outputs in `data/cv/hindi_corrector/` (gitignored). All clips are the user's own acted/simulated Hindi speech. **n = 65 clips (35 Personalise takes, out-of-fold
n-best from the frozen v1 `hi_vaani_personal` fold adapters + 30 hi eval clips, base IndicWhisper n-best); no vocabulary or history was passed; the LLM was called on
every clip (`skip=False`)** to isolate the LLM. Pooled WER (summed errors / summed reference words), paired clip bootstrap (10,000 resamples) -> wide CIs.

| Pooled WER, all 65 (strict / translit) | top-1 | best-of-5 | Gemma v2 | Gemma v2h | Sarvam v2 | Sarvam v2h |
|---|---|---|---|---|---|---|
| strict | 44.4 | 36.3 | **40.4** | 42.8 | 42.5 | 42.5 |
| translit | 40.9 | 33.9 | **37.9** | 39.6 | 39.3 | 39.6 |
| gap closed (strict / translit) | | | **50 % / 42 %** | 20 % / 19 % | 23 % / 23 % | 23 % / 19 % |
| improved / worsened clips (strict) | | | 11 / 1 | 10 / 6 | 6 / 1 | 5 / 1 |
| latency mean (ms) | | | 3982* | 4182* | 404 | 590 |

\* Gemma was sharing the 16 GB GPU with the VAANI_HI_XL training job (idle-GPU p50 is ~1 s, see Latency above); Sarvam latency is network round trip. Personal subset (n=35): top-1 52.5, best-of-5 39.3, Gemma v2 44.8, Sarvam v2 48.6 (strict). Eval subset (n=30): top-1 36.6, Gemma v2 36.0, Sarvam v2 36.6; slurred eval (n=10) neither helps (74.2 all).

- **Paired bootstrap (95 % CI, delta in WER points, negative = first better):** Gemma v2 vs top-1 -4.1 [-7.6, -1.4] strict (excludes 0), -3.0 [-6.6, -0.3] translit; Sarvam v2 vs top-1 -1.9 [-3.9, -0.3] strict, -1.6 [-3.6, 0.0] translit; **Gemma v2 vs Sarvam v2 -2.2 [-5.7, +0.3] strict, -1.4 [-5.0, +1.4] translit (CI includes 0: Gemma is ahead but not significantly).**
- **Production skip rule** (LLM skipped on 34 % of these clips): Gemma v2 41.2 / 38.5, Sarvam v2 42.8 / 39.6 (strict / translit); same ordering.
- **Hinglish prompt `prompts/correct_v2h.md` (`prompt_version="v2h"`) did NOT help.** Gemma v2h is worse than v2 by +2.4 pts strict [0.3, 5.8] (picks a non-top-1 hypothesis on 29 of 65 clips vs 19; worsens 6 clips vs 1); Sarvam v2h is the same as v2 (+0.0 [-3.8, 3.2]). The Hinglish framing makes Gemma over-pick completer-looking lower-ranked hypotheses. Kept selectable, **not the default**. Loanword consistency was never the dominant error: the translit metric moves the same way as strict.
- **Recommendation: keep local Gemma v2 for Hindi** (no clear win for Sarvam-105B). Sarvam is ~10x lower latency than Gemma on the shared GPU and has no VRAM cost, but it is not better on accuracy here, and it **sends the Hindi transcript text to Sarvam (ToS section 17.5 allows training on inputs)**. It stays the desktop-off fallback only. Do not make it the default without asking the user.
- Sarvam practicalities: the API returned HTTP 429 on ~15 of 65 rapid calls (the corrector falls back to top-1 correctly); the script retries with back-off and 1 s spacing.

### Per-language backend and prompt
`config.corrector_backend(lang)`: env `CORRECTOR_BACKEND_HI` / `_EN` / `_TA`, else `CORRECTOR_BACKEND`, else `ollama`. `config.corrector_prompt(lang)`: `CORRECTOR_PROMPT_<LANG>`, else `v2`.
`correct(asr, ..., backend=None, prompt_version=None)` resolves both from `asr.lang`; an explicit argument still wins. `ankahi/router.py` and `ankahi/api/stages.py` now default to `None` (the per-language choice). Defaults are unchanged (Gemma, v2 for every language). Needs a backend restart to take effect.

### Hindi biasing (Devanagari forms)
`ankahi/asr/bias_hi.py` + `guard.build_prompt_text`: for `lang="hi"` Roman/English vocabulary is mapped to the Devanagari IndicWhisper writes (curated loanword map, e.g. washroom -> वॉशरूम, time -> टाइम, call -> कॉल; names via ITRANS with final -a read long and no final halant: Dhruv -> ध्रुव, Meera -> मीरा, Dr Sharma -> डॉक्टर शर्मा) instead of being silently dropped. The optional `ANKAHI_HI_BIAS_PHRASES=1` adds the Devanagari loanwords of the Hindi phrase bank (`eval/phrase_bank.csv`) after the personal vocabulary. Tests in `tests/test_asr_guard.py` and `tests/test_correct_v3.py`.
A/B on the 35 Personalise takes (v1 hi_vaani_personal out-of-fold, top-1 pooled WER strict / translit; prompt used only when >= 1.5 s of speech, 25 of 35 takes): no prompt 52.5 / 49.2; vocab ["Dhruv" -> ध्रुव] 50.8 / 47.0; vocab + phrase-bank loanwords 55.2 / 51.4. So the transliterated vocabulary prompt is a small possible gain (n = 35, not significant, one vocab word), while phrase-bank words in the prompt hurt: **phrase biasing stays off by default**.
