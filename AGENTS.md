# AGENTS.md: roles, contracts, handoffs

The orchestrator (the main Claude Code session) owns this file. Subagents may propose changes to contracts but must not make them. Agent definitions live in `.claude/agents/`.

## 1. Hierarchy

```
orchestrator (main session, Opus): plans, assigns, integrates, owns contracts + CLAUDE.md
├── researcher           verify papers/repos/licences -> docs/research/
├── asr-engineer         ankahi/asr/        n-best, WER/CER, LoRA adapters
├── correction-engineer  ankahi/correct/    n-best -> sentence + confidence
├── voice-engineer       ankahi/tts/, ankahi/consent/   cloning, consent, similarity
├── vision-engineer      ankahi/vad/, web/src/vad*      MediaPipe visual VAD
├── app-engineer         ankahi/api/, ankahi/fallback/, web/, deploy/
└── evaluator            eval/, docs/results.md, docs/reviews/  (never edits product code)
```

Working rules (from Anthropic's "Building effective agents" and "Multi-agent research system"; see `docs/research/agent-architecture.md`):
- Delegate only work that is **self-contained against a contract**. Cross-stage glue code is written by the orchestrator.
- Run at most 3 subagents in parallel, and only when their file scopes don't overlap. Use `isolation: worktree` if two agents must touch the repo at the same time.
- Subagents do not spawn further subagents.
- The **runtime** pipeline is a fixed workflow (VAD -> ASR -> correction -> TTS), not an agent loop.
- The evaluator never reviews code it wrote; engineers never report their own accuracy numbers as final.

## 2. Delegation prompt format (orchestrator -> subagent)

Each delegation states:
1. **Objective**: one sentence.
2. **Contract**: which section of this file applies.
3. **Boundaries**: allowed paths, what not to touch, download/cost limits.
4. **Done-criteria**: tests/commands that must pass.
5. **Output location**: file paths for notes/logs.

## 3. Handoff format (subagent -> orchestrator)

Return exactly this block and nothing more. Long output goes to files.

```
STATUS: done | blocked | partial
FILES: <changed/created paths>
NOTES: <path to notes/log file, if any>
- <bullet 1: what was done / key number>
- <bullet 2>
- <bullet 3 (max 5)>
QUESTIONS: <anything needing a user decision, or "none">
```

## 4. Interface contracts (Python, `ankahi/types.py`)

All stages exchange pydantic models. Audio inside the backend is always **16 kHz mono float32 numpy** unless stated otherwise. Languages: `Lang = Literal["hi", "en", "ta"]`.

```python
class Timing(BaseModel):            # every stage returns one
    stage: str                      # "vad" | "asr" | "correct" | "tts" | "total"
    ms: float

class VADSegments(BaseModel):
    segments: list[tuple[float, float]]   # (start_s, end_s) where lips are active
    fps: float
    face_found_ratio: float               # fraction of frames with a face
    timing: Timing

class Hypothesis(BaseModel):
    text: str
    score: float                    # mean token log-prob (higher = better); minus nbest.LOOP_PENALTY (3.0)
                                    # when a repetition loop was collapsed (orchestrator-approved 29 Nov)
    rank: int                       # 0 = model's top-1
    word_conf: list[tuple[str, float]] | None = None   # additive 29 Nov: per word of text.split(): min token prob 0..1; None = not aligned
    compression_ratio: float | None = None             # additive 29 Nov: gzip ratio of the raw decoded text (Whisper rule, > 2.4 repetitive)

class ASRResult(BaseModel):
    lang: Lang
    hypotheses: list[Hypothesis]    # 1..n_best items, lexically distinct (deduped on normalised text),
                                    # sorted by score; clean speech may legitimately give 1
    model_id: str
    adapter_id: str | None          # LoRA adapter used, None = base
    timing: Timing
    # additive 29 Nov (hallucination guard, docs/asr-notes.md): fillers / failed Whisper rules are REMOVED from
    # `hypotheses`. If nothing survives: no_speech=True, reliable=False and `hypotheses` is ONE sentinel
    # Hypothesis(text="", score=-10, rank=0) (keeps hypotheses[0] valid; never a filler transcript).
    no_speech: bool = False
    reliable: bool = True           # False also when the model's own top-1 was rejected but a lower beam survived
    reject_reason: str | None = None   # "vad"|"no_speech"|"filler"|"compression"|"low_logprob"
    no_speech_prob: float | None = None
    speech_span_s: tuple[float, float] | None = None   # VAD-trimmed span kept (seconds in the input clip)
    prompt_text: str | None = None  # biasing prompt used (vocab + last turn)

class Correction(BaseModel):
    sentence: str
    confidence: float               # 0..1
    mode: Literal["select", "edit", "fallback_top1"]
    source_rank: int | None         # hypothesis chosen (select mode)
    needs_confirm: bool             # UI must ask the user before speaking
    backend: Literal["ollama", "sarvam", "openai", "none", "skip"]  # "skip" = n-best agreed, LLM not called
    timing: Timing
    no_speech: bool = False         # additive 29 Nov: "Didn't catch that" (sentence "", needs_confirm True, backend "none")

class ConsentRecord(BaseModel):
    user_id: str
    voice_owner_name: str
    speaker_is_user: bool           # voice owner = the person using Ankahi
    purpose: str                    # "speak on my behalf in Ankahi"
    granted_at: datetime
    revoked_at: datetime | None = None
    consent_given_by: Literal["self", "voice_owner", "guardian"] = "self"   # additive, 30 Nov
    relationship: str | None = None          # e.g. "mother"; shown in the voice label
    # validated: speaker_is_user=False requires consent_given_by in {voice_owner, guardian} and a
    # non-empty voice_owner_name; speaker_is_user=True requires "self". `.label` gives the UI text,
    # e.g. "Voice of Asha (mother), consent by guardian" (also stored in the voice's meta.json).

class SpeakResult(BaseModel):
    wav_b64: str
    sample_rate: int
    engine: Literal["xtts_v2", "indicf5", "sarvam_stock"]
    voice_id: str | None
    synthetic: Literal[True] = True
    timing: Timing
```

Public functions (the only cross-module entry points):

| Module | Function |
|---|---|
| `ankahi.vad` | `lip_activity(frames_or_path) -> VADSegments` |
| `ankahi.asr` | `transcribe(audio, lang, user_id=None, n_best=5, *, context=None, vocab=None) -> ASRResult` (`context` = last turn, `vocab` = personal words: bias the decoder prompt only; VAD trim + hallucination guard on by default, `ANKAHI_ASR_GUARD=0` off) |
| `ankahi.correct` | `correct(asr, history: list[str], vocab: list[str], backend="ollama") -> Correction` |
| `ankahi.tts` | `register_voice(user_id, ref_wav, ref_text, consent) -> str`, `speak(text, lang, voice_id) -> SpeakResult`, `revoke_voice(voice_id)` (removes ONLY that voice; consent record kept; `ankahi.consent.revoke(user_id)` withdraws consent + deletes all), `voice_info(voice_id)` (label), `speak(..., seed=None, temperature=0.7, verify_lang=False)` |
| `ankahi.tts.similarity` | `similarity(ref_wav, synth_wav) -> float` |

## 5. HTTP API contract (`/api/v1`)

Auth: every endpoint except `/health` requires `Authorization: Bearer $ANKAHI_API_TOKEN` when that env var is set. When it is unset, requests arriving via the tunnel/proxy are refused (403); local requests are allowed for development.

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/health` | none | `{mode: "local"\|"fallback", models_loaded: {...}}` |
| POST | `/utterance` | multipart: `audio` (wav/webm), `lang`, `user_id`, `history` (json) | `{asr: ASRResult, correction: Correction, speech: SpeakResult \| null, timings: [Timing]}`. `speech` is null when `needs_confirm`. |
| POST | `/speak` | json: `{text, lang, voice_id}` | `SpeakResult` (after the user confirms or edits) |
| POST | `/voices` | multipart: `reference` (wav), `ref_text`, `consent` (json `ConsentRecord`) | `{voice_id}`, or 400 without consent |
| DELETE | `/voices/{voice_id}` | none | `{revoked: true}`; deletes reference + embeddings |

Additive fields (orchestrator-approved after the M4 review): `/utterance` also accepts `vocab` (json list) and returns `mode`, `mock`, `mocked`, `speech_status`, `voice_id`, `candidates` (list[str], up to 3, from `ankahi.correct.top_candidates`, corrector's choice first); `/speak` accepts an optional `user_id` (looks up the user's voice when `voice_id` is omitted). `?mode=fallback` or the `X-Ankahi-Mode` header selects fallback mode per request. Fallback provider errors return 502.

Router fields (orchestrator-approved 29 Nov): `/utterance` accepts an optional `video` (webcam clip of the hold, used for phrase-bank matching, deleted after use) and returns `tier` (asr | phrasebank+correct | correct | none) and `match` (top phrase-bank hits with fused/audio/visual scores).

Visual VAD runs in the browser; the frontend uploads only lip-active audio. The Python VAD is used for offline eval and demo videos.

## 6. Definition of done (every task)

- [ ] Meets the done-criteria in the agent file and the delegation prompt.
- [ ] Tests for the touched module pass: `uv run pytest tests/test_<module>*`.
- [ ] Per-stage timing is logged.
- [ ] No secrets, voice references, or datasets in git.
- [ ] Contract unchanged, or the change was approved by the orchestrator and recorded here.
- [ ] Handoff block returned; long output written to `docs/` or `logs/`.
- [ ] For milestones: the evaluator has reviewed it (`docs/reviews/<milestone>.md`).
