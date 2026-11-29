"""Cross-stage data contracts. Owned by the orchestrator; see AGENTS.md section 4."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

Lang = Literal["hi", "en", "ta"]


class Timing(BaseModel):
    stage: str  # "vad" | "asr" | "correct" | "tts" | "total"
    ms: float


class VADSegments(BaseModel):
    segments: list[tuple[float, float]]  # (start_s, end_s) where lips are active
    fps: float
    face_found_ratio: float
    timing: Timing


class Hypothesis(BaseModel):
    text: str
    score: float  # mean token log-prob, higher is better
    rank: int  # 0 = model's top-1


class ASRResult(BaseModel):
    lang: Lang
    hypotheses: list[Hypothesis] = Field(min_length=1)
    model_id: str
    adapter_id: str | None = None
    timing: Timing


class Correction(BaseModel):
    sentence: str
    confidence: float = Field(ge=0.0, le=1.0)
    mode: Literal["select", "edit", "fallback_top1"]
    source_rank: int | None = None
    needs_confirm: bool
    backend: Literal["ollama", "sarvam", "openai", "none", "skip"]  # "skip": n-best agreed, no LLM call
    timing: Timing


class ConsentRecord(BaseModel):
    user_id: str
    voice_owner_name: str
    speaker_is_user: bool
    purpose: str
    granted_at: datetime
    revoked_at: datetime | None = None
    # additive (30 Nov): who gave consent. A voice that is not the user's own needs consent from its
    # owner or a guardian, plus the owner's name.
    consent_given_by: Literal["self", "voice_owner", "guardian"] = "self"
    relationship: str | None = None     # e.g. "mother", "public FLEURS speaker"

    @model_validator(mode="after")
    def _check_consent_source(self):
        if self.speaker_is_user:
            if self.consent_given_by != "self":
                raise ValueError("consent_given_by must be 'self' when the voice is the user's own")
        else:
            if self.consent_given_by not in ("voice_owner", "guardian"):
                raise ValueError("cloning someone else's voice needs consent from the voice owner or a guardian")
            if not self.voice_owner_name or not self.voice_owner_name.strip():
                raise ValueError("voice_owner_name is required when the voice is not the user's own")
        return self

    @property
    def label(self) -> str:
        """Human-readable provenance shown in the UI next to the voice."""
        who = self.voice_owner_name.strip()
        if self.speaker_is_user:
            return f"Own voice of {who}, consent by self"
        rel = f" ({self.relationship.strip()})" if self.relationship and self.relationship.strip() else ""
        by = "the voice owner" if self.consent_given_by == "voice_owner" else "guardian"
        return f"Voice of {who}{rel}, consent by {by}"


class SpeakResult(BaseModel):
    wav_b64: str
    sample_rate: int
    engine: Literal["xtts_v2", "indicf5", "sarvam_stock"]
    voice_id: str | None = None
    synthetic: Literal[True] = True
    timing: Timing
