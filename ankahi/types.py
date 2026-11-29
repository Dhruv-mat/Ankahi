"""Cross-stage data contracts. Owned by the orchestrator; see AGENTS.md section 4."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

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
    backend: Literal["ollama", "sarvam", "openai", "none"]
    timing: Timing


class ConsentRecord(BaseModel):
    user_id: str
    voice_owner_name: str
    speaker_is_user: bool
    purpose: str
    granted_at: datetime
    revoked_at: datetime | None = None


class SpeakResult(BaseModel):
    wav_b64: str
    sample_rate: int
    engine: Literal["xtts_v2", "indicf5", "sarvam_stock"]
    voice_id: str | None = None
    synthetic: Literal[True] = True
    timing: Timing
