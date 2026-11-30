"""Ankahi HTTP API (AGENTS.md section 5), mounted under /api/v1.

    uv run uvicorn ankahi.api.main:app --port 8000

Modes: ANKAHI_MODE=local|fallback (default local). For testing, override per request with the
query parameter `?mode=fallback` or the header `X-Ankahi-Mode: fallback`.
local    = Whisper n-best -> Gemma (Ollama) correction -> cloned voice (XTTS v2 / IndicF5)
fallback = Sarvam STT top-1 -> correction backend "sarvam" -> Sarvam stock voice (mocked
           while SARVAM_API_KEY is empty; responses then carry `mock: true`).
Per-request stage timings go to logs/api_timings.jsonl.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import tempfile

from fastapi import APIRouter, Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ValidationError

from ankahi import config, router as tier_router
from ankahi.api import audio, record, stages, voices
from ankahi.api.stages import StageUnavailable
from ankahi.fallback.sarvam import SarvamError
from ankahi.types import ConsentRecord, Timing

log = logging.getLogger("ankahi.api")

LANGS = ("hi", "en", "ta")
MODES = ("local", "fallback")
TIMINGS_LOG = Path(__file__).resolve().parents[2] / "logs" / "api_timings.jsonl"
MAX_HISTORY = 10
_ID_OK = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")

_state: dict = {"warmup": "not_started"}


# ---------------------------------------------------------------- helpers


def default_mode() -> str:
    m = os.getenv("ANKAHI_MODE", "local").strip().lower()
    return m if m in MODES else "local"


def resolve_mode(query: str | None, header: str | None) -> str:
    for v in (query, header):
        if v:
            v = v.strip().lower()
            if v not in MODES:
                raise HTTPException(400, f"mode must be one of {MODES}")
            return v
    return default_mode()


class Clock:
    """Wall-clock per stage, including model load (the stage's own Timing excludes loading)."""

    def __init__(self) -> None:
        self.t0 = time.perf_counter()
        self.timings: list[Timing] = []

    def run(self, stage: str, fn, *args, **kwargs):
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            self.timings.append(Timing(stage=stage, ms=round((time.perf_counter() - start) * 1000, 1)))

    def finish(self) -> list[Timing]:
        self.timings.append(Timing(stage="total", ms=round((time.perf_counter() - self.t0) * 1000, 1)))
        return self.timings


def log_timings(endpoint: str, mode: str, timings: list[Timing], **extra) -> None:
    try:
        TIMINGS_LOG.parent.mkdir(exist_ok=True)
        rec = {"ts": time.time(), "endpoint": endpoint, "mode": mode, **extra,
               "timings": {t.stage: t.ms for t in timings}}
        with TIMINGS_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError as e:
        log.warning("could not write %s: %s", TIMINGS_LOG, e)


def _json_list(raw: str | None, field: str) -> list[str]:
    if raw is None or not raw.strip():
        return []
    try:
        val = json.loads(raw)
    except json.JSONDecodeError as e:
        raise HTTPException(400, f"{field} must be a JSON list of strings") from e
    if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
        raise HTTPException(400, f"{field} must be a JSON list of strings")
    return val


def _check_lang(lang: str) -> str:
    if lang not in LANGS:
        raise HTTPException(400, f"lang must be one of {LANGS}")
    return lang


def _check_id(value: str, what: str) -> str:
    if not value or len(value) > 64 or not set(value) <= _ID_OK or value in {".", ".."}:
        raise HTTPException(400, f"invalid {what}: use 1-64 chars of A-Z a-z 0-9 _ . -")
    return value


def _decode(data: bytes, sr: int = audio.SR):
    try:
        return audio.decode(data, sr=sr, max_seconds=audio.MAX_SECONDS)
    except audio.AudioTooLong as e:
        raise HTTPException(413, str(e)) from e
    except audio.AudioError as e:
        raise HTTPException(400, str(e)) from e


def _mocked(mode: str) -> dict[str, bool]:
    if mode == "local":
        return {"stt": False, "correct": False, "tts": False}
    return stages.fallback_mocked()


# ---------------------------------------------------------------- app


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Pre-load Gemma in the background; never block startup on it.
    if default_mode() == "local" and os.getenv("ANKAHI_WARMUP", "1") != "0":
        _state["warmup"] = "running"

        def _run():
            _state["warmup"] = "ok" if stages.warmup() else "failed"

        threading.Thread(target=_run, name="ankahi-warmup", daemon=True).start()
    else:
        _state["warmup"] = "skipped"
    yield


app = FastAPI(title="Ankahi API", version="0.4.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.ALLOWED_ORIGINS,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-Ankahi-Mode"],
)

# Requests that came through Cloudflare Tunnel / a proxy carry these headers.
_PROXY_HEADERS = ("cf-connecting-ip", "x-forwarded-for", "cf-ray")


# Public "try mode" guardrails. Anything that reaches the backend through the tunnel or another machine is a
# public visitor; only the desktop itself (loopback, no proxy headers) is the admin.
RATE_PER_MIN = int(os.getenv("ANKAHI_RATE_PER_MIN", "20"))
PUBLIC_MAX_AUDIO_S = float(os.getenv("ANKAHI_PUBLIC_MAX_AUDIO_S", "15"))
CLONING_NOTE = "Own-voice cloning is available after consented enrolment."
_hits: dict[str, list[float]] = {}
_hits_lock = threading.Lock()


def _client_id(request: Request) -> str:
    return request.headers.get("cf-connecting-ip") or (request.client.host if request.client else "unknown")


def is_public(request: Request) -> bool:
    if any(h in request.headers for h in _PROXY_HEADERS):
        return True
    host = request.client.host if request.client else ""
    return host not in ("127.0.0.1", "::1", "localhost", "testclient")


def guard(request: Request) -> None:
    """Per-IP rate limit for public visitors (default 20 requests / minute)."""
    request.state.public = is_public(request)
    if not request.state.public or request.method == "GET":
        return
    client, now = _client_id(request), time.time()
    with _hits_lock:
        recent = [t for t in _hits.get(client, []) if now - t < 60]
        if len(recent) >= RATE_PER_MIN:
            _hits[client] = recent
            raise HTTPException(429, "Too many requests from this address; please wait a minute and try again.")
        recent.append(now)
        _hits[client] = recent


def admin_only(request: Request) -> None:
    """Enrolment, recording sessions, voice management and personal models: only from the desktop itself."""
    if is_public(request):
        raise HTTPException(403, f"This feature is only available on the Ankahi desktop. {CLONING_NOTE}")


# Public sample voices (public-domain / CC-BY dataset speakers, registered through the consent path) used for
# public visitors' speech output. Override with ANKAHI_PUBLIC_VOICE_<LANG>.
PUBLIC_VOICE = {"en": os.getenv("ANKAHI_PUBLIC_VOICE_EN", "v_7dfbe7372f9b"),
                "hi": os.getenv("ANKAHI_PUBLIC_VOICE_HI", "v_5cd1fc1cdbe8"),
                "ta": os.getenv("ANKAHI_PUBLIC_VOICE_TA", "v_0a6bdcd9a47d")}


router = APIRouter(prefix="/api/v1")
protected = APIRouter(prefix="/api/v1", dependencies=[Depends(guard)])
admin = APIRouter(prefix="/api/v1", dependencies=[Depends(guard), Depends(admin_only)])


@router.get("/health")
def health(request: Request, mode: str | None = Query(None), x_ankahi_mode: str | None = Header(None)):
    m = resolve_mode(mode, x_ankahi_mode)
    mocked = _mocked(m)
    return {
        "public": is_public(request),
        "cloning_note": CLONING_NOTE,
        "max_audio_s": PUBLIC_MAX_AUDIO_S,
        "status": "ok",
        "mode": m,
        "default_mode": default_mode(),
        "models_loaded": stages.models_loaded(),
        "warmup": _state["warmup"],
        "tts_available": stages.tts_available() if m == "local" else True,
        "ffmpeg": audio.ffmpeg_available(),
        "mock": any(mocked.values()),
        "mocked": mocked,
    }


MAX_VIDEO_BYTES = 20 * 1024 * 1024


def _save_video(video: UploadFile | None) -> str | None:
    """Spool the optional webcam clip to a temp file for visual phrase matching (deleted after the request)."""
    if video is None or not video.filename:
        return None
    data = video.file.read(MAX_VIDEO_BYTES + 1)
    if not data or len(data) > MAX_VIDEO_BYTES:
        return None  # empty or oversized: match on audio alone
    suffix = ".mp4" if "mp4" in (video.content_type or "") or (video.filename or "").endswith(".mp4") else ".webm"
    with tempfile.NamedTemporaryFile(prefix="ankahi_vid_", suffix=suffix, delete=False) as f:
        f.write(data)
        return f.name


@protected.post("/utterance")
def utterance(
    request: Request,
    audio_file: UploadFile = File(..., alias="audio"),
    lang: str = Form(...),
    user_id: str = Form(""),
    history: str = Form("[]"),
    vocab: str = Form("[]"),
    video: UploadFile | None = File(None),
    mode: str | None = Query(None),
    x_ankahi_mode: str | None = Header(None),
):
    m = resolve_mode(mode, x_ankahi_mode)
    lang = _check_lang(lang)
    if user_id:
        _check_id(user_id, "user_id")
    hist = _json_list(history, "history")[-MAX_HISTORY:]
    voc = _json_list(vocab, "vocab")
    clock = Clock()
    data = audio_file.file.read()
    y = clock.run("decode", _decode, data)
    del data  # audio is processed in memory only and never stored
    public = getattr(request.state, "public", False)
    if public:
        user_id = ""  # personal models / phrase banks / cloned voices are for the enrolled owner only
        if len(y) / 16000 > PUBLIC_MAX_AUDIO_S + 0.5:
            raise HTTPException(413, f"In try mode a clip can be at most {PUBLIC_MAX_AUDIO_S:.0f} seconds.")

    mocked = {"stt": False, "correct": False, "tts": False}
    speech, speech_status, voice_id = None, "ok", None
    tier, match_hits, route_candidates = "correct", [], None
    video_path = None
    try:
        if m == "local":
            video_path = _save_video(video)
            rr = clock.run("route", tier_router.route, y, lang, user_id or None, hist, voc, video_path, "ollama")
            asr, correction, tier, match_hits, route_candidates = rr.asr, rr.correction, rr.tier, rr.match, rr.candidates
            clock.timings.pop()  # the wall-clock "route" total is replaced by the router's own stage timings
            clock.timings.extend(rr.timings)
        else:
            asr, mocked["stt"] = clock.run("asr", stages.fallback_stt, y, lang)
            correction = clock.run("correct", stages.correct, asr, hist, voc, "sarvam")
            mocked["correct"] = stages.fallback_mocked()["correct"]
            tier = "none" if correction.no_speech else "correct"
    except StageUnavailable as e:
        raise HTTPException(503, str(e)) from e
    except SarvamError as e:
        raise HTTPException(502, f"fallback speech service failed: {e}") from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    finally:
        if video_path:
            Path(video_path).unlink(missing_ok=True)

    if correction.needs_confirm:
        speech_status = "needs_confirm"
    elif m == "fallback":
        try:
            speech, mocked["tts"] = clock.run("tts", stages.fallback_tts, correction.sentence, lang)
        except Exception as e:  # noqa: BLE001 - the text result is still useful
            log.warning("fallback tts failed: %s", e)
            speech_status = f"tts_error: {e}"
    else:
        voice_id = voices.voice_for(user_id)
        if voice_id is None:
            speech_status = "no_voice"
        else:
            try:
                speech = clock.run("tts", stages.speak, correction.sentence, lang, voice_id)
            except StageUnavailable:
                speech_status = "tts_unavailable"
            except PermissionError:
                speech_status = "no_consent"
            except Exception as e:  # noqa: BLE001
                log.warning("tts failed: %s", e)
                speech_status = f"tts_error: {type(e).__name__}: {e}"

    candidates = route_candidates if route_candidates is not None else stages.candidates(asr, correction)
    timings = clock.finish()
    log_timings("utterance", m, timings, lang=lang, needs_confirm=correction.needs_confirm,
                speech=speech is not None, tier=tier, match_top=round(match_hits[0]["score"], 3) if match_hits else None)
    return {
        "asr": asr.model_dump(mode="json"),
        "correction": correction.model_dump(mode="json"),
        "candidates": candidates,
        "tier": tier,
        "match": match_hits,
        "speech": speech.model_dump(mode="json") if speech else None,
        "timings": [t.model_dump() for t in timings],
        "mode": m,
        "mock": any(mocked.values()),
        "mocked": mocked,
        "speech_status": speech_status,
        "voice_id": voice_id,
    }


class SpeakBody(BaseModel):
    text: str
    lang: Literal["hi", "en", "ta"]
    voice_id: str | None = None
    user_id: str | None = None  # optional: look up the user's voice when voice_id is omitted


@protected.post("/speak")
def speak(request: Request, body: SpeakBody, mode: str | None = Query(None), x_ankahi_mode: str | None = Header(None)):
    m = resolve_mode(mode, x_ankahi_mode)
    if not body.text.strip():
        raise HTTPException(400, "text is empty")
    clock = Clock()
    is_mock = False
    try:
        if m == "fallback":
            res, is_mock = clock.run("tts", stages.fallback_tts, body.text, body.lang)
        else:
            if getattr(request.state, "public", False):
                # public visitors: never a cloned voice; a consented public sample voice for the language
                vid = PUBLIC_VOICE.get(body.lang)
                if not vid or not (config.DATA / "voices" / vid / "meta.json").exists():
                    vid = None
            else:
                vid = body.voice_id or voices.voice_for(body.user_id)
            if not vid:
                # No consented voice yet: speak in a stock (non-cloned) voice so the patient is never silent.
                # Sarvam bulbul stock speaker; only the sentence text is sent. Labelled engine "sarvam_stock".
                res, is_mock = clock.run("tts", stages.fallback_tts, body.text, body.lang)
            else:
                _check_id(vid, "voice_id")
                res = clock.run("tts", stages.speak, body.text, body.lang, vid)
    except StageUnavailable as e:
        raise HTTPException(503, f"speech unavailable: {e}") from e
    except SarvamError as e:
        raise HTTPException(502, f"fallback speech service failed: {e}") from e
    except PermissionError as e:
        raise HTTPException(403, str(e)) from e
    except NotImplementedError as e:
        raise HTTPException(503, str(e)) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    timings = clock.finish()
    log_timings("speak", m, timings, lang=body.lang)
    return {**res.model_dump(mode="json"), "mode": m, "mock": is_mock, "timings": [t.model_dump() for t in timings]}


@admin.post("/voices")
def register(
    reference: UploadFile | None = File(None),
    ref_text: str = Form(""),
    consent: str | None = Form(None),
    mode: str | None = Query(None),
    x_ankahi_mode: str | None = Header(None),
):
    m = resolve_mode(mode, x_ankahi_mode)
    # Consent is checked before anything else touches the reference audio.
    if not consent or not consent.strip():
        raise HTTPException(400, "consent is required before a voice can be registered")
    try:
        rec = ConsentRecord.model_validate_json(consent)
    except ValidationError as e:
        raise HTTPException(400, f"invalid consent record: {e.errors()[0].get('msg')}") from e
    if rec.revoked_at is not None:
        raise HTTPException(400, "consent record is revoked")
    if not rec.voice_owner_name.strip() or not rec.purpose.strip():
        raise HTTPException(400, "consent needs the voice owner's name and the purpose")
    _check_id(rec.user_id, "user_id")
    if m == "fallback":
        raise HTTPException(409, "voice cloning is not available in fallback mode (stock voice only)")
    if reference is None:
        raise HTTPException(400, "reference audio is required")
    if not stages.tts_available():
        raise HTTPException(503, "voice cloning module is not ready")

    clock = Clock()
    y = clock.run("decode", _decode, reference.file.read(), 24000)
    try:
        stored = stages.grant_consent(rec)
        voice_id = clock.run("register", stages.register_voice, rec.user_id, y, 24000, ref_text, stored)
    except StageUnavailable as e:
        raise HTTPException(503, str(e)) from e
    except PermissionError as e:
        raise HTTPException(403, str(e)) from e
    except NotImplementedError as e:
        raise HTTPException(503, str(e)) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    voices.set_voice(rec.user_id, voice_id)
    log_timings("voices", m, clock.finish())
    return {"voice_id": voice_id}


@admin.get("/voices/{voice_id}")
def voice_meta(voice_id: str):
    """Public voice metadata for the UI (who, relationship, consent by, label). No audio."""
    _check_id(voice_id, "voice_id")
    try:
        return stages.voice_info(voice_id)
    except StageUnavailable as e:
        raise HTTPException(503, str(e)) from e
    except (ValueError, FileNotFoundError, KeyError) as e:
        raise HTTPException(404, "unknown voice") from e


@admin.delete("/voices/{voice_id}")
def revoke(voice_id: str):
    _check_id(voice_id, "voice_id")
    try:
        stages.revoke_voice(voice_id)
    except StageUnavailable as e:
        raise HTTPException(503, str(e)) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    voices.forget(voice_id)
    return {"revoked": True}


admin.include_router(record.router)
app.include_router(router)
app.include_router(protected)
app.include_router(admin)

# Built frontend (web/dist) served from the same origin, AFTER the API routers.
WEB_DIST = Path(__file__).resolve().parents[2] / "web" / "dist"


class _Web(StaticFiles):
    async def get_response(self, path, scope):
        if scope["method"] not in ("GET", "HEAD"):
            raise HTTPException(404, "Not Found")  # unknown API paths stay 404, not 405
        return await super().get_response(path, scope)


if WEB_DIST.is_dir():

    @app.get("/record", include_in_schema=False)
    def record_page():
        return FileResponse(WEB_DIST / "record.html")

    app.mount("/", _Web(directory=WEB_DIST, html=True), name="web")
else:

    @app.get("/")
    def root(request: Request):
        return {"name": "Ankahi API", "docs": str(request.url_for("swagger_ui_html")), "health": "/api/v1/health"}
