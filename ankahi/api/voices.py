"""user_id -> voice_id mapping: in-memory, backed by the voice store (data/voices/*/meta.json)."""

from __future__ import annotations

import threading

from ankahi import config
from ankahi.api import stages

_lock = threading.Lock()
_by_user: dict[str, str] = {}


def set_voice(user_id: str, voice_id: str) -> None:
    with _lock:
        _by_user[user_id] = voice_id


def forget(voice_id: str) -> None:
    with _lock:
        for uid in [u for u, v in _by_user.items() if v == voice_id]:
            _by_user.pop(uid, None)


def voice_for(user_id: str | None) -> str | None:
    """Latest registered voice for the user, or None."""
    if not user_id:
        return None
    with _lock:
        vid = _by_user.get(user_id)
    if vid is not None:  # revocations go through forget(); speak() re-checks consent anyway
        return vid
    found = stages.voices_of(user_id)
    if not found:
        with _lock:
            _by_user.pop(user_id, None)
        return None
    latest = max(found, key=lambda v: (config.DATA / "voices" / v / "meta.json").stat().st_mtime)
    set_voice(user_id, latest)
    return latest
