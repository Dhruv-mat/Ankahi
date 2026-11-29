"""Voice-cloning consent store.

One JSON file per user in data/consent/<user_id>.json (gitignored). A voice may only be
registered and spoken with while its owner's record exists and is not revoked.
consent.revoke(user_id) sets revoked_at AND deletes every data/voices/<voice_id>/ directory owned by
that user (reference audio, transcript, cached XTTS latents / embeddings).
consent.delete_voice(voice_id) removes ONLY that one voice; the user's consent record is untouched.
A voice that is not the user's own needs consent_given_by "voice_owner" or "guardian" (see ConsentRecord).

Public API: grant, get, is_valid, revoke, delete_voice, voices_of, voice_label.
"""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

from ankahi import config
from ankahi.types import ConsentRecord

CONSENT_DIR = config.DATA / "consent"
VOICES_DIR = config.DATA / "voices"
_ID_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")

__all__ = ["grant", "get", "is_valid", "revoke", "delete_voice", "voices_of", "check_id", "CONSENT_DIR", "VOICES_DIR"]


def check_id(value: str, what: str = "id") -> str:
    """Ids become file names, so allow only [A-Za-z0-9_.-] (no path traversal)."""
    if not isinstance(value, str) or not _ID_RE.match(value) or value in {".", ".."}:
        raise ValueError(f"invalid {what}: {value!r}")
    return value


def _path(user_id: str) -> Path:
    return CONSENT_DIR / f"{check_id(user_id, 'user_id')}.json"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _save(rec: ConsentRecord) -> None:
    CONSENT_DIR.mkdir(parents=True, exist_ok=True)
    p = _path(rec.user_id)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(rec.model_dump_json(indent=2), encoding="utf-8")
    tmp.replace(p)


def grant(
    user_id: str,
    voice_owner_name: str,
    speaker_is_user: bool,
    purpose: str,
    granted_at: datetime | None = None,
    consent_given_by: str = "self",
    relationship: str | None = None,
) -> ConsentRecord:
    """Store (or replace, e.g. after a revoke) the consent record for `user_id`."""
    if not voice_owner_name or not voice_owner_name.strip():
        raise ValueError("voice_owner_name is required")
    if not purpose or not purpose.strip():
        raise ValueError("purpose is required")
    rec = ConsentRecord(
        user_id=check_id(user_id, "user_id"),
        voice_owner_name=voice_owner_name.strip(),
        speaker_is_user=bool(speaker_is_user),
        purpose=purpose.strip(),
        granted_at=granted_at or _now(),
        revoked_at=None,
        consent_given_by=consent_given_by,
        relationship=relationship.strip() if relationship and relationship.strip() else None,
    )  # ConsentRecord validates: speaker_is_user=False needs voice_owner/guardian consent + owner name
    _save(rec)
    return rec


def get(user_id: str) -> ConsentRecord | None:
    p = _path(user_id)
    if not p.exists():
        return None
    return ConsentRecord.model_validate_json(p.read_text(encoding="utf-8"))


def is_valid(user_id: str, consent: ConsentRecord | None = None) -> bool:
    """True iff a stored, unrevoked record exists for `user_id`.

    If `consent` is given (e.g. the record sent with a /voices request) it must also be for
    this user, unrevoked, and match the stored record (owner name + granted_at).
    """
    try:
        stored = get(user_id)
    except (ValueError, OSError):
        return False
    if stored is None or stored.revoked_at is not None or stored.user_id != user_id:
        return False
    if consent is not None:
        if consent.user_id != user_id or consent.revoked_at is not None:
            return False
        if consent.voice_owner_name != stored.voice_owner_name or consent.granted_at != stored.granted_at:
            return False
        if consent.consent_given_by != stored.consent_given_by:
            return False
    return True


def voices_of(user_id: str) -> list[str]:
    """voice_ids whose meta.json says they belong to `user_id`."""
    out = []
    if not VOICES_DIR.exists():
        return out
    for meta in VOICES_DIR.glob("*/meta.json"):
        try:
            if json.loads(meta.read_text(encoding="utf-8")).get("user_id") == user_id:
                out.append(meta.parent.name)
        except (OSError, json.JSONDecodeError):
            continue
    return sorted(out)


def revoke(user_id: str) -> ConsentRecord | None:
    """Mark the record revoked and delete all of the user's reference audio + embeddings.

    Files are deleted even if no consent record exists. Returns the updated record (or None).
    """
    check_id(user_id, "user_id")
    for vid in voices_of(user_id):
        shutil.rmtree(VOICES_DIR / vid, ignore_errors=False)
    try:
        rec = get(user_id)
    except ValueError:  # legacy / invalid record on disk: nothing valid to mark, files are already gone
        rec = None
    if rec is not None and rec.revoked_at is None:
        rec = rec.model_copy(update={"revoked_at": _now()})
        _save(rec)
    # in-process caches (loaded latents) must go too
    try:
        from ankahi.tts import _forget_user

        _forget_user(user_id)
    except ImportError:
        pass
    return rec


def voice_label(voice_id: str) -> str | None:
    """The provenance label stored with a voice (None if the voice does not exist)."""
    meta = VOICES_DIR / check_id(voice_id, "voice_id") / "meta.json"
    try:
        return json.loads(meta.read_text(encoding="utf-8")).get("label")
    except (OSError, json.JSONDecodeError):
        return None


def delete_voice(voice_id: str) -> bool:
    """Delete ONLY this voice (reference, transcript, XTTS latents, IndicF5 reference copy).

    The owner's ConsentRecord is left as it is, so their other voices keep working. Returns True if a
    directory was removed. In-memory latents for this voice are dropped too.
    """
    d = VOICES_DIR / check_id(voice_id, "voice_id")
    existed = d.exists()
    if existed:
        shutil.rmtree(d, ignore_errors=False)
    try:
        from ankahi.tts import _forget_voice

        _forget_voice(voice_id)
    except ImportError:
        pass
    return existed
