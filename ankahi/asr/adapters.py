"""Per-user LoRA adapters for the ASR base model (M5).

Layout: ``data/adapters/<user_id>/`` holds a PEFT adapter (adapter_config.json +
adapter_model.safetensors) written by ``scripts/asr_lora_train.py`` and a
``meta.json``:

    {"user_id": "F03", "base_model": "openai/whisper-large-v3-turbo",
     "use_adapter": true, "base_val_wer": 0.61, "lora_val_wer": 0.32, ...}

Fallback rule: the training script sets ``use_adapter`` only if the adapter's
validation WER <= the base model's validation WER (held-out part of the user's own
enrolment data). ``transcribe(user_id=...)`` uses the adapter only when meta says so
and the adapter was trained on the base model currently selected; otherwise the base
model is used and ``ASRResult.adapter_id`` stays None.

Adapters are injected into the single resident base model (transformers' PEFT
integration: ``load_adapter`` / ``set_adapter`` / ``disable_adapters``), so only one
model lives on the GPU no matter how many users have adapters.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from pathlib import Path

from ankahi import config

log = logging.getLogger(__name__)

ADAPTER_DIR = config.DATA / "adapters"
_SAFE_ID = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
# Held around "activate adapter + decode" so concurrent requests for different users
# cannot switch the adapter under each other.
infer_lock = threading.RLock()


def adapter_path(user_id: str, root: Path | None = None) -> Path:
    if not _SAFE_ID.match(user_id or ""):
        raise ValueError(f"invalid user_id {user_id!r}")
    return (root or ADAPTER_DIR) / user_id


def read_meta(user_id: str, root: Path | None = None) -> dict | None:
    p = adapter_path(user_id, root) / "meta.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        log.warning("bad adapter meta for %s: %s", user_id, e)
        return None


def effective_id(user_id: str | None, base_model_id: str, root: Path | None = None) -> str | None:
    """Follow a per-language alias: ``data/adapters/<user>/meta.json`` may hold
    ``{"alias_by_base_model": {"<base model id>": "<adapter name>"}}`` so one user id
    ("dhruv") maps to a different adapter for each ASR base model (hi vs en). One level only;
    the target is then resolved with its own ``use_adapter`` / base-model checks. Returns
    ``user_id`` unchanged when there is no alias.
    """
    if not user_id:
        return user_id
    try:
        meta = read_meta(user_id, root)
    except ValueError:
        return user_id
    target = ((meta or {}).get("alias_by_base_model") or {}).get(base_model_id)
    if isinstance(target, str) and _SAFE_ID.match(target):
        return target
    return user_id


def decide(base_val_wer: float, lora_val_wer: float) -> bool:
    """Fallback rule: register the adapter only if it is not worse on validation."""
    return lora_val_wer <= base_val_wer


def resolve(user_id: str | None, base_model_id: str, root: Path | None = None) -> Path | None:
    """Adapter dir to use for this user + base model, or None (= base model)."""
    if not user_id:
        return None
    try:
        path = adapter_path(user_id, root)
    except ValueError:
        log.warning("ignoring invalid user_id %r", user_id)
        return None
    meta = read_meta(user_id, root)
    if not meta:
        return None
    # Evaluation-only override (default OFF, so real users always get the fallback rule):
    # ANKAHI_ASR_FORCE_ADAPTERS=1 applies an adapter even when meta.use_adapter is false,
    # e.g. to score the M6 ablation adapters (SYN, SYN_F03, ...) regardless of their own
    # validation decision.
    if not meta.get("use_adapter") and os.environ.get("ANKAHI_ASR_FORCE_ADAPTERS") != "1":
        return None
    if meta.get("base_model") != base_model_id:
        return None
    if not (path / "adapter_config.json").exists():
        return None
    return path


def activate(loaded, user_id: str | None, path: Path | None) -> str | None:
    """Make `user_id`'s adapter (at `path`) active on `loaded.model`, or disable all
    adapters when path is None. Returns the active adapter id (None = base)."""
    model = loaded.model
    names: set[str] = loaded.adapters
    if path is None or user_id is None:
        if names:
            model.disable_adapters()
        return None
    if user_id not in names:
        model.load_adapter(str(path), adapter_name=user_id)
        names.add(user_id)
        log.info("loaded ASR adapter %s from %s", user_id, path)
    model.set_adapter(user_id)
    model.enable_adapters()
    return user_id
