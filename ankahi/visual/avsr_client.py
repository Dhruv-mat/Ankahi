"""Windows-side client for the Auto-AVSR worker running in WSL (127.0.0.1:8020).

Start the worker with scripts/avsr_worker.ps1. All calls raise AvsrUnavailable with a clear message when the
worker is not running, so callers can degrade gracefully (the visual channel is optional).
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

BASE_URL = os.environ.get("ANKAHI_AVSR_URL", "http://127.0.0.1:8020")


class AvsrUnavailable(RuntimeError):
    """The worker is not reachable (or timed out)."""


class AvsrError(RuntimeError):
    """The worker answered with an error."""


def to_wsl_path(p: str | os.PathLike) -> str:
    """C:\\Users\\x\\a.webm -> /mnt/c/Users/x/a.webm. POSIX /mnt/... paths pass through."""
    s = str(p)
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", s)
    if m:
        return f"/mnt/{m.group(1).lower()}/" + m.group(2).replace("\\", "/")
    if s.startswith("/"):
        return s
    return to_wsl_path(Path(s).resolve())  # relative -> absolute Windows path first


def from_wsl_path(p: str) -> str:
    """/mnt/c/Users/x -> C:\\Users\\x. Paths inside the WSL filesystem are returned unchanged."""
    m = re.match(r"^/mnt/([a-zA-Z])/(.*)$", p)
    return f"{m.group(1).upper()}:\\" + m.group(2).replace("/", "\\") if m else p


def _call(method: str, path: str, body: dict | None, timeout: float, base_url: str | None = None) -> dict:
    url = (base_url or BASE_URL).rstrip("/") + path
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = json.loads(e.read().decode()).get("detail", "")
        except Exception:
            pass
        raise AvsrError(f"AVSR worker returned HTTP {e.code}: {detail}") from e
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
        raise AvsrUnavailable(
            f"Auto-AVSR worker not reachable at {url} ({e}). Start it with scripts/avsr_worker.ps1 "
            "(WSL; the model takes ~15 s to load)."
        ) from e


def health(timeout: float = 2.0, base_url: str | None = None) -> dict:
    return _call("GET", "/health", None, timeout, base_url)


def is_up(timeout: float = 1.0, base_url: str | None = None) -> bool:
    try:
        return bool(health(timeout, base_url).get("ok"))
    except (AvsrUnavailable, AvsrError):
        return False


def features(video: str | os.PathLike, out_dir: str | os.PathLike | None = None, timeout: float = 120.0,
             base_url: str | None = None) -> dict:
    """ROI + VSR encoder. Returns {ok, feats_path, mean_path (Windows paths), shape, stats}; ok False if no face."""
    body = {"video": to_wsl_path(video)}
    if out_dir:
        body["out_dir"] = to_wsl_path(out_dir)
    r = _call("POST", "/features", body, timeout, base_url)
    for k in ("feats_path", "mean_path"):
        if r.get(k):
            r[k] = from_wsl_path(r[k])
    return r


def load_features(video: str | os.PathLike, **kw) -> tuple[np.ndarray, np.ndarray] | None:
    """(T x D frame features, D mean vector), or None when no face was found."""
    r = features(video, **kw)
    if not r.get("ok"):
        return None
    return np.load(r["feats_path"]), np.load(r["mean_path"])


def vsr(video: str | os.PathLike, nbest: int = 5, timeout: float = 180.0, base_url: str | None = None) -> dict:
    """English VSR n-best: {ok, nbest: [{text, score}], stats}."""
    return _call("POST", "/vsr", {"video": to_wsl_path(video), "nbest": nbest}, timeout, base_url)
