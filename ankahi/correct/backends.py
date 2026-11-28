"""LLM backends for correction. Each returns the raw parsed JSON dict or raises BackendError.

- OllamaBackend: local gemma3:12b via POST /api/chat with a JSON-schema `format`.
- SarvamBackend: Sarvam chat completions (UNTESTED, no API key available).
- MockBackend: stands in for Sarvam when SARVAM_API_KEY is empty; returns top-1, low confidence.
"""

from __future__ import annotations

import json
import os
import logging
import re

import httpx

from ankahi import config
from ankahi.correct.prompt import SCHEMA

log = logging.getLogger("ankahi.correct")

TIMEOUT_S = 15.0
KEEP_ALIVE = "5m"
MAX_TOKENS = 256

# Read at call time so tests can monkeypatch them.
OLLAMA_HOST = config.OLLAMA_HOST
OLLAMA_MODEL = config.OLLAMA_MODEL
SARVAM_URL = "https://api.sarvam.ai/v1/chat/completions"
# docs.sarvam.ai (checked 2026-11-27) lists sarvam-105b / sarvam-105b-conversations; sarvam-m is
# no longer in the chat-completions enum. Override with SARVAM_CHAT_MODEL if needed.
SARVAM_MODEL = os.getenv("SARVAM_CHAT_MODEL", "sarvam-105b")

_client: httpx.Client | None = None


def client() -> httpx.Client:
    """Shared keep-alive HTTP client so correct() is cheap to call in a loop."""
    global _client
    if _client is None or _client.is_closed:
        _client = httpx.Client(timeout=httpx.Timeout(TIMEOUT_S, connect=3.0))
    return _client


def client_url(host: str) -> str:
    """Turn an OLLAMA_HOST value into a URL a client can connect to.

    OLLAMA_HOST is also the *server bind* variable, so it is often "0.0.0.0:11435" (no scheme,
    wildcard address). Wildcards are not connectable on Windows: map them to loopback.
    """
    h = (host or "").strip() or "http://localhost:11434"
    if "://" not in h:
        h = "http://" + h
    scheme, rest = h.split("://", 1)
    netloc, _, path = rest.partition("/")
    if netloc.startswith("0.0.0.0"):
        netloc = "127.0.0.1" + netloc[len("0.0.0.0"):]
    elif netloc.startswith("[::]"):
        netloc = "[::1]" + netloc[len("[::]"):]
    if ":" not in netloc.replace("[::1]", ""):
        netloc += ":11434"
    return f"{scheme}://{netloc}" + (f"/{path}" if path else "")


class BackendError(RuntimeError):
    pass


def parse_json(content: str) -> dict:
    """Parse the model's JSON reply; tolerate <think> blocks and ``` fences."""
    s = re.sub(r"<think>.*?</think>", "", content or "", flags=re.S).strip()
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", s, flags=re.S)
        if not m:
            raise BackendError(f"no JSON object in reply: {s[:120]!r}")
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError as e:
            raise BackendError(f"bad JSON: {e}") from e
    if not isinstance(obj, dict):
        raise BackendError("reply is not a JSON object")
    return obj


class OllamaBackend:
    name = "ollama"

    def __init__(self, host: str | None = None, model: str | None = None):
        self.host = host
        self.model = model

    def chat(self, messages: list[dict]) -> dict:
        host = client_url(self.host or OLLAMA_HOST).rstrip("/")
        body = {
            "model": self.model or OLLAMA_MODEL,
            "messages": messages,
            "stream": False,
            "format": SCHEMA,
            "keep_alive": KEEP_ALIVE,
            "options": {"temperature": 0, "num_predict": MAX_TOKENS},
        }
        try:
            r = client().post(f"{host}/api/chat", json=body)
        except httpx.HTTPError as e:  # connect error, timeout, ...
            raise BackendError(f"ollama request failed: {type(e).__name__}: {e}") from e
        if r.status_code != 200:
            raise BackendError(f"ollama HTTP {r.status_code}: {r.text[:200]}")
        try:
            content = r.json()["message"]["content"]
        except (ValueError, KeyError, TypeError) as e:
            raise BackendError(f"unexpected ollama response: {r.text[:200]}") from e
        return parse_json(content)


def ollama_warmup(timeout_s: float = 180.0) -> bool:
    """Load the model into VRAM (empty prompt, keep_alive). Cold load can exceed TIMEOUT_S.

    Returns False if Ollama is unreachable or the load failed; never raises.
    """
    host = client_url(OLLAMA_HOST).rstrip("/")
    try:
        r = client().post(
            f"{host}/api/generate",
            json={"model": OLLAMA_MODEL, "prompt": "", "keep_alive": KEEP_ALIVE},
            timeout=httpx.Timeout(timeout_s, connect=3.0),
        )
        return r.status_code == 200
    except httpx.HTTPError as e:
        log.warning("ollama warmup failed: %s: %s", type(e).__name__, e)
        return False


class SarvamBackend:
    """Sarvam chat completions. UNTESTED: no API key was available when this was written."""

    name = "sarvam"

    def __init__(self, api_key: str, model: str | None = None):
        self.api_key = api_key
        self.model = model or SARVAM_MODEL

    def chat(self, messages: list[dict]) -> dict:
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": MAX_TOKENS,
            "reasoning_effort": "low",  # API accepts only low|medium|high (verified live 29 Nov)
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "correction", "schema": SCHEMA, "strict": True},
            },
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            r = client().post(SARVAM_URL, json=body, headers=headers)
        except httpx.HTTPError as e:
            raise BackendError(f"sarvam request failed: {type(e).__name__}: {e}") from e
        if r.status_code != 200:
            raise BackendError(f"sarvam HTTP {r.status_code}: {r.text[:200]}")
        try:
            content = r.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise BackendError(f"unexpected sarvam response: {r.text[:200]}") from e
        return parse_json(content)


class MockBackend:
    """Used for backend="sarvam" when SARVAM_API_KEY is empty. No network call."""

    name = "none"
    CONFIDENCE = 0.2

    def __init__(self, top1: str):
        self.top1 = top1

    def chat(self, messages: list[dict]) -> dict:
        log.warning("SARVAM_API_KEY is empty: using MockBackend (top-1, low confidence)")
        return {"sentence": self.top1, "confidence": self.CONFIDENCE, "mode": "select", "source_rank": 0}


def get_backend(backend: str, top1: str):
    if backend == "ollama":
        return OllamaBackend()
    if backend == "sarvam":
        key = config.SARVAM_API_KEY
        return SarvamBackend(key) if key else MockBackend(top1)
    raise ValueError(f"unknown backend {backend!r} (expected 'ollama' or 'sarvam')")
