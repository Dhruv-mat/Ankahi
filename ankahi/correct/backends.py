"""LLM backends for correction. Each returns the raw parsed JSON dict or raises BackendError.

- OllamaBackend: local gemma3:12b via POST /api/chat with a JSON-schema `format`.
- SarvamBackend: Sarvam chat completions (UNTESTED, no API key available).
- OpenAIBackend: OpenAI Chat Completions with strict JSON-schema structured output.
- MockBackend: stands in for Sarvam/OpenAI when their key is empty; returns top-1, low confidence.

Every backend reads `self.schema` (set by correct(); defaults to the v1 SCHEMA) so the same
backend serves both prompt versions.
"""

from __future__ import annotations

import json
import os
import logging
import re

import httpx

from ankahi import config
from ankahi.correct.prompt import SCHEMA, SCHEMA_V2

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


class _Schema:
    schema: dict = SCHEMA


class OllamaBackend(_Schema):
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
            "format": self.schema,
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


class SarvamBackend(_Schema):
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
                "json_schema": {"name": "correction", "schema": self.schema, "strict": True},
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


OPENAI_URL = "https://api.openai.com/v1/chat/completions"
OPENAI_MODELS_URL = "https://api.openai.com/v1/models"
OPENAI_TIMEOUT_S = 15.0
# Cheapest small chat models on https://developers.openai.com/api/docs/pricing (checked 2026-11-29):
# gpt-5.6-luna $0.20 / $1.20 per 1M input / output tokens; gpt-6-luna $0.10 / $0.50.
# Resolution when OPENAI_MODEL is empty and a key exists (ids from GET /v1/models, first hit wins):
#   1. gpt-5.6-luna, 2. gpt-6-luna (step-up), 3. any other id containing "luna",
#   4. the cheapest mini/nano per OPENAI_CHEAP_ORDER, 5. any id ending in nano/mini.
# With no listing the default below is used. Ids are never invented.
OPENAI_DEFAULT_MODEL = "gpt-5.6-luna"
OPENAI_PREFERRED = ("gpt-5.6-luna", "gpt-6-luna")
OPENAI_CHEAP_ORDER = ("gpt-5-nano", "gpt-5.4-nano", "gpt-4o-mini", "gpt-4.1-mini", "gpt-5-mini", "gpt-5.4-mini")
_openai_model_cache: dict[str, str] = {}


def _best_id(ids: list[str]) -> str:
    """Prefer the plain alias over dated snapshots, then the newest version (natural order)."""
    undated = [m for m in ids if not re.search(r"\d{4}-\d{2}-\d{2}|preview", m)] or ids
    return sorted(undated, key=lambda m: ([int(x) for x in re.findall(r"\d+", m)], -len(m)))[-1]


def pick_openai_model(ids: set[str]) -> str:
    chat = sorted(i for i in ids if i.startswith(("gpt-", "o")) and not re.search(r"audio|realtime|tts|transcribe|image|search|embed", i))
    for m in OPENAI_PREFERRED:
        if m in ids:
            return m
    hits = [m for m in chat if "luna" in m]
    if hits:
        return _best_id(hits)
    for m in OPENAI_CHEAP_ORDER:
        if m in ids:
            return m
    return next((m for m in chat if re.search(r"(nano|mini)$", m)), OPENAI_DEFAULT_MODEL)


def resolve_openai_model(api_key: str) -> str:
    """OPENAI_MODEL if set; else GET /v1/models once and pick via pick_openai_model; else the default."""
    if config.OPENAI_MODEL:
        return config.OPENAI_MODEL
    if api_key in _openai_model_cache:
        return _openai_model_cache[api_key]
    model = OPENAI_DEFAULT_MODEL
    try:
        r = client().get(OPENAI_MODELS_URL, headers={"Authorization": f"Bearer {api_key}"}, timeout=5.0)
        ids = {m["id"] for m in r.json().get("data", [])} if r.status_code == 200 else set()
        if ids:
            model = pick_openai_model(ids)
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as e:
        log.warning("openai model listing failed (%s): using %s", type(e).__name__, model)
    _openai_model_cache[api_key] = model
    return model


class OpenAIBackend(_Schema):
    """OpenAI Chat Completions with JSON-schema structured output, temperature 0, 15 s timeout."""

    name = "openai"

    def __init__(self, api_key: str, model: str | None = None):
        self.api_key = api_key
        self.model = model

    def chat(self, messages: list[dict]) -> dict:
        model = self.model or resolve_openai_model(self.api_key)
        body = {
            "model": model,
            "messages": messages,
            "temperature": 0,
            "max_completion_tokens": MAX_TOKENS,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "correction", "schema": self.schema, "strict": True},
            },
        }
        if re.match(r"gpt-[56]|o\d", model):
            body["reasoning_effort"] = "none"  # no hidden thinking tokens: keep latency low
        headers = {"Authorization": f"Bearer {self.api_key}"}
        timeout = httpx.Timeout(OPENAI_TIMEOUT_S, connect=3.0)
        try:
            r = client().post(OPENAI_URL, json=body, headers=headers, timeout=timeout)
            # Some models reject temperature / reasoning_effort: drop the offending parameter once.
            if r.status_code == 400:
                dropped = [p for p in ("temperature", "reasoning_effort") if p in body and p in r.text]
                if dropped:
                    for p in dropped:
                        body.pop(p)
                    r = client().post(OPENAI_URL, json=body, headers=headers, timeout=timeout)
        except httpx.HTTPError as e:
            raise BackendError(f"openai request failed: {type(e).__name__}: {e}") from e
        if r.status_code != 200:
            raise BackendError(f"openai HTTP {r.status_code}: {r.text[:200]}")
        try:
            content = r.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise BackendError(f"unexpected openai response: {r.text[:200]}") from e
        return parse_json(content)


class MockBackend(_Schema):
    """Stands in for a cloud backend whose API key is empty. No network call; top-1, low confidence."""

    name = "none"
    CONFIDENCE = 0.2

    def __init__(self, top1: str, missing: str = "SARVAM_API_KEY"):
        self.top1 = top1
        self.missing = missing

    def chat(self, messages: list[dict]) -> dict:
        log.warning("%s is empty: using MockBackend (top-1, low confidence, no LLM ran)", self.missing)
        if self.schema is SCHEMA_V2:
            return {"choice": 0, "edit": None, "confidence": self.CONFIDENCE}
        return {"sentence": self.top1, "confidence": self.CONFIDENCE, "mode": "select", "source_rank": 0}


def get_backend(backend: str, top1: str):
    if backend == "ollama":
        return OllamaBackend()
    if backend == "sarvam":
        key = config.SARVAM_API_KEY
        return SarvamBackend(key) if key else MockBackend(top1)
    if backend == "openai":
        key = config.OPENAI_API_KEY
        return OpenAIBackend(key) if key else MockBackend(top1, "OPENAI_API_KEY")
    raise ValueError(f"unknown backend {backend!r} (expected 'ollama', 'sarvam' or 'openai')")
