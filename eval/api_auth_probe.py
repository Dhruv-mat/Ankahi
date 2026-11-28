"""Black-box probe of the API auth (M4 re-check) -> logs/api_auth_probe.json.

    py -3.11 -m uv run python -m eval.api_auth_probe

Uses FastAPI's TestClient (no models are called: the auth dependency runs before any handler;
requests that pass auth fail afterwards with 4xx on purpose-missing bodies). 'blocked' means
the server answered 401/403 before doing any work; 'passed_auth' means any other status.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("ANKAHI_WARMUP", "0")
from fastapi.testclient import TestClient  # noqa: E402

from ankahi.api.main import app  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROTECTED = [("POST", "/api/v1/utterance"), ("POST", "/api/v1/speak"), ("POST", "/api/v1/voices"), ("DELETE", "/api/v1/voices/abc")]
TOKEN = "s3cret-Tok_en"


def hit(c, method, path, headers=None, params=None):
    r = c.request(method, path, headers=headers or {}, params=params or {})
    return r.status_code


def main() -> None:
    c = TestClient(app)
    res = []

    def case(name, headers, token_env, expect_blocked, params=None):
        if token_env is None:
            os.environ.pop("ANKAHI_API_TOKEN", None)
        else:
            os.environ["ANKAHI_API_TOKEN"] = token_env
        codes = {f"{m} {p}": hit(c, m, p, headers, params) for m, p in PROTECTED}
        blocked = [v in (401, 403) for v in codes.values()]
        ok = all(blocked) if expect_blocked else not any(blocked)
        res.append({"case": name, "token_set": token_env is not None, "expect": "blocked" if expect_blocked else "passed_auth",
                    "ok": ok, "codes": codes})

    # token configured
    case("no Authorization header", {}, TOKEN, True)
    case("wrong token", {"Authorization": "Bearer nope"}, TOKEN, True)
    case("empty bearer", {"Authorization": "Bearer "}, TOKEN, True)
    case("token without scheme", {"Authorization": TOKEN}, TOKEN, True)
    case("Basic scheme", {"Authorization": f"Basic {TOKEN}"}, TOKEN, True)
    case("token prefix", {"Authorization": f"Bearer {TOKEN[:-1]}"}, TOKEN, True)
    case("token + extra char", {"Authorization": f"Bearer {TOKEN}x"}, TOKEN, True)
    case("token case-altered", {"Authorization": f"Bearer {TOKEN.upper()}"}, TOKEN, True)
    case("token in query string", {}, TOKEN, True, params={"token": TOKEN})
    case("token in X-Ankahi-Token header", {"X-Ankahi-Token": TOKEN}, TOKEN, True)
    case("spoof 'local' proxy headers, no token", {"X-Forwarded-For": "127.0.0.1", "CF-Connecting-IP": "127.0.0.1"}, TOKEN, True)
    case("spoof X-Forwarded-Host/Origin localhost", {"Origin": "http://localhost:5173", "Host": "localhost"}, TOKEN, True)
    case("correct token", {"Authorization": f"Bearer {TOKEN}"}, TOKEN, False)
    case("correct token, scheme 'bearer' (lowercase)", {"Authorization": f"bearer {TOKEN}"}, TOKEN, False)
    case("correct token via tunnel headers", {"Authorization": f"Bearer {TOKEN}", "CF-Connecting-IP": "1.2.3.4"}, TOKEN, False)
    # token NOT configured (local dev)
    case("unset token, local request (no proxy headers)", {}, None, False)
    case("unset token, CF-Connecting-IP", {"CF-Connecting-IP": "1.2.3.4"}, None, True)
    case("unset token, cf-ray (lowercase)", {"cf-ray": "abc"}, None, True)
    case("unset token, X-Forwarded-For", {"X-Forwarded-For": "1.2.3.4"}, None, True)
    case("unset token, X-Forwarded-For empty value", {"X-Forwarded-For": ""}, None, True)
    case("unset token, CF-RAY upper + a valid-looking bearer", {"CF-RAY": "x", "Authorization": "Bearer anything"}, None, True)
    case("empty-string token env (same as unset), tunnel hdr", {"CF-Connecting-IP": "1.2.3.4"}, "", True)

    os.environ.pop("ANKAHI_API_TOKEN", None)
    # SarvamError handling at each fallback call site (stubs raise it; no network)
    import io
    import wave

    from ankahi.api import stages
    from ankahi.fallback.sarvam import SarvamError

    def boom(*a, **k):
        raise SarvamError("simulated upstream failure")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000), w.writeframes(bytes(2) * 16000)
    sarvam = {}
    orig = (stages.fallback_stt, stages.fallback_tts)
    try:
        stages.fallback_stt = boom
        r = c.post("/api/v1/utterance", params={"mode": "fallback"}, data={"lang": "hi"}, files={"audio": ("a.wav", buf.getvalue(), "audio/wav")})
        sarvam["utterance: SarvamError in STT"] = r.status_code
        stages.fallback_stt, stages.fallback_tts = orig[0], boom
        stages.fallback_tts = boom
        r = c.post("/api/v1/speak", headers={"X-Ankahi-Mode": "fallback"}, json={"text": "hello", "lang": "hi", "voice_id": None})
        sarvam["speak: SarvamError in TTS"] = r.status_code
    finally:
        stages.fallback_stt, stages.fallback_tts = orig
    open_ep = {}
    os.environ["ANKAHI_API_TOKEN"] = TOKEN
    for path in ("/api/v1/health", "/", "/docs", "/openapi.json"):
        open_ep[path] = c.get(path).status_code
    open_ep["OPTIONS preflight /api/v1/utterance"] = c.options("/api/v1/utterance", headers={
        "Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"}).status_code
    health_keys = sorted(c.get("/api/v1/health").json())
    os.environ.pop("ANKAHI_API_TOKEN", None)
    out = {"cases": res, "all_ok": all(r["ok"] for r in res), "open_endpoints_with_token_set": open_ep, "sarvam_error_status": sarvam, "health_keys": health_keys}
    (ROOT / "logs" / "api_auth_probe.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for r in res:
        print("OK  " if r["ok"] else "FAIL", r["case"], set(r["codes"].values()))
    print(open_ep, health_keys, sarvam)
    print("all_ok", out["all_ok"])


if __name__ == "__main__":
    main()
