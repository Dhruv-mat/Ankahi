"""Windows-side Auto-AVSR client tests against a mocked HTTP worker (no WSL/GPU needed)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from ankahi.visual import avsr_client as c


def test_path_translation():
    assert c.to_wsl_path(r"C:\Users\admin\a b\001.webm") == "/mnt/c/Users/admin/a b/001.webm"
    assert c.to_wsl_path("D:/x/y.webm") == "/mnt/d/x/y.webm"
    assert c.to_wsl_path("/mnt/c/z.webm") == "/mnt/c/z.webm"
    assert c.from_wsl_path("/mnt/c/Users/admin/f.npy") == "C:\\Users\\admin\\f.npy"
    assert c.from_wsl_path("/root/avsr/f.npy") == "/root/avsr/f.npy"


@pytest.fixture()
def worker(tmp_path):
    seen = []
    feat = np.arange(6, dtype=np.float32).reshape(3, 2)
    np.save(tmp_path / "v.npy", feat)
    np.save(tmp_path / "v_mean.npy", feat.mean(0))
    p = str(tmp_path)
    wsl_dir = f"/mnt/{p[0].lower()}" + p[2:].replace("\\", "/") if len(p) > 1 and p[1] == ":" else p

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            self._send(200, {"ok": True, "device": "cuda"})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, body))
            if body["video"].endswith("missing.webm"):
                return self._send(404, {"detail": "video not found in WSL"})
            if self.path == "/vsr":
                return self._send(200, {"ok": True, "nbest": [{"text": "HELLO", "score": -1.0}], "stats": {}})
            if body["video"].endswith("noface.webm"):
                return self._send(200, {"ok": False, "error": "no face detected in any frame", "stats": {}})
            self._send(200, {"ok": True, "feats_path": wsl_dir + "/v.npy", "mean_path": wsl_dir + "/v_mean.npy",
                             "shape": [3, 2], "stats": {"detect_rate": 1.0}})

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}", seen
    srv.shutdown()


def test_health_and_vsr(worker):
    url, seen = worker
    assert c.is_up(base_url=url)
    r = c.vsr(r"C:\data\video\en\normal\001.webm", nbest=3, base_url=url)
    assert r["nbest"][0]["text"] == "HELLO"
    assert seen[-1] == ("/vsr", {"video": "/mnt/c/data/video/en/normal/001.webm", "nbest": 3})


def test_features_roundtrip(worker):
    url, _ = worker
    full, mean = c.load_features(r"C:\x\001.webm", base_url=url)
    assert full.shape == (3, 2) and np.allclose(mean, [2.0, 3.0])


def test_noface_returns_none(worker):
    url, _ = worker
    assert c.features(r"C:\x\noface.webm", base_url=url)["ok"] is False
    assert c.load_features(r"C:\x\noface.webm", base_url=url) is None


def test_http_error_is_avsrerror(worker):
    url, _ = worker
    with pytest.raises(c.AvsrError, match="404.*video not found"):
        c.vsr(r"C:\x\missing.webm", base_url=url)


def test_worker_down_is_clear_error():
    dead = "http://127.0.0.1:9"  # nothing listens
    assert c.is_up(base_url=dead) is False
    with pytest.raises(c.AvsrUnavailable, match="avsr_worker.ps1"):
        c.vsr(r"C:\x\a.webm", base_url=dead, timeout=1)
