"""Client for the IndicF5 worker subprocess (Tamil TTS).

IndicF5's `f5_tts` pins transformers<4.50 and numpy<=1.26.4, which cannot live in the main venv, so the model runs
in `.venv-indicf5` as a persistent worker (ankahi/tts/indicf5_worker.py, JSON lines over stdin/stdout). This client
starts it lazily, reuses it, restarts it after a crash, and kills it on timeout. It does no consent checks itself:
`ankahi.tts.speak` checks consent immediately before every `synth` call.
"""

from __future__ import annotations

import base64
import itertools
import json
import os
import queue
import subprocess
import threading
from pathlib import Path

import numpy as np

from ankahi import config

ROOT = config.ROOT
WORKER_PY = ROOT / ".venv-indicf5" / "Scripts" / "python.exe"
if not WORKER_PY.exists():  # POSIX layout
    WORKER_PY = ROOT / ".venv-indicf5" / "bin" / "python"
WORKER_SCRIPT = Path(__file__).with_name("indicf5_worker.py")
LOG = ROOT / "logs" / "indicf5_worker.log"

LOAD_TIMEOUT_S = 900.0  # first run downloads ~1.4 GB of weights
SYNTH_TIMEOUT_S = 120.0

INSTALL_HINT = (
    "IndicF5 (ai4bharat/IndicF5) is gated on Hugging Face: accept its conditions at "
    "https://huggingface.co/ai4bharat/IndicF5, put HF_TOKEN in .env, and create the separate venv "
    "(py -3.11 -m uv venv .venv-indicf5 --python 3.11, then install torch+torchaudio CUDA and "
    "git+https://github.com/AI4Bharat/IndicF5.git with transformers<4.50 and numpy<=1.26.4; "
    "see docs/voice-notes.md)."
)


class WorkerError(RuntimeError):
    """The worker reported an error, died, or timed out."""


class IndicF5Client:
    def __init__(self, cmd: list[str] | None = None, env: dict | None = None):
        self._cmd = cmd  # None -> default .venv-indicf5 worker (resolved at start so tests can patch paths)
        self._extra_env = env or {}
        self._proc: subprocess.Popen | None = None
        self._q: queue.Queue = queue.Queue()
        self._ids = itertools.count(1)
        self._lock = threading.RLock()
        self.restarts = 0
        self.loaded = False

    # -- availability --------------------------------------------------
    def check_available(self) -> None:
        if self._cmd is None:
            if not WORKER_PY.exists():
                raise NotImplementedError("Tamil voice cloning unavailable: .venv-indicf5 is missing. " + INSTALL_HINT)
            if not config.HF_TOKEN:
                raise NotImplementedError("Tamil voice cloning unavailable: HF_TOKEN is not set. " + INSTALL_HINT)

    # -- process management ----------------------------------------------
    def _command(self) -> list[str]:
        return list(self._cmd) if self._cmd is not None else [str(WORKER_PY), "-I", str(WORKER_SCRIPT)]

    def _start(self) -> None:
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", **self._extra_env}
        if self._cmd is None:
            env["HF_TOKEN"] = config.HF_TOKEN  # passed via env only, never on the command line or in logs
            env["ANKAHI_DEVICE"] = config.DEVICE
        LOG.parent.mkdir(exist_ok=True)
        err = LOG.open("ab")
        try:
            self._proc = subprocess.Popen(
                self._command(),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=err,
                cwd=str(ROOT),
                env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        finally:
            err.close()
        self._q = queue.Queue()
        self.loaded = False
        threading.Thread(target=self._reader, args=(self._proc, self._q), daemon=True).start()

    @staticmethod
    def _reader(proc: subprocess.Popen, q: queue.Queue) -> None:
        for raw in proc.stdout:
            try:
                q.put(json.loads(raw.decode("utf-8")))
            except ValueError:
                continue  # stray non-protocol line
        q.put(None)  # EOF: worker exited

    def _kill(self) -> None:
        p, self._proc, self.loaded = self._proc, None, False
        if p is not None and p.poll() is None:
            p.kill()
        if p is not None:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass

    def _alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def shutdown(self) -> None:
        """Ask the worker to exit (frees its VRAM); kill it if it does not."""
        with self._lock:
            if self._alive():
                try:
                    self._proc.stdin.write(b'{"id": 0, "op": "shutdown"}\n')
                    self._proc.stdin.flush()
                    self._proc.wait(timeout=10)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            self._kill()

    # -- requests -----------------------------------------------------------
    def _request_once(self, payload: dict, timeout: float) -> dict:
        if not self._alive():
            self._kill()
            self._start()
        rid = next(self._ids)
        line = json.dumps({"id": rid, **payload}, ensure_ascii=False) + "\n"
        try:
            self._proc.stdin.write(line.encode("utf-8"))
            self._proc.stdin.flush()
        except OSError as e:
            self._kill()
            raise WorkerError(f"IndicF5 worker pipe closed: {e}") from e
        while True:
            try:
                msg = self._q.get(timeout=timeout)
            except queue.Empty:
                self._kill()
                raise TimeoutError(f"IndicF5 worker did not answer within {timeout:.0f} s (killed)") from None
            if msg is None:
                self._kill()
                raise WorkerError(f"IndicF5 worker exited unexpectedly (see {LOG.name})")
            if msg.get("id") != rid:
                continue  # stale answer to an earlier, abandoned request
            if not msg.get("ok"):
                raise WorkerError(msg.get("error", "unknown worker error"))
            return msg

    def request(self, payload: dict, timeout: float) -> dict:
        """Send one request. If the worker had crashed, restart it and retry once (a timeout is not retried)."""
        with self._lock:
            try:
                return self._request_once(payload, timeout)
            except WorkerError:
                if self._alive():
                    raise  # an error reported by a healthy worker (bad input etc.)
                self.restarts += 1
                if payload.get("op") not in ("load", "ping"):
                    self._request_once({"op": "load"}, LOAD_TIMEOUT_S)  # fresh process: reload before retrying
                    self.loaded = True
                return self._request_once(payload, timeout)

    def ensure_loaded(self) -> dict:
        with self._lock:
            if self.loaded and self._alive():
                return {"already_loaded": True}
            msg = self.request({"op": "load"}, LOAD_TIMEOUT_S)
            self.loaded = True
            return msg

    def synth(self, text: str, ref_audio_path: str, ref_text: str, timeout: float | None = None) -> tuple[np.ndarray, int, dict]:
        """Returns (float32 mono wav, sample_rate, worker info dict)."""
        with self._lock:
            self.ensure_loaded()
            msg = self.request(
                {"op": "synth", "text": text, "ref_audio_path": ref_audio_path, "ref_text": ref_text},
                SYNTH_TIMEOUT_S if timeout is None else timeout,
            )
        pcm = np.frombuffer(base64.b64decode(msg["pcm16_b64"]), dtype="<i2")
        return pcm.astype(np.float32) / 32768.0, int(msg["sr"]), {k: v for k, v in msg.items() if k != "pcm16_b64"}
