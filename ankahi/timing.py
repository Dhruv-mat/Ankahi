"""Per-stage timing. Every stage wraps its work in `timed(stage)` and returns the Timing."""

import json
import time
from contextlib import contextmanager
from pathlib import Path

from ankahi.types import Timing

LOG = Path(__file__).resolve().parents[1] / "logs" / "timings.jsonl"


class _Timer:
    timing: Timing


@contextmanager
def timed(stage: str, log: bool = True):
    """with timed("asr") as t: ...   then t.timing -> Timing(stage="asr", ms=...)"""
    t = _Timer()
    start = time.perf_counter()
    try:
        yield t
    finally:
        t.timing = Timing(stage=stage, ms=round((time.perf_counter() - start) * 1000, 1))
        if log:
            LOG.parent.mkdir(exist_ok=True)
            with LOG.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": time.time(), **t.timing.model_dump()}) + "\n")
