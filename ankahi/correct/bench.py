"""Latency bench for the correction layer on the canned n-best lists in tests/test_correct.py.

    py -3.11 -m uv run python -m ankahi.correct.bench [n_calls]

Warm-up (model load) is excluded. Writes one JSON line per call to logs/correct_bench.jsonl.
No accuracy numbers: the evaluator owns those.
"""

from __future__ import annotations

import importlib.util
import json
import statistics
import sys
import time

from ankahi.config import ROOT
from ankahi.correct import correct, warmup

LOG = ROOT / "logs" / "correct_bench.jsonl"


def _cases():
    spec = importlib.util.spec_from_file_location("_canned", ROOT / "tests" / "test_correct.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = []
    for lang in ("en", "hi", "ta"):
        out.append((f"select-{lang}", mod.SELECT[lang], [], []))
        asr, hist, vocab, _ = mod.VOCAB_EDIT[lang]
        out.append((f"vocab-{lang}", asr, hist, vocab))
        out.append((f"garbage-{lang}", mod.GARBAGE[lang], [], []))
    return out


def main(n: int = 20) -> None:
    if not warmup():
        sys.exit("Ollama not reachable")
    cases = _cases()
    ms = []
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        for i in range(n):
            name, asr, hist, vocab = cases[i % len(cases)]
            c = correct(asr, hist, vocab)
            ms.append(c.timing.ms)
            row = {"ts": time.time(), "case": name, **c.model_dump(exclude={"timing"}), "ms": c.timing.ms}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(json.dumps(row, ensure_ascii=False))
    ms.sort()
    p90 = ms[min(len(ms) - 1, int(round(0.9 * (len(ms) - 1))))]
    print(f"n={n} p50={statistics.median(ms):.0f} ms p90={p90:.0f} ms max={ms[-1]:.0f} ms")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
