"""Prompt construction for the correction layer (template: prompts/correct_v1.md)."""

from __future__ import annotations

import math
import re
from functools import lru_cache
from pathlib import Path

from ankahi.config import ROOT
from ankahi.types import ASRResult

PROMPT_VERSION = "correct_v1"
PROMPT_PATH = ROOT / "prompts" / f"{PROMPT_VERSION}.md"

LANG_INFO = {
    "hi": ("Hindi", "Devanagari script"),
    "en": ("English", "Latin script"),
    "ta": ("Tamil", "Tamil script"),
}

MAX_HISTORY = 3
MAX_VOCAB = 60
# Mean log-probs are per token; multiplying by a typical utterance length turns them into
# something closer to a sequence log-prob before the softmax, so weights are not near-uniform.
WEIGHT_SCALE = 8.0

# JSON schema passed to Ollama `format` / Sarvam `response_format`.
SCHEMA = {
    "type": "object",
    "properties": {
        "sentence": {"type": "string"},
        "confidence": {"type": "number"},
        "mode": {"type": "string", "enum": ["select", "edit"]},
        "source_rank": {"type": ["integer", "null"]},
    },
    "required": ["sentence", "confidence", "mode", "source_rank"],
}


@lru_cache(maxsize=4)
def load_template(path: Path = PROMPT_PATH) -> tuple[str, str]:
    text = re.sub(r"<!--.*?-->", "", path.read_text(encoding="utf-8"), flags=re.S)
    _, rest = text.split("=== system ===", 1)
    system, user = rest.split("=== user ===", 1)
    return system.strip(), user.strip()


def hypothesis_weights(scores: list[float], scale: float = WEIGHT_SCALE) -> list[float]:
    """Softmax over scaled mean log-probs -> probability-like weights summing to 1."""
    if not scores:
        return []
    m = max(scores)
    ex = [math.exp(scale * (s - m)) for s in scores]
    z = sum(ex)
    return [e / z for e in ex]


def _fill(tpl: str, **kw: str) -> str:
    for k, v in kw.items():
        tpl = tpl.replace("{{" + k + "}}", v)
    return tpl


def build_messages(asr: ASRResult, history: list[str], vocab: list[str]) -> list[dict]:
    system, user = load_template()
    language, script = LANG_INFO[asr.lang]
    weights = hypothesis_weights([h.score for h in asr.hypotheses])
    hyp_lines = "\n".join(
        f"{h.rank}. [{w:.2f}, {h.score:.2f}] {h.text.strip()}" for h, w in zip(asr.hypotheses, weights)
    )
    hist = [t.strip() for t in history if t and t.strip()][-MAX_HISTORY:]
    voc = [v.strip() for v in vocab if v and v.strip()][:MAX_VOCAB]
    fields = dict(
        language=language,
        script=script,
        history="\n".join(f"- {t}" for t in hist) or "(none)",
        vocab=", ".join(voc) or "(none)",
        hypotheses=hyp_lines,
    )
    return [
        {"role": "system", "content": _fill(system, **fields)},
        {"role": "user", "content": _fill(user, **fields)},
    ]
