"""Dev-only A/B: does VAD padding / biasing context change WER on en dev material? (writes logs/asr_guard_trim_ab.json)"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for sub in ("", "scripts", "eval"):
    sys.path.insert(0, str(ROOT / sub))
from asr_guard_hallu import all_items, DISTRACT  # noqa: E402
from ankahi.asr import guard, models, screen, vad  # noqa: E402
from ankahi.asr.metrics import wer  # noqa: E402
from ankahi.asr.nbest import decode_nbest_ex  # noqa: E402

items = [i for i in all_items() if i["lang"] == "en" and i["cond"] in ("clean", "repeat2", "torgo")]
loaded = models.get(models.resolve("en"))
tok = loaded.processor.tokenizer
pol = guard.Policy()
res = {}
prev = None
variants = {"pad0.3": 0.3, "pad0.6": 0.6, "pad1.0": 1.0}
out = {k: {} for k in list(variants) + ["torgo_vocab_only", "torgo_ctx_only"]}
for it in items:
    a = it["audio"]
    for name, pad in variants.items():
        vad.PAD_S = pad
        y, span = vad.trim_nonspeech(a)
        if span is None:
            out[name][it["id"]] = ("", it["cond"], it["ref"]); continue
        r = decode_nbest_ex(loaded.model, loaded.processor, y, "en", 5, with_word_conf=False)
        kept, _ = screen(r.hyps, "en", r.no_speech_prob, pol)
        out[name][it["id"]] = (kept[0].text if kept else "", it["cond"], it["ref"])
    if it["cond"] == "torgo":
        vad.PAD_S = 0.3
        y, span = vad.trim_nonspeech(a)
        if span is not None:
            for name, (v, c) in {"torgo_vocab_only": (DISTRACT["en"], None), "torgo_ctx_only": (None, prev or "water")}.items():
                p = guard.build_prompt_text("en", v, c, tokenizer=tok)
                r = decode_nbest_ex(loaded.model, loaded.processor, y, "en", 5, prompt_text=p, with_word_conf=False)
                kept, _ = screen(r.hyps, "en", r.no_speech_prob, pol)
                out[name][it["id"]] = (kept[0].text if kept else "", it["cond"], it["ref"])
        else:
            for name in ("torgo_vocab_only", "torgo_ctx_only"):
                out[name][it["id"]] = ("", it["cond"], it["ref"])
        prev = it["ref"]
summary = {}
for name, d in out.items():
    for cond in ("clean", "repeat2", "torgo"):
        rows = [(h, r) for h, c, r in d.values() if c == cond]
        if rows:
            summary[f"{name}|{cond}"] = {"n": len(rows), "WER": round(100 * float(np.mean([min(1.0, wer(r, h, "en")) if h else 1.0 for h, r in rows])), 2)}
(ROOT / "logs" / "asr_guard_trim_ab.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
print(json.dumps(summary, indent=1))
