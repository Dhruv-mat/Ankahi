"""Scan guarded caches for repetition loops that survive the ASR guard -> logs/guard_remaining_loops.json.

    py -3.11 -m uv run python -m eval.loop_scan

Two independent detectors on top-1 hypotheses (normalised text), reference not needed for the first:
  repeat   a 1..8-word phrase repeated >= 3 times in a row, or a spaceless run where one 2..8-char
           unit repeated >= 4 times covers >= 60 % of a >= 12-char string (catches `goatgoat...`,
           `hoon hoon hoon`, hyphen runs such as `N-N-N-N`)
  overlong >= 2x the reference words or >= 3 extra words (the metric flag used in results.md;
           also fires on short fabricated sentences that are not repetition)
Pre-guard caches (logs/pre_guard/) are scanned the same way for contrast.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from ankahi.asr.metrics import normalize
from eval import baselines
from eval import cache_nbest as cn

ROOT = cn.ROOT
LOGS = ROOT / "logs"
OUT = LOGS / "guard_remaining_loops.json"


def has_repeat(text: str, lang: str) -> bool:
    w = normalize(text, lang).split()
    for n in range(1, 9):
        for i in range(0, len(w) - 3 * n + 1):
            if w[i:i + n] * 3 == w[i:i + 3 * n]:
                return True
    flat = re.sub(r"[\s\-]+", "", normalize(text, lang))
    if len(flat) >= 12:
        for n in range(2, 9):
            for i in range(0, len(flat) - 4 * n + 1):
                unit = flat[i:i + n]
                m = re.match(f"(?:{re.escape(unit)})+", flat[i:])
                if m and len(m.group(0)) >= 4 * n and len(m.group(0)) >= 0.6 * len(flat):
                    return True
    return False


def overlong(ref: str, hyp: str, lang: str) -> bool:
    r, h = normalize(ref, lang).split(), normalize(hyp, lang).split()
    return len(h) >= 2 * max(1, len(r)) or (len(h) - len(r)) >= 3


def scan_nbest(path: Path) -> dict:
    recs = cn.load_cache(path)
    rep, ov = [], []
    for k, r in recs.items():
        top = r["hypotheses"][0][0] if r["hypotheses"] else ""
        if has_repeat(top, r["lang"]):
            rep.append({"path": k, "condition": r["condition"], "top1": top[:100]})
        if overlong(r["reference"], top, r["lang"]):
            ov.append(k)
    return {"n": len(recs), "repeat_top1": len(rep), "overlong_top1": len(ov), "repeat_examples": rep[:12]}


def scan_whisper(path: Path, nb: dict) -> dict:
    wl = baselines.load_jsonl(path)
    rep = [k for k, v in wl.items() if v["hypotheses"] and has_repeat(v["hypotheses"][0][0], "hi")]
    ov = [k for k, v in wl.items() if v["hypotheses"] and k in nb and overlong(nb[k]["reference"], v["hypotheses"][0][0], "hi")]
    return {"n": len(wl), "repeat_top1": len(rep), "overlong_top1": len(ov)}


def scan_torgo(path: Path) -> dict:
    import pandas as pd

    h = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for k, v in h.items():
        spk = k.split("/")[0]
        refs = pd.read_csv(ROOT / "data" / "torgo" / "splits" / f"{spk}_test.csv", keep_default_na=False)["transcription"].tolist()
        out[k] = {"n": len(v), "repeat": sum(has_repeat(x, "en") for x in v),
                  "overlong": sum(overlong(r, x, "en") for r, x in zip(refs, v)),
                  "max_words": max(len(x.split()) for x in v)}
    return out


def main() -> None:
    sets = {"real": ("real_nbest.jsonl", "real_whisper_large_hi.jsonl"), "synth": ("synth_nbest.jsonl", "synth_whisper_large_hi.jsonl")}
    res: dict = {}
    for name, (nb, wl) in sets.items():
        nbc = cn.load_cache(LOGS / nb)
        res[name] = {"guarded": scan_nbest(LOGS / nb), "pre_guard": scan_nbest(LOGS / "pre_guard" / nb),
                     "whisper_large_guarded": scan_whisper(LOGS / wl, nbc),
                     "whisper_large_pre_guard": scan_whisper(LOGS / "pre_guard" / wl, nbc)}
    res["torgo"] = {"guarded": scan_torgo(LOGS / "torgo_audit_hyps.json"), "pre_guard": scan_torgo(LOGS / "pre_guard" / "torgo_audit_hyps.json")}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for name in ("real", "synth"):
        for k, v in res[name].items():
            print(name, k, {a: b for a, b in v.items() if a != "repeat_examples"})
    for k, v in res["torgo"].items():
        for a, b in v.items():
            print("torgo", k, a, b)
    for ex in res["synth"]["guarded"]["repeat_examples"] + res["real"]["guarded"]["repeat_examples"]:
        print("EX", ex["path"], ex["top1"][:80].encode("ascii", "replace").decode())


if __name__ == "__main__":
    sys.exit(main())
