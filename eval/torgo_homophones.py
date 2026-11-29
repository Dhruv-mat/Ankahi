"""Item 2a follow-up: how much of the single-word error on TORGO is a homophone (right sound, other spelling)?

    py -3.11 -m uv run python eval/torgo_homophones.py

For single-word test prompts, a top-1 substitution counts as a homophone when the hypothesis is one word whose CMUdict
pronunciation (stress removed) equals one of the reference's. Also reports single-word WER if homophones are accepted,
and how often the reference spelling is already in the top 3 (the patient-pick screen). Appends to docs/torgo-errors.md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ankahi.asr.metrics import normalize  # noqa: E402
import eval.torgo_v2 as tv  # noqa: E402


def prons(w, d):
    return {tuple(p.rstrip("012") for p in pr) for pr in d.get(w, [])}


def main() -> None:
    import cmudict

    d = cmudict.dict()
    sev = tv.severity()
    agg = {}
    for s in tv.SPEAKERS:
        g = sev[s] if sev[s] in ("mild", "severe") else "moderate"
        for row in ("base", "v2"):
            for r in json.loads((tv.CACHE / f"{s}_{row}.json").read_text(encoding="utf-8")):
                ref = normalize(r["ref"], "en", "strict").split()
                if len(ref) != 1:
                    continue
                hyp = normalize(r["hyp"], "en", "strict").split()
                a = agg.setdefault((g, row), {"n": 0, "err": 0, "homophone": 0, "best3_ok": 0})
                a["n"] += 1
                a["best3_ok"] += r["e3"] == 0
                if hyp == ref:
                    continue
                a["err"] += 1
                if len(hyp) == 1 and prons(ref[0], d) and prons(ref[0], d) & prons(hyp[0], d):
                    a["homophone"] += 1
    L = ["", "## Single-word prompts: homophones (`eval/torgo_homophones.py`)", "",
         "| severity | model | N single words | wrong (top-1) | of which exact homophones | error if homophones accepted | right word in top 3 |",
         "|---|---|---|---|---|---|---|"]
    for (g, row), a in sorted(agg.items(), key=lambda x: (("mild", "moderate", "severe").index(x[0][0]), x[0][1])):
        L.append(f"| {g} | {row} | {a['n']} | {100 * a['err'] / a['n']:.0f} % | {a['homophone']} ({100 * a['homophone'] / max(a['err'], 1):.0f} % of errors) | "
                 f"{100 * (a['err'] - a['homophone']) / a['n']:.0f} % | {100 * a['best3_ok'] / a['n']:.0f} % |")
    md = ROOT / "docs" / "torgo-errors.md"
    t = md.read_text(encoding="utf-8")
    if "## Single-word prompts: homophones" in t:
        t = t[: t.index("\n## Single-word prompts: homophones")]
    md.write_text(t.rstrip("\n") + "\n" + "\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
