"""Item 2a (30 Nov overnight): where does recognition fail on real dysarthric speech, by severity?

    py -3.11 -m uv run python eval/torgo_errors.py

Uses the cached TORGO test decodes of eval/torgo_v2.py (data/cv/torgo_v2/<spk>_{base,v1,v2}.json; top-1 hypothesis).
Per reference word (jiwer alignment, ankahi.asr.metrics normalize "en" strict): correct / substituted / deleted, plus
insertions per utterance. Grouped by severity and by:
  - prompt type: single word vs multi-word sentence;
  - the word's initial sound class from CMUdict (stop, fricative, affricate, nasal, liquid, glide, vowel) and whether it
    starts with a consonant cluster;
  - word length in phonemes (1-2, 3, 4, 5+);
  - empty output ("Didn't catch that" / guard rejections).
Writes logs/torgo_errors.json and docs/torgo-errors.md. Heuristic phonetics (CMUdict first pronunciation, letters ->
"oov" when missing); counts are reported with N so small cells are visible.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import jiwer  # noqa: E402

from ankahi.asr.metrics import normalize  # noqa: E402
import eval.torgo_v2 as tv  # noqa: E402

CLS = {**{p: "stop" for p in ("P", "B", "T", "D", "K", "G")}, **{p: "fricative" for p in ("F", "V", "TH", "DH", "S", "Z", "SH", "ZH", "HH")},
       **{p: "affricate" for p in ("CH", "JH")}, **{p: "nasal" for p in ("M", "N", "NG")}, **{p: "liquid" for p in ("L", "R")},
       **{p: "glide" for p in ("W", "Y")}}


def phon(word: str, d) -> list[str]:
    p = d.get(word)
    return [x.rstrip("012") for x in p[0]] if p else []


def word_feats(w: str, d) -> dict:
    ph = phon(w, d)
    if not ph:
        return {"initial": "oov", "cluster": "oov", "len": "oov"}
    first = ph[0]
    ini = CLS.get(first, "vowel")
    clu = "cluster" if ini != "vowel" and len(ph) > 1 and ph[1] in CLS else "single"
    n = len(ph)
    return {"initial": ini, "cluster": clu, "len": "1-2" if n <= 2 else ("3" if n == 3 else ("4" if n == 4 else "5+"))}


def analyse(recs: list[dict], d) -> dict:
    G: dict = defaultdict(lambda: Counter())
    ins = 0
    empty = 0
    for r in recs:
        ref = normalize(r["ref"], "en", "strict").split()
        hyp = normalize(r["hyp"], "en", "strict").split()
        if not hyp:
            empty += 1
        kind = "single word" if len(ref) == 1 else "sentence"
        if not ref:
            continue
        status = ["C"] * len(ref)
        if not hyp:
            status = ["D"] * len(ref)
        else:
            out = jiwer.process_words(" ".join(ref), " ".join(hyp))
            for ch in out.alignments[0]:
                if ch.type == "substitute":
                    for i in range(ch.ref_start_idx, ch.ref_end_idx):
                        status[i] = "S"
                elif ch.type == "delete":
                    for i in range(ch.ref_start_idx, ch.ref_end_idx):
                        status[i] = "D"
                elif ch.type == "insert":
                    ins += ch.hyp_end_idx - ch.hyp_start_idx
        for w, s in zip(ref, status):
            f = word_feats(w, d)
            for key in (("all", "all"), ("prompt", kind), ("initial", f["initial"]), ("cluster", f["cluster"]), ("len", f["len"])):
                G[key][s] += 1
    out = {}
    for (g, v), c in G.items():
        n = sum(c.values())
        out.setdefault(g, {})[v] = {"n": n, "err": round((c["S"] + c["D"]) / n, 4), "sub": round(c["S"] / n, 4), "del": round(c["D"] / n, 4)}
    out["insertions_per_utt"] = round(ins / max(len(recs), 1), 3)
    out["empty_rate"] = round(empty / max(len(recs), 1), 4)
    out["n_utts"] = len(recs)
    return out


def main() -> None:
    import cmudict

    d = cmudict.dict()
    sev = tv.severity()
    groups = {"mild": [], "moderate": [], "severe": []}  # moderate-severe (M05) pooled with moderate
    res: dict = {}
    for s in tv.SPEAKERS:
        sv = sev[s] if sev[s] in ("mild", "severe") else "moderate"
        for row in ("base", "v2"):
            f = tv.CACHE / f"{s}_{row}.json"
            if f.exists():
                recs = json.loads(f.read_text(encoding="utf-8"))
                res.setdefault(sv, {}).setdefault(row, []).extend(recs)
        groups[sv].append(s)
    out = {sv: {row: analyse(recs, d) for row, recs in rows.items()} for sv, rows in res.items()}
    out["speakers_by_group"] = groups
    # most-missed words (v2, pooled), with counts
    miss = Counter()
    tot = Counter()
    for sv, rows in res.items():
        for r in rows.get("v2", []):
            ref = normalize(r["ref"], "en", "strict").split()
            hyp = set(normalize(r["hyp"], "en", "strict").split())
            for w in ref:
                tot[w] += 1
                miss[w] += w not in hyp
    out["most_missed_v2"] = [(w, miss[w], tot[w]) for w, _ in sorted(miss.items(), key=lambda x: (-x[1] / max(tot[x[0]], 1), -tot[x[0]])) if tot[w] >= 4][:20]
    (ROOT / "logs" / "torgo_errors.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    L = ["# TORGO error analysis (item 2a)", "",
         "From the cached test decodes of `eval/torgo_v2.py` (top-1). Word error = substituted or deleted reference word "
         "(jiwer alignment). Severity groups: mild (F04, M03), moderate (F03, M05 moderate-severe), severe (F01, M01, M02, M04). "
         "Initial-sound classes from CMUdict.", ""]
    for g, title in (("prompt", "Prompt type"), ("initial", "Initial sound"), ("cluster", "Initial consonant cluster"), ("len", "Word length (phonemes)")):
        L += [f"## {title}", "", "| group | severity | N words | base error | v2 error | v2 deletions |", "|---|---|---|---|---|---|"]
        for sv in ("mild", "moderate", "severe"):
            if sv not in out or "v2" not in out[sv]:
                continue
            for v, st in sorted(out[sv]["v2"].get(g, {}).items()):
                b = out[sv]["base"].get(g, {}).get(v, {})
                L.append(f"| {v} | {sv} | {st['n']} | {100 * b.get('err', 0):.0f} % | {100 * st['err']:.0f} % | {100 * st['del']:.0f} % |")
        L.append("")
    L += ["## Empty outputs and insertions", "", "| severity | base empty | v2 empty | base insertions/utt | v2 insertions/utt |", "|---|---|---|---|---|"]
    for sv in ("mild", "moderate", "severe"):
        if sv in out and "v2" in out[sv]:
            L.append(f"| {sv} | {100 * out[sv]['base']['empty_rate']:.0f} % | {100 * out[sv]['v2']['empty_rate']:.0f} % | "
                     f"{out[sv]['base']['insertions_per_utt']} | {out[sv]['v2']['insertions_per_utt']} |")
    L += ["", "## Most-missed words with v2 (≥ 4 occurrences)", "", ", ".join(f"{w} ({m}/{t})" for w, m, t in out["most_missed_v2"]), ""]
    (ROOT / "docs" / "torgo-errors.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
