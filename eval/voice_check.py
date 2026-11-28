"""Independent re-check of the M3 voice-cloning similarity numbers.

    py -3.11 -m uv run python -m eval.voice_check

Reads logs/tts_eval.json (rows: voice, file, sim_own, sim_impostor) and recomputes
every score from the WAV files with the public `ankahi.tts.similarity.similarity`
(ECAPA cosine, CPU): own = sim(own ref, synth), impostor = sim(other voice's ref,
synth), real_vs_real = sim(ref A, ref B). Writes logs/voice_recheck.json with the
recomputed means and the max |difference| against the logged values.
"""

from __future__ import annotations

import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "logs" / "tts_eval.json"
OUT = ROOT / "logs" / "voice_recheck.json"


def _p(s: str) -> Path:
    return ROOT / Path(s.replace("\\", "/"))


def main() -> None:
    from ankahi.tts.similarity import similarity

    d = json.loads(SRC.read_text(encoding="utf-8"))
    refs = {name: _p(v["ref"]) for name, v in d["voices"].items()}
    assert len(refs) == 2, "expects exactly two test voices"
    rows = []
    for r in d["rows"]:
        other = next(n for n in refs if n != r["voice"])
        f = _p(r["file"])
        own = similarity(refs[r["voice"]], f)
        imp = similarity(refs[other], f)
        rows.append({"voice": r["voice"], "lang": r["lang"], "id": r["id"], "own": round(own, 4),
                     "impostor": round(imp, 4), "logged_own": r["sim_own"], "logged_impostor": r["sim_impostor"]})
    a, b = refs.values()
    rvr = similarity(a, b)
    out = {
        "source": SRC.relative_to(ROOT).as_posix(),
        "n": len(rows),
        "own_mean": round(st.mean(r["own"] for r in rows), 4),
        "impostor_mean": round(st.mean(r["impostor"] for r in rows), 4),
        "real_vs_real": round(rvr, 4),
        "own_min": min(r["own"] for r in rows),
        "own_gt_impostor": sum(1 for r in rows if r["own"] > r["impostor"]),
        "logged_own_mean": d["overall"]["sim_own_mean"],
        "logged_impostor_mean": d["overall"]["sim_impostor_mean"],
        "logged_real_vs_real": d.get("sanity_real_ref_vs_real_other"),
        "max_abs_diff_vs_logged": round(max(max(abs(r["own"] - r["logged_own"]), abs(r["impostor"] - r["logged_impostor"]))
                                            for r in rows), 4),
        "rows": rows,
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
