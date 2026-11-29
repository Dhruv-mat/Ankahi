"""Illustration only: re-score cached Hindi hypotheses strict vs indic vs translit.

Reads logs/real_nbest.jsonl (30 hi clips, user 'dhruv', conditions normal/slurred/whisper;
the 'slurred'/'whisper' ones are simulated speech). Writes logs/hindi_metric_artefact.json.
Not the official evaluation.
"""

from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ankahi.asr.metrics import score_all  # noqa: E402

KEYS = ["wer_strict", "wer_indic", "wer_translit", "cer_strict", "cer_indic", "cer_translit"]


def main() -> None:
    rows = [json.loads(line) for line in (ROOT / "logs/real_nbest.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if r["lang"] == "hi"]
    per_clip = []
    for r in rows:
        hyps = [h[0] for h in r["hypotheses"]]
        top1 = score_all(r["reference"], hyps[0], "hi")
        alls = [score_all(r["reference"], h, "hi") for h in hyps]
        oracle = {k: min(a[k] for a in alls) for k in KEYS}
        per_clip.append({"path": r["path"], "condition": r["condition"], "ref": r["reference"], "top1_text": hyps[0],
                         "top1": top1, "oracle": oracle})

    def agg(sel, which):
        sub = [c for c in per_clip if sel(c)]
        return {"n_clips": len(sub), **{k: round(st.mean(c[which][k] for c in sub), 4) for k in KEYS}}

    out = {
        "note": "illustration of the metric artefact on cached hypotheses, not the official evaluation; "
        "mean of per-clip scores; 'slurred' and 'whisper' clips are simulated speech",
        "source": "logs/real_nbest.jsonl (hi, 30 clips)",
        "overall": {w: agg(lambda c: True, w) for w in ("top1", "oracle")},
        "by_condition": {
            cond: {w: agg(lambda c, cond=cond: c["condition"] == cond, w) for w in ("top1", "oracle")}
            for cond in ("normal", "slurred", "whisper")
        },
        "clips_changed_by_indic_or_translit": [
            {"path": c["path"], "ref": c["ref"], "hyp": c["top1_text"], **{k: round(c["top1"][k], 3) for k in KEYS}}
            for c in per_clip
            if abs(c["top1"]["wer_strict"] - c["top1"]["wer_translit"]) > 1e-9
            or abs(c["top1"]["cer_strict"] - c["top1"]["cer_translit"]) > 1e-9
        ],
        "personal_ablation_json": "logs/personal_ablation.json holds only aggregate WER/CER, no hypotheses; not re-scorable",
    }
    (ROOT / "logs/hindi_metric_artefact.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for w in ("top1", "oracle"):
        print(w, out["overall"][w])
    for cond, v in out["by_condition"].items():
        print(cond, "top1", v["top1"])


if __name__ == "__main__":
    main()
