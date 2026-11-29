"""Run Auto-AVSR over data/video/{hi,en}/{cond}/NNN.webm. Run INSIDE WSL:
  source ~/avsr/venv/bin/activate && python scripts/avsr_batch.py
Writes data/visual_feats/{lang}/{cond}/NNN.npy (T x 768 encoder frames) + NNN_mean.npy, an index.json with ROI stats,
vsr_nbest.jsonl (English only) and summary.json (English VSR WER per condition). data/ is gitignored; videos are never copied.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ankahi" / "visual" / "wsl"))
import core  # noqa: E402
import numpy as np  # noqa: E402

VID, OUT = ROOT / "data" / "video", ROOT / "data" / "visual_feats"


def refs(d: Path) -> dict[str, str]:
    p = d / "references.txt"
    return dict(l.split("\t", 1) for l in p.read_text(encoding="utf8").splitlines() if "\t" in l) if p.exists() else {}


def main():
    m = core.AVSR()
    index, errs, tot = {}, {}, {}
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "vsr_nbest.jsonl").open("w", encoding="utf8") as nb:
        for lang in ("en", "hi"):
            for cond in ("normal", "whisper", "slurred"):
                d = VID / lang / cond
                R = refs(d)
                for v in sorted(d.glob("*.webm")):
                    key = f"{lang}/{cond}/{v.stem}"
                    try:
                        r = m.run(str(v), nbest=5 if lang == "en" else 0)
                    except Exception as e:  # keep going
                        index[key] = {"error": repr(e)}
                        print(key, "ERROR", e, flush=True)
                        continue
                    index[key] = r["stats"]
                    if r["feats"] is None:
                        print(key, "NOFACE", flush=True)
                        continue
                    od = OUT / lang / cond
                    od.mkdir(parents=True, exist_ok=True)
                    np.save(od / f"{v.stem}.npy", r["feats"].astype(np.float32))
                    np.save(od / f"{v.stem}_mean.npy", r["feats"].mean(0).astype(np.float32))
                    if lang == "en":
                        ref = R.get(v.stem, "")
                        top = r["nbest"][0]["text"] if r["nbest"] else ""
                        e, n = core.wer(ref, top)
                        oe = min((core.wer(ref, h["text"])[0] for h in r["nbest"]), default=n)
                        t = tot.setdefault(cond, [0, 0, 0, 0])
                        t[0] += e; t[1] += n; t[2] += oe; t[3] += 1
                        nb.write(json.dumps({"lang": lang, "cond": cond, "id": v.stem, "reference": ref,
                                             "nbest": r["nbest"], "wer_top1_edits": e, "ref_words": n}) + "\n")
                        nb.flush()
                    print(key, r["stats"].get("detect_rate"), r["stats"].get("enc_shape"),
                          (r["nbest"][0]["text"] if r["nbest"] else ""), flush=True)
    (OUT / "index.json").write_text(json.dumps(index, indent=1))
    summ = {"model": core.CKPT.name, "english_vsr": {c: {"clips": t[3], "wer_top1": t[0] / max(t[1], 1),
                                                       "wer_oracle_top5": t[2] / max(t[1], 1), "ref_words": t[1]} for c, t in tot.items()},
            "roi": {}}
    for lang in ("en", "hi"):
        for cond in ("normal", "whisper", "slurred"):
            s = [v for k, v in index.items() if k.startswith(f"{lang}/{cond}/") and "frames" in v]
            if s:
                summ["roi"][f"{lang}/{cond}"] = {"clips": len(s), "frames": sum(x["frames"] for x in s),
                                                  "frames_with_face": sum(x["frames_with_face"] for x in s),
                                                  "clips_noface": sum(x["frames_with_face"] == 0 for x in s),
                                                  "mouth_in_frame_rate": float(np.mean([x.get("mouth_in_frame_rate", 0) for x in s])),
                                                  "clips_mouth_mostly_cut": sum(x.get("mouth_in_frame_rate", 0) < 0.5 for x in s)}
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
