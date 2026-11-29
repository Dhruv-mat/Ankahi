"""Cross-style phrase-matching eval on the real phrase bank, in one command.

    PYTHONIOENCODING=utf-8 py -3.11 -m uv run python scripts/match_eval.py [--save-params] [--no-visual]

Input : eval/phrasebank_manifest.csv (written by the recorder: path, video_path, lang, phrase_id, style,
        reference, ...) or, if it is missing/empty, a scan of data/phrasebank/{phrase_id}/{style}.wav (+ .webm/.mp4).
Visual: VSR encoder features cached in data/visual_feats/phrasebank/{phrase_id}/{style}.npy (+ index.json);
        missing ones are extracted through the Auto-AVSR WSL worker (127.0.0.1:8020). If the worker is
        down the run continues audio-only (reported).
Audio : WavLM features cached in data/match_cache/phrasebank/ (keyed by file mtime).
Protocol (per language): enrol one style, query each other one; enrol all-but-one, query the held-out one.
Reports audio (mean / DTW), visual (mean / DTW), fused (leave-one-query-style-out CV) top-1/top-3 by query
style, accuracy vs audio-quality bins (chart data), and the fusion params tuned on everything.
Output: logs/match_eval.json. --save-params writes data/phrasebank_index/fusion_params.json (used by match()).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ankahi.match import features as F  # noqa: E402
from ankahi.match import protocol as P  # noqa: E402

MANIFEST = ROOT / "eval/phrasebank_manifest.csv"
PB = ROOT / "data/phrasebank"
VCACHE = ROOT / "data/visual_feats/phrasebank"
ACACHE = ROOT / "data/match_cache/phrasebank"
STYLES = ("normal", "whisper", "mumbled")


def rows() -> list[dict]:
    if MANIFEST.exists():
        rs = [r for r in csv.DictReader(open(MANIFEST, encoding="utf-8")) if r.get("path")]
        if rs:
            return rs
    out = []
    for wav in sorted(PB.glob("*/*.wav")):
        if wav.stem not in STYLES:
            continue  # skips *_native.wav
        vid = next((p for ext in (".webm", ".mp4") if (p := wav.with_suffix(ext)).exists()), None)
        ref = wav.parent / "references.txt"
        out.append({"path": str(wav.relative_to(ROOT)), "video_path": str(vid.relative_to(ROOT)) if vid else "",
                    "lang": "?", "phrase_id": wav.parent.name, "style": wav.stem,
                    "reference": ref.read_text(encoding="utf-8").splitlines()[0] if ref.exists() else ""})
    return out


def audio_layers(path: Path, seg: np.ndarray) -> dict[int, np.ndarray]:
    ACACHE.mkdir(parents=True, exist_ok=True)
    cp = ACACHE / f"{path.parent.name}_{path.stem}_L{F.LAYER}.npz"
    mt = path.stat().st_mtime
    if cp.exists():
        z = np.load(cp)
        if float(z["mtime"]) == mt:
            return {F.LAYER: z["x"].astype(np.float32)}
    L = F.wavlm_layers(seg, [F.LAYER])
    np.savez(cp, x=L[F.LAYER].astype(np.float16), mtime=mt)
    return L


def visual(r: dict, vindex: dict, use_visual: bool, status: dict) -> tuple[np.ndarray | None, float]:
    key = f"{r['phrase_id']}/{r['style']}"
    fp = VCACHE / r["phrase_id"] / f"{r['style']}.npy"
    if fp.exists() and key in vindex:
        return np.load(fp), F.visual_reliability(vindex[key])
    vp = r.get("video_path")
    if not (use_visual and vp and (ROOT / vp).exists()) or status.get("worker_down"):
        return None, 0.0
    from ankahi.visual import avsr_client

    try:
        res = avsr_client.features(ROOT / vp, out_dir=VCACHE / r["phrase_id"])
    except avsr_client.AvsrUnavailable:
        status["worker_down"] = True
        print("AVSR worker unavailable: continuing audio-only for clips without cached visual features")
        return None, 0.0
    except avsr_client.AvsrError as e:
        status.setdefault("errors", []).append(f"{key}: {e}")
        return None, 0.0
    vindex[key] = res.get("stats") or {}
    status["extracted"] = status.get("extracted", 0) + 1
    if not res.get("ok"):
        return None, 0.0
    # worker names the file after the video stem (= style), which is exactly fp
    return np.load(res["feats_path"]), F.visual_reliability(vindex[key])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--save-params", action="store_true")
    ap.add_argument("--no-visual", action="store_true", help="do not call the AVSR worker")
    a = ap.parse_args()
    rs = rows()
    if not rs:
        print(f"No phrase-bank recordings yet ({MANIFEST.relative_to(ROOT)} empty, nothing in data/phrasebank/).")
        return
    VCACHE.mkdir(parents=True, exist_ok=True)
    vip = VCACHE / "index.json"
    vindex = json.loads(vip.read_text(encoding="utf-8")) if vip.exists() else {}
    status: dict = {}
    items = []
    for r in rs:
        p = ROOT / r["path"]
        if not p.exists():
            continue
        audio = F.load_audio(p)
        seg, _ = F.trim(audio)
        v, r_v = visual(r, vindex, not a.no_visual, status)
        f = F.build(audio, F.SR, v_frames=v, r_v=r_v, audio_layers=audio_layers(p, seg))
        items.append({"group": r.get("lang") or "?", "phrase_id": r["phrase_id"], "text": r.get("reference", ""),
                      "cond": r["style"], "feats": f})
    vip.write_text(json.dumps(vindex, indent=1), encoding="utf-8")
    trials = P.make_trials(items)
    if not trials:
        print(f"{len(items)} clips but no cross-style pairs yet (each phrase needs >= 2 styles).")
        return
    rep = P.full_report(trials)
    n_v = sum(it["feats"].v_frames is not None for it in items)
    out = {"data": "data/phrasebank (user recordings; whisper/mumbled are SIMULATED styles)",
           "clips": len(items), "phrases": len({(i['group'], i['phrase_id']) for i in items}),
           "clips_with_visual": n_v, "visual_status": status, "model": F.WAVLM_ID, "layer": F.LAYER,
           "chance_top1_by_group": {g: round(1 / len({i['phrase_id'] for i in items if i['group'] == g}), 3)
                                    for g in {i['group'] for i in items}},
           "mean_q_a_by_style": {s: round(float(np.mean([i["feats"].q_a for i in items if i["cond"] == s])), 3)
                                 for s in {i["cond"] for i in items}},
           "mean_r_v_by_style": {s: round(float(np.mean([i["feats"].r_v for i in items if i["cond"] == s])), 3)
                                 for s in {i["cond"] for i in items}}, **rep}
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs/match_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    R = rep["report"]
    print(f"{len(items)} clips, {out['phrases']} phrases, {n_v} with visual, {len(trials)} trials; chance {out['chance_top1_by_group']}")
    for m in ("audio_mean", "audio_dtw", "visual_mean", "visual_dtw", "fused_cv"):
        if R[m]["all"].get("n"):
            per = "  ".join(f"{c} {v['top1']:.2f}/{v['top3']:.2f}" for c, v in R[m]["qcond"].items())
            print(f"{m:12s} all {R[m]['all']['top1']:.2f}/{R[m]['all']['top3']:.2f}   {per}")
    print("quality bins (top-1):", rep["quality_bins_top1"])
    print("params (tuned on all):", rep["params_tuned_on_all"])
    if a.save_params:
        dst = ROOT / "data/phrasebank_index/fusion_params.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(rep["params_tuned_on_all"], indent=1), encoding="utf-8")
        print("saved", dst.relative_to(ROOT))


if __name__ == "__main__":
    main()
