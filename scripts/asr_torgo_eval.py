"""TORGO WER/CER for the base ASR model and per-speaker LoRA adapters (M5).

    # baseline, all dysarthric speakers' test splits -> logs/torgo_baseline.json
    py -3.11 -m uv run python scripts/asr_torgo_eval.py baseline
    # base vs adapter on each speaker's test split -> logs/torgo_lora.json
    py -3.11 -m uv run python scripts/asr_torgo_eval.py lora --speakers F03 M01 F03_5min

Decoding = the production path: ankahi.asr n-best decode (beam search, num_beams=max(8, 2*n_best)=10,
n_best=5), top-1 = best mean log-prob hypothesis. Metrics: ankahi.asr.metrics.normalize
("en"); corpus WER/CER = total edits / total reference words (chars), plus mean
per-utterance WER.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import jiwer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from asr_torgo_prep import SPLITS, load_audio, read_split  # noqa: E402

from ankahi.asr import adapters, models  # noqa: E402
from ankahi.asr.metrics import normalize, wer  # noqa: E402
from ankahi.asr.nbest import decode_nbest  # noqa: E402

LOGS = ROOT / "logs"
BASE = "turbo"


def score(refs: list[str], hyps: list[str]) -> dict:
    r = [normalize(x, "en") for x in refs]
    h = [normalize(x, "en") for x in hyps]
    return {
        "n": len(r),
        "wer": round(float(jiwer.wer(r, h)), 4),
        "cer": round(float(jiwer.cer(r, h)), 4),
        "mean_utt_wer": round(sum(wer(a, b) for a, b in zip(refs, hyps)) / max(1, len(refs)), 4),
        "exact": round(sum(a == b for a, b in zip(r, h)) / max(1, len(r)), 4),
        # Whisper insertion loops on short dysarthric words dominate corpus WER; these two
        # show how much: per-utt WER capped at 1, and share of hyps > 3x the ref length.
        "mean_utt_wer_cap1": round(sum(min(1.0, wer(a, b)) for a, b in zip(refs, hyps)) / max(1, len(refs)), 4),
        "halluc_rate": round(sum(len(b.split()) > 3 * max(1, len(a.split())) for a, b in zip(r, h)) / max(1, len(r)), 4),
    }


def decode_split(df, adapter_dir: Path | None, adapter_name: str | None, audio=None) -> list[str]:
    """Top-1 text per row with the given adapter forced on (None = base)."""
    loaded = models.get(models.REGISTRY[BASE])
    audio = audio if audio is not None else load_audio(df)
    out = []
    with adapters.infer_lock:
        adapters.activate(loaded, adapter_name, adapter_dir)
        for a in audio:
            pairs = decode_nbest(loaded.model, loaded.processor, a, "en", n_best=5)
            out.append(pairs[0][0] if pairs else "")
        adapters.activate(loaded, None, None)
    return out


def run_baseline(speakers: list[str]) -> None:
    res = {"model": models.REGISTRY[BASE].model_id, "decode": "beam10 n_best5 top1 (mean logprob)", "speakers": {}}
    allr, allh = [], []
    for spk in speakers:
        df = read_split(spk, "test")
        t0 = time.time()
        hyps = decode_split(df, None, None)
        s = score(df["transcription"].tolist(), hyps)
        s["severity"], s["gender"] = df["severity"].iloc[0], df["gender"].iloc[0]
        s["decode_s"] = round(time.time() - t0, 1)
        s["utterances"] = [{"ref": r, "hyp": h} for r, h in zip(df["transcription"], hyps)]
        res["speakers"][spk] = s
        allr += df["transcription"].tolist()
        allh += hyps
        print(spk, {k: v for k, v in s.items() if k != "utterances"}, flush=True)
    res["all"] = score(allr, allh)
    (LOGS / "torgo_baseline.json").write_text(json.dumps(res, indent=2))
    print("all", res["all"])


def run_lora(names: list[str]) -> None:
    out_path = LOGS / "torgo_lora.json"
    res = json.loads(out_path.read_text()) if out_path.exists() else {}
    res.update({"model": models.REGISTRY[BASE].model_id, "decode": "beam10 n_best5 top1 (mean logprob)"})
    res.setdefault("speakers", {})
    for name in names:
        adir = adapters.ADAPTER_DIR / name
        meta = json.loads((adir / "meta.json").read_text())
        spk = meta["speaker"]
        df = read_split(spk, "test")
        audio = load_audio(df)
        refs = df["transcription"].tolist()
        base_h = decode_split(df, None, None, audio)
        lora_h = decode_split(df, adir, name, audio)
        b, lo = score(refs, base_h), score(refs, lora_h)
        res["speakers"][name] = {
            "speaker": spk,
            "severity": df["severity"].iloc[0],
            "gender": df["gender"].iloc[0],
            "n_test": len(df),
            "base_wer": b["wer"], "base_cer": b["cer"],
            "lora_wer": lo["wer"], "lora_cer": lo["cer"],
            "base_mean_utt_wer": b["mean_utt_wer"], "lora_mean_utt_wer": lo["mean_utt_wer"],
            "base_mean_utt_wer_cap1": b["mean_utt_wer_cap1"], "lora_mean_utt_wer_cap1": lo["mean_utt_wer_cap1"],
            "base_exact": b["exact"], "lora_exact": lo["exact"],
            "base_halluc_rate": b["halluc_rate"], "lora_halluc_rate": lo["halluc_rate"],
            "train_split": meta["train_split"],
            "train_minutes": meta["train_minutes"],
            "n_train": meta["n_train"],
            "epochs": meta["epochs_run"],
            "steps": meta["steps"],
            "best_val_loss": meta["best_val_loss"],
            "base_val_wer": meta["base_val_wer"], "lora_val_wer": meta["lora_val_wer"],
            "use_adapter": meta["use_adapter"],
            "train_wall_s": meta["wall_s"],
            "utterances": [{"ref": r, "base": x, "lora": y} for r, x, y in zip(refs, base_h, lora_h)],
        }
        print(name, {k: v for k, v in res["speakers"][name].items() if k != "utterances"}, flush=True)
        out_path.write_text(json.dumps(res, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["baseline", "lora"])
    ap.add_argument("--speakers", nargs="*")
    a = ap.parse_args()
    LOGS.mkdir(exist_ok=True)
    if a.mode == "baseline":
        summ = json.loads((SPLITS / "summary.json").read_text())
        run_baseline(a.speakers or sorted(summ["speakers"]))
    else:
        run_lora(a.speakers or json.loads((SPLITS / "summary.json").read_text())["chosen"])


if __name__ == "__main__":
    main()
