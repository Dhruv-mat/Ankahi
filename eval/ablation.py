"""M6 ablation: real-only LoRA vs synthetic->real LoRA, scored on REAL TORGO test only (unseen prompts).

    ANKAHI_ASR_FORCE_ADAPTERS=1 py -3.11 -m uv run python -m eval.ablation          # decode missing rows, score
    py -3.11 -m uv run python -m eval.ablation --no-decode                          # score from caches

Rows per speaker (all decoded through ankahi.asr.transcribe(audio,'en',user_id=...), top-1 of the n-best, current guarded
decoder incl. the post-penalty code; the base / real-only rows are reused from logs/torgo_audit_hyps.json, which was produced
after commit 5f72e49; ankahi/asr has changed since only in adapters.py, the opt-in force flag):
  base | SYN zero-shot (user_id="SYN") | real-only (F03, M01, F03_5min) | SYN->real (SYN_F03, SYN_M01, SYN_F03_5min)
ANKAHI_ASR_FORCE_ADAPTERS=1 is needed so SYN_F03_5min (own rule use_adapter=false) is applied; the rule outcome is reported too.
Every LoRA decode asserts ASRResult.adapter_id == requested adapter. Synthetic data is used only for pre-training; all scores are
on real speech. Scores reuse eval.torgo_audit.score (same normalisation, WER/CER/exact/S-D-I).
Paired comparison real-only vs SYN->real on per-utterance word edit counts: exact two-sided sign test (ties dropped) and a paired
bootstrap (10 000 resamples of utterances, seed 0) of the corpus-WER difference (SYN->real minus real-only).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("ANKAHI_ASR_FORCE_ADAPTERS", "1")  # must be set before ankahi.asr is used

import jiwer
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from ankahi.asr.metrics import normalize  # noqa: E402
from eval.torgo_audit import HYPS as AUDIT_HYPS, bucketise, rd, score  # noqa: E402

LOGS = ROOT / "logs"
HYPS = LOGS / "ablation_hyps.json"
OUT = LOGS / "ablation.json"
# (speaker, real-only adapter, synthetic->real adapter)
PAIRS = [("F03", "F03", "SYN_F03"), ("M01", "M01", "SYN_M01"), ("F03", "F03_5min", "SYN_F03_5min")]
SPEAKERS = ["F03", "M01"]


def decode_missing() -> dict:
    cache = json.loads(HYPS.read_text(encoding="utf-8")) if HYPS.exists() else {}
    from ankahi.asr import transcribe
    from asr_torgo_prep import load_audio

    jobs = [(spk, "SYN") for spk in SPEAKERS] + [(spk, syn) for spk, _, syn in PAIRS]
    audio_by_spk: dict[str, list] = {}
    for spk, name in jobs:
        key = f"{spk}/{name}"
        te = rd(spk, "test")
        if key in cache and len(cache[key]["hyps"]) == len(te):
            continue
        audio = audio_by_spk.setdefault(spk, load_audio(te))
        t0 = time.time()
        hyps, ids = [], set()
        for a in audio:
            r = transcribe(a, "en", user_id=name)
            ids.add(r.adapter_id)
            assert r.adapter_id == name, f"{key}: adapter_id {r.adapter_id!r} != {name!r}"
            hyps.append(r.hypotheses[0].text)
        cache[key] = {"hyps": hyps, "adapter_ids": sorted(map(str, ids)), "n": len(hyps)}
        HYPS.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        print(f"decoded {key} n={len(hyps)} adapter_ids={ids} in {time.time() - t0:.0f}s", flush=True)
    return cache


def utt_edits(ref: str, hyp: str) -> tuple[int, int]:
    r, h = normalize(ref, "en"), normalize(hyp, "en")
    po = jiwer.process_words(r, h)
    return po.substitutions + po.deletions + po.insertions, po.hits + po.substitutions + po.deletions


def sign_test(better: int, worse: int) -> float:
    n = better + worse
    if n == 0:
        return 1.0
    k = min(better, worse)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * p)


def paired(refs: list[str], real_h: list[str], syn_h: list[str]) -> dict:
    er = np.array([utt_edits(r, h)[0] for r, h in zip(refs, real_h)])
    es = np.array([utt_edits(r, h)[0] for r, h in zip(refs, syn_h)])
    nw = np.array([utt_edits(r, h)[1] for r, h in zip(refs, real_h)])
    better, worse, same = int((es < er).sum()), int((es > er).sum()), int((es == er).sum())
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(refs), size=(10000, len(refs)))
    d = (es[idx].sum(1) - er[idx].sum(1)) / nw[idx].sum(1)  # >0: SYN->real worse
    lo, hi = np.percentile(d, [2.5, 97.5])
    boot_p = float(min(1.0, 2 * min((d >= 0).mean(), (d <= 0).mean())))
    return {"n": len(refs), "syn_real_better": better, "syn_real_worse": worse, "same": same,
            "sign_test_p": round(sign_test(better, worse), 4),
            "wer_diff_pts": round(100 * float((es.sum() - er.sum()) / nw.sum()), 2),
            "wer_diff_ci95_pts": [round(100 * float(lo), 2), round(100 * float(hi), 2)],
            "bootstrap_p": round(boot_p, 4)}


def build(decode: bool = False) -> dict:
    audit = json.loads(AUDIT_HYPS.read_text(encoding="utf-8"))
    cache = decode_missing() if decode else (json.loads(HYPS.read_text(encoding="utf-8")) if HYPS.exists() else {})
    if not cache:
        return {}
    rows = []
    for spk, real, syn in PAIRS:
        te, tr = rd(spk, "test"), rd(spk, "train")
        # the unseen bucket is defined against the FULL train+val prompt set for every row (the 5-min adapters saw a subset of it)
        seen = set(tr["text_key"])
        full_b = bucketise(te, seen, {w for t in seen for w in t.split()})
        seen5 = set(rd(spk, "train5min")["text_key"]) | set(tr["text_key"][tr["split"] == "val"])
        n_seen = len(full_b.get("seen", [])); n_seen5 = len(bucketise(te, seen5, set()).get("seen", []))
        idx = full_b["unseen"]
        refs = [te["transcription"].iloc[i] for i in idx]
        pick = lambda hs: [hs[i] for i in idx]  # noqa: E731
        base_h = pick(audit[f"{spk}/base"])
        real_h = pick(audit[f"{spk}/{real}"])
        syn_key = f"{spk}/{syn}"
        if syn_key not in cache:
            continue
        syn_h = pick(cache[syn_key]["hyps"])
        zs_h = pick(cache[f"{spk}/SYN"]["hyps"]) if f"{spk}/SYN" in cache else None
        meta = json.loads((ROOT / "data" / "adapters" / syn / "meta.json").read_text())
        rmeta = json.loads((ROOT / "data" / "adapters" / real / "meta.json").read_text())
        rows.append({
            "speaker": spk, "real_only_adapter": real, "syn_real_adapter": syn, "n": len(idx),
            "seen_bucket_n": n_seen, "seen_bucket_n_5min_subset": n_seen5,
            "base": score(refs, base_h),
            "syn_zero_shot": score(refs, zs_h) if zs_h else None,
            "real_only": score(refs, real_h),
            "syn_real": score(refs, syn_h),
            "paired": paired(refs, real_h, syn_h),
            "adapter_ids": {"SYN": cache.get(f"{spk}/SYN", {}).get("adapter_ids"), syn: cache[syn_key]["adapter_ids"]},
            "rule": {"syn_real_use_adapter": meta.get("use_adapter"), "syn_real_val_wer": [meta.get("base_val_wer"), meta.get("lora_val_wer")],
                     "real_only_use_adapter": rmeta.get("use_adapter"), "real_only_best_val_loss": rmeta.get("best_val_loss"),
                     "syn_real_best_val_loss": meta.get("best_val_loss")},
        })
    return {"rows": rows, "label": "synthetic data used only for LoRA pre-training; all scores on REAL TORGO test speech, unseen prompts",
            "decoder": "ankahi.asr.transcribe(audio,'en',user_id=...) top-1, guarded decoder (post-penalty), ANKAHI_ASR_FORCE_ADAPTERS=1 for SYN_* rows",
            "generated": time.strftime("%Y-%m-%d %H:%M")}


def md(ab: dict) -> list[str]:
    if not ab or not ab.get("rows"):
        return ["pending (run `ANKAHI_ASR_FORCE_ADAPTERS=1 py -3.11 -m uv run python -m eval.ablation`)."]
    f = lambda x: f"{100 * x:.1f}"  # noqa: E731
    L = ["**Synthetic data was used ONLY to pre-train the LoRA (Parler-TTS clips, 78 min, 0 prompt overlap with TORGO); every score below is on REAL "
         "TORGO test speech, unseen prompts only.** Rates in %, corpus WER/CER (total edits / total reference words or characters), "
         "top-1, guarded decoder, beam 10, n_best 5, same normalisation as section 4. 'Exact' = share of utterances matching the prompt exactly. "
         "Only 2 dysarthric speakers (F03 mild, M01 severe), so this is a pilot, not a population result.", "",
         "| speaker / adapters | N | base WER / CER / exact | SYN zero-shot WER / CER / exact | real-only WER / CER / exact | SYN->real WER / CER / exact |",
         "|---|---:|---|---|---|---|"]
    cell = lambda s: "n/a" if not s else f"{f(s['wer'])} / {f(s['cer'])} / {f(s['exact'])}"  # noqa: E731
    for r in ab["rows"]:
        L.append(f"| {r['speaker']}: {r['real_only_adapter']} vs {r['syn_real_adapter']} | {r['n']} | {cell(r['base'])} | {cell(r['syn_zero_shot'])} "
                 f"| {cell(r['real_only'])} | {cell(r['syn_real'])} |")
    L += ["", "Paired per-utterance comparison, real-only vs SYN->real (word edits per utterance; 'better' = SYN->real has fewer edits). "
          "Sign test: exact two-sided, ties dropped. Bootstrap: 10 000 resamples of utterances, corpus-WER difference SYN->real minus real-only "
          "(positive = SYN->real worse), 95% CI, two-sided p.", "",
          "| speaker / adapters | N | better | worse | same | sign-test p | WER diff (pts) [95% CI] | bootstrap p | insertion share real-only / SYN->real | S / D / I real-only | S / D / I SYN->real |",
          "|---|---:|---:|---:|---:|---:|---|---:|---|---|---|"]
    for r in ab["rows"]:
        p = r["paired"]
        L.append(f"| {r['speaker']}: {r['real_only_adapter']} vs {r['syn_real_adapter']} | {p['n']} | {p['syn_real_better']} | {p['syn_real_worse']} | {p['same']} "
                 f"| {p['sign_test_p']:.3f} | {p['wer_diff_pts']:+.1f} [{p['wer_diff_ci95_pts'][0]:+.1f}, {p['wer_diff_ci95_pts'][1]:+.1f}] | {p['bootstrap_p']:.3f} "
                 f"| {f(r['real_only']['insertion_share'])} / {f(r['syn_real']['insertion_share'])} "
                 f"| {r['real_only']['S']} / {r['real_only']['D']} / {r['real_only']['I']} | {r['syn_real']['S']} / {r['syn_real']['D']} / {r['syn_real']['I']} |")
    L += ["", "Checks: seen-prompt bucket N = " + ", ".join(f"{r['syn_real_adapter']} {r['seen_bucket_n']} (5-min subset view {r['seen_bucket_n_5min_subset']})" for r in ab["rows"])
          + "; every LoRA decode asserted `ASRResult.adapter_id` == requested adapter (recorded: "
          + "; ".join(f"{r['speaker']} {r['adapter_ids']}" for r in ab["rows"]) + "). SYN_F03_5min was applied through `ANKAHI_ASR_FORCE_ADAPTERS=1`; "
          "its own fallback rule says `use_adapter=" + str(next((r['rule']['syn_real_use_adapter'] for r in ab['rows'] if r['syn_real_adapter'] == 'SYN_F03_5min'), '?'))
          + "` (val WER 0.202 base vs 0.214), so in production it would run the base model. Best real-val loss, real-only -> SYN->real: "
          + "; ".join(f"{r['real_only_adapter']} {r['rule']['real_only_best_val_loss']} -> {r['rule']['syn_real_best_val_loss']}" for r in ab["rows"]) + "."]
    return L


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-decode", action="store_true")
    a = ap.parse_args()
    ab = build(decode=not a.no_decode)
    OUT.write_text(json.dumps(ab, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(md(ab)))


if __name__ == "__main__":
    main()
