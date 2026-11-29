"""Item 1 (30 Nov overnight): the v2 personal recipe on EVERY TORGO dysarthric speaker, unseen-prompt test splits.

    py -3.11 -m uv run python eval/torgo_v2.py [--speakers F01 ...] [--workers 2] [--report-only]

Per speaker (TORGO splits from scripts/asr_torgo_prep.py: prompt-disjoint train/val/test, seed 1234):
  base  = whisper-large-v3-turbo, production guarded n-best decode (no adapter)
  v1    = v1 personal recipe: LoRA r16 on encoder layers 0-15, lr 2e-4, 8 epochs, SpecAugment, 1 seed (1234)
  v2    = v2 recipe: same + --augment (speed 0.9/1.0/1.1 + light noise), 3 seeds (1234/1/2), exact LoRA-delta average
Training data = the speaker's `train5min` split (~5 min, the size of one Personalise session) + `val` for early
stopping; the test split (prompts never seen in training) is only decoded. The recipe was chosen on the USER's data,
so TORGO is an out-of-sample check of the recipe itself.
Metrics: corpus WER (ankahi.asr.metrics normalize "en", strict), top-1 and best-of-3 (oracle over the top 3 of the
5-best). 95 % CIs: bootstrap (10k) over unique test PROMPTS (clusters: array + head mic, repeats), paired for deltas.
Outputs: logs/torgo_v2.json, docs/torgo-v2.md, docs/charts/deck_torgo_v2.png. Academic licence (Rudzicz et al. 2012).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ["ANKAHI_CLOUD_RETRY"] = "0"
os.environ["ANKAHI_ASR_FORCE_ADAPTERS"] = "1"  # score the adapters themselves (tiny-val fallback flag ignored)

ADIR = ROOT / "data" / "adapters_torgo"
CACHE = ROOT / "data" / "cv" / "torgo_v2"
OUT_JSON = ROOT / "logs" / "torgo_v2.json"
OUT_MD = ROOT / "docs" / "torgo-v2.md"
CHART = ROOT / "docs" / "charts" / "deck_torgo_v2.png"
SPEAKERS = ["F01", "F03", "F04", "M01", "M02", "M03", "M04", "M05"]
SEEDS = (1234, 1, 2)
B = 10000
COMMON = ["--base", "turbo", "--train-split", "train5min", "--encoder-layers", "16", "--rank", "16", "--dropout", "0.1",
          "--lr", "2e-4", "--epochs", "8", "--batch-size", "4", "--patience", "3", "--min-free-gb", "2.3",
          "--log-every", "10", "--wer-n", "2", "--max-minutes", "12"]


def severity() -> dict[str, str]:
    s = json.loads((ROOT / "data" / "torgo" / "splits" / "summary.json").read_text(encoding="utf-8"))["speakers"]
    return {k: v["severity"] for k, v in s.items()}


def train(spk: str, recipe: str, seed: int) -> Path:
    out = ADIR / spk / f"{recipe}_s{seed}"
    if (out / "meta.json").exists() and (out / "adapter_model.safetensors").exists():
        return out
    cmd = [sys.executable, str(ROOT / "scripts" / "asr_lora_train.py"), "--speaker", spk, "--name", f"torgo_{spk}_{recipe}_s{seed}",
           "--out-dir", str(out), "--seed", str(seed), *COMMON]
    cmd += ["--augment", "--eval-every", "45"] if recipe == "v2" else ["--eval-every", "15"]
    t0 = time.time()
    r = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "PYTHONIOENCODING": "utf-8"}, capture_output=True, text=True, encoding="utf-8")
    with (ROOT / "logs" / "torgo_v2_train.log").open("a", encoding="utf-8") as f:
        f.write(f"=== {spk} {recipe} s{seed} rc={r.returncode} {time.time() - t0:.0f}s\n{(r.stdout or '')[-800:]}\n{(r.stderr or '')[-800:]}\n")
    if r.returncode != 0 or not (out / "meta.json").exists():
        raise RuntimeError(f"training failed: {spk} {recipe} s{seed} (see logs/torgo_v2_train.log)")
    print(f"  trained {spk} {recipe} s{seed} in {time.time() - t0:.0f}s", flush=True)
    return out


def build(spk: str) -> None:
    train(spk, "v1", 1234)
    for sd in SEEDS:
        train(spk, "v2", sd)
    avg = ADIR / spk / "v2_avg3"
    if not (avg / "meta.json").exists():
        from eval.lora_avg import average_adapters

        average_adapters([ADIR / spk / f"v2_s{sd}" for sd in SEEDS], avg)


def decode(spk: str, row: str) -> list[dict]:
    """Per test utterance: {text_key, n_ref_words, err_top1, err_best3} (cached)."""
    from asr_torgo_prep import load_audio, read_split

    from ankahi.asr import adapters, models, transcribe
    from ankahi.asr.metrics import normalize, score_all

    cf = CACHE / f"{spk}_{row}.json"
    if cf.exists():
        return json.loads(cf.read_text(encoding="utf-8"))
    df = read_split(spk, "test").reset_index(drop=True)
    audio = load_audio(df)
    old = adapters.ADAPTER_DIR
    user = None
    if row != "base":
        adapters.ADAPTER_DIR = ADIR / spk
        user = {"v1": "v1_s1234", "v2": "v2_avg3"}[row]
    out = []
    try:
        for a, ref, key in zip(audio, df["transcription"], df["text_key"]):
            res = transcribe(a, "en", user_id=user, n_best=5, model="turbo")
            hyps = [h.text for h in res.hypotheses] or [""]
            n = max(1, len(normalize(ref, "en", "strict").split()))
            w = [score_all(ref, h, "en")["wer_strict"] for h in hyps]
            out.append({"text_key": key, "n": n, "e1": w[0] * n, "e3": min(w[:3]) * n, "hyp": hyps[0], "ref": ref})
    finally:
        adapters.ADAPTER_DIR = old
        models.unload()
    CACHE.mkdir(parents=True, exist_ok=True)
    cf.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def stats(rows: dict[str, list[dict]], seed: int = 0) -> dict:
    keys = sorted({r["text_key"] for r in rows["base"]})
    pos = {k: i for i, k in enumerate(keys)}

    def arr(recs, e):
        E, N = np.zeros(len(keys)), np.zeros(len(keys))
        for r in recs:
            E[pos[r["text_key"]]] += r[e]
            N[pos[r["text_key"]]] += r["n"]
        return E, N

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), (B, len(keys)))
    out: dict = {"n_utts": len(rows["base"]), "n_prompts": len(keys)}
    A = {(row, e): arr(recs, e) for row, recs in rows.items() for e in ("e1", "e3")}
    for (row, e), (E, N) in A.items():
        bt = E[idx].sum(1) / N[idx].sum(1)
        out.setdefault(row, {})["top1" if e == "e1" else "best3"] = {
            "wer": round(float(E.sum() / N.sum()), 4), "ci95": [round(float(np.percentile(bt, 2.5)), 4), round(float(np.percentile(bt, 97.5)), 4)]}
    for a, b in (("v2", "base"), ("v1", "base"), ("v2", "v1")):
        if a not in rows or b not in rows:
            continue
        d = {}
        for e in ("e1", "e3"):
            (Ea, Na), (Eb, Nb) = A[(a, e)], A[(b, e)]
            bd = Ea[idx].sum(1) / Na[idx].sum(1) - Eb[idx].sum(1) / Nb[idx].sum(1)
            d["top1" if e == "e1" else "best3"] = {"delta": round(float(Ea.sum() / Na.sum() - Eb.sum() / Nb.sum()), 4),
                                                   "ci95": [round(float(np.percentile(bd, 2.5)), 4), round(float(np.percentile(bd, 97.5)), 4)]}
        out[f"{a}-{b}"] = d
    return out


def chart(res: dict, sev: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = {"mild": 0, "moderate": 1, "moderate-severe": 2, "severe": 3}
    spks = sorted(res, key=lambda s: (order.get(sev[s], 9), s))
    rows = [("base", "Base Whisper", "#B9A99A"), ("v1", "Personal v1", "#8C6E57"), ("v2", "Ankahi v2 (aug + avg)", "#3E2C23")]
    fig, ax = plt.subplots(figsize=(12, 5.2), dpi=150)
    fig.patch.set_facecolor("#FAF7F2")
    ax.set_facecolor("#FAF7F2")
    x = np.arange(len(spks))
    w = 0.27
    for i, (row, lab, col) in enumerate(rows):
        v = [100 * res[s][row]["top1"]["wer"] for s in spks]
        lo = [100 * (res[s][row]["top1"]["wer"] - res[s][row]["top1"]["ci95"][0]) for s in spks]
        hi = [100 * (res[s][row]["top1"]["ci95"][1] - res[s][row]["top1"]["wer"]) for s in spks]
        ax.bar(x + (i - 1) * w, v, w, label=lab, color=col, yerr=[lo, hi], capsize=2, error_kw={"elinewidth": 0.8, "ecolor": "#5A4A40"})
    b3 = [100 * res[s]["v2"]["best3"]["wer"] for s in spks]
    ax.scatter(x + w, b3, marker="_", s=260, color="#C8553D", zorder=5, label="Ankahi v2 best-of-3")
    ax.set_xticks(x, [f"{s}\n{sev[s]}" for s in spks], fontsize=9)
    ax.set_ylabel("Word error rate, % (lower is better)")
    ax.set_title("TORGO dysarthric speakers, unseen prompts: ~5 min of each speaker's speech", fontsize=12, color="#2B1F19")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, ncol=4, loc="upper left")
    ax.set_ylim(0, max(110, ax.get_ylim()[1]))
    fig.text(0.01, 0.005, "Real dysarthric speech (TORGO, academic licence). 95 % CI: bootstrap over test prompts.", fontsize=8, color="#5A4A40")
    fig.tight_layout()
    CHART.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART, facecolor=fig.get_facecolor())


def write_md(res: dict, sev: dict) -> None:
    def p(x):
        return f"{100 * x:.1f}"

    def ci(c):
        return f"[{100 * c[0]:+.1f}, {100 * c[1]:+.1f}]"

    L = ["# TORGO: the v2 personal recipe on every dysarthric speaker (unseen prompts)", "",
         "Generated by `eval/torgo_v2.py`. Real dysarthric speech (TORGO, academic licence, Rudzicz et al. 2012). Each speaker: "
         "adapter trained on ~5 min of their speech (`train5min`), early-stopped on `val`, scored on `test` prompts never seen in "
         "training. Base = whisper-large-v3-turbo with the production guarded decoder. v1 = personal recipe without augmentation "
         "(1 seed); v2 = with augmentation, 3 seeds exactly averaged (the live recipe). WER strict, corpus-pooled; best-of-3 = "
         "oracle over the top 3 hypotheses (what the patient-pick screen shows). 95 % CI = bootstrap over test prompts.", "",
         "| speaker | severity | test utts / prompts | base top-1 | v1 top-1 | **v2 top-1** | v2 best-of-3 | Δ v2−base [95 % CI] | Δ v2−v1 [95 % CI] |",
         "|---|---|---|---|---|---|---|---|---|"]
    order = {"mild": 0, "moderate": 1, "moderate-severe": 2, "severe": 3}
    for s in sorted(res, key=lambda s: (order.get(sev[s], 9), s)):
        r = res[s]
        L.append(f"| {s} | {sev[s]} | {r['n_utts']} / {r['n_prompts']} | {p(r['base']['top1']['wer'])} % | {p(r['v1']['top1']['wer'])} % | "
                 f"**{p(r['v2']['top1']['wer'])} %** | {p(r['v2']['best3']['wer'])} % | {100 * r['v2-base']['top1']['delta']:+.1f} {ci(r['v2-base']['top1']['ci95'])} | "
                 f"{100 * r['v2-v1']['top1']['delta']:+.1f} {ci(r['v2-v1']['top1']['ci95'])} |")
    L += ["", "![TORGO per speaker](charts/deck_torgo_v2.png)", ""]
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--speakers", nargs="*", default=SPEAKERS)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    sev = severity()
    if not a.report_only:
        with ThreadPoolExecutor(a.workers) as ex:  # training runs in subprocesses; 2 fit on the GPU side by side
            futs = {s: ex.submit(build, s) for s in a.speakers}
            for s, f in futs.items():
                try:
                    f.result()
                except Exception as e:
                    print(f"FAILED {s}: {e}", flush=True)
    res = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    for s in a.speakers:
        if not (ADIR / s / "v2_avg3" / "meta.json").exists() and not a.report_only:
            continue
        try:
            rows = {row: decode(s, row) for row in ("base", "v1", "v2")}
        except Exception as e:
            print(f"decode FAILED {s}: {e}", flush=True)
            continue
        res[s] = stats(rows)
        OUT_JSON.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
        print(s, sev[s], {k: res[s][k]["top1"]["wer"] for k in ("base", "v1", "v2")}, flush=True)
    if res:
        write_md(res, sev)
        chart(res, sev)


if __name__ == "__main__":
    main()
