"""Item 2 (30 Nov overnight): a stage-1 "impaired speech" adapter trained on TORGO dysarthric speakers.

    py -3.11 -m uv run python eval/torgo_stage1.py all      # TORGO_DYS_EN_ALL + TORGO_DYS_HI_ALL (for the user's stack)
    py -3.11 -m uv run python eval/torgo_stage1.py loso     # 8 leave-one-speaker-out adapters + TORGO evaluation

Stage-1 data: each training speaker's TORGO `train` split capped to MINUTES min (seeded), `val` capped for early stopping.
Leave-one-speaker-out (LOSO): the adapter for held-out speaker S never sees S, AND drops every utterance (any speaker)
whose prompt text is in S's test split, so S's test prompts stay unseen in every stage. The user-stack adapters (ALL)
use all 8 speakers (the user is not in TORGO; the Personalise sentences are checked for overlap).
Structure matches the personal adapters so the personal stage can continue from them (--init-adapter):
  EN: whisper-large-v3-turbo, LoRA r16 on encoder layers 0-15 (fresh).
  HI: IndicWhisper-medium-hi, init VAANI_HI_XL (r16, encoder layers 0-11), English TORGO labels; only the encoder learns
      (decoder frozen), so this tests whether dysarthric ACOUSTICS transfer across languages.
LOSO evaluation per speaker S (test split, guarded decode, WER strict, prompt-bootstrap CIs):
  base | stage1_loso (zero-shot to an unseen speaker) | v2 personal s1234 (item 1) | stage1_loso + v2 personal s1234
Outputs logs/torgo_stage1.json, docs/torgo-stage1.md.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ["ANKAHI_CLOUD_RETRY"] = "0"
os.environ["ANKAHI_ASR_FORCE_ADAPTERS"] = "1"

from asr_torgo_prep import read_split  # noqa: E402

import eval.torgo_v2 as tv  # noqa: E402

A = ROOT / "data" / "adapters"
S1 = ROOT / "data" / "adapters_torgo" / "_stage1"
MAN = ROOT / "data" / "adapters_torgo" / "_manifests"
SPK = tv.SPEAKERS
MINUTES = 5.0
VAL_MIN = 0.6


def cap(d: pd.DataFrame, minutes: float, seed: int) -> pd.DataFrame:
    d = d.sample(frac=1.0, random_state=seed)
    keep = d["duration"].cumsum() <= minutes * 60
    return d[keep]


def manifest(train_spk: list[str], exclude_texts: set[str], name: str) -> Path:
    rows = []
    for i, s in enumerate(train_spk):
        tr = read_split(s, "train")
        va = read_split(s, "val")
        tr = tr[~tr["text_key"].isin(exclude_texts)]
        va = va[~va["text_key"].isin(exclude_texts)]
        rows.append(cap(tr, MINUTES, 1234 + i).assign(split="train"))
        rows.append(cap(va, VAL_MIN, 99 + i).assign(split="dev"))
    m = pd.concat(rows)[["spk", "parquet", "row", "path", "duration", "transcription", "text_key", "split"]]
    MAN.mkdir(parents=True, exist_ok=True)
    p = MAN / f"{name}.csv"
    m.to_csv(p, index=False)
    print(f"  manifest {name}: train {int((m.split == 'train').sum())} utts ({m[m.split == 'train'].duration.sum() / 60:.1f} min), "
          f"dev {int((m.split == 'dev').sum())}, excluded texts {len(exclude_texts)}", flush=True)
    return p


def train_stage1(name: str, base: str, man: Path, out: Path) -> Path:
    if (out / "meta.json").exists() and (out / "adapter_model.safetensors").exists():
        return out
    cmd = [sys.executable, str(ROOT / "scripts" / "asr_lora_train.py"), "--base", base, "--manifest", str(man), "--name", name,
           "--out-dir", str(out), "--rank", "16", "--dropout", "0.1", "--lr", "2e-4", "--epochs", "2", "--batch-size", "4",
           "--eval-every", "50", "--patience", "3", "--min-free-gb", "2.3", "--log-every", "10", "--wer-n", "2", "--max-minutes", "25"]
    cmd += ["--encoder-layers", "16"] if base == "turbo" else ["--encoder-layers", "12", "--init-adapter", "VAANI_HI_XL"]
    t0 = time.time()
    r = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "PYTHONIOENCODING": "utf-8"}, capture_output=True, text=True, encoding="utf-8")
    with (ROOT / "logs" / "torgo_stage1_train.log").open("a", encoding="utf-8") as f:
        f.write(f"=== {name} rc={r.returncode} {time.time() - t0:.0f}s\n{(r.stdout or '')[-800:]}\n{(r.stderr or '')[-800:]}\n")
    if r.returncode != 0 or not (out / "meta.json").exists():
        raise RuntimeError(f"stage-1 training failed: {name}")
    print(f"  trained {name} in {time.time() - t0:.0f}s", flush=True)
    return out


def personal_on_top(spk: str, init: Path) -> Path:
    """v2 personal recipe, seed 1234, continuing from the LOSO stage-1 adapter (compare: item 1 v2_s1234)."""
    out = tv.ADIR / spk / "stack_s1234"
    if (out / "meta.json").exists():
        return out
    cmd = [sys.executable, str(ROOT / "scripts" / "asr_lora_train.py"), "--speaker", spk, "--name", f"torgo_{spk}_stack_s1234",
           "--out-dir", str(out), "--seed", "1234", *tv.COMMON, "--augment", "--eval-every", "45", "--init-adapter", str(init)]
    r = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "PYTHONIOENCODING": "utf-8"}, capture_output=True, text=True, encoding="utf-8")
    with (ROOT / "logs" / "torgo_stage1_train.log").open("a", encoding="utf-8") as f:
        f.write(f"=== stack {spk} rc={r.returncode}\n{(r.stdout or '')[-800:]}\n{(r.stderr or '')[-800:]}\n")
    if r.returncode != 0:
        raise RuntimeError(f"stack training failed: {spk}")
    return out


def run_all() -> None:
    texts = set(pd.read_csv(ROOT / "eval" / "personal_sentences.csv", keep_default_na=False).iloc[:, 1].str.lower().str.strip())
    m = manifest(SPK, set(), "ALL")
    ov = set(pd.read_csv(m)["text_key"]) & texts
    print(f"  overlap TORGO prompts x Personalise sentences: {len(ov)}", flush=True)
    train_stage1("TORGO_DYS_EN_ALL", "turbo", m, A / "TORGO_DYS_EN_ALL")
    train_stage1("TORGO_DYS_HI_ALL", "indicwhisper-hi", m, A / "TORGO_DYS_HI_ALL")


def run_loso(speakers: list[str]) -> None:
    from concurrent.futures import ThreadPoolExecutor

    def one(s: str) -> None:
        excl = set(read_split(s, "test")["text_key"])
        m = manifest([x for x in SPK if x != s], excl, f"LOSO_{s}")
        s1 = train_stage1(f"TORGO_DYS_EN_LOSO_{s}", "turbo", m, S1 / f"LOSO_{s}")
        personal_on_top(s, s1)

    with ThreadPoolExecutor(2) as ex:
        for s, f in {s: ex.submit(one, s) for s in speakers}.items():
            try:
                f.result()
            except Exception as e:
                print(f"FAILED {s}: {e}", flush=True)
    # evaluation (decode rows cached in data/cv/torgo_v2/<spk>_<row>.json)
    import numpy as np  # noqa: F401

    from ankahi.asr import adapters

    res = {}
    sev = tv.severity()
    for s in speakers:
        if not (tv.ADIR / s / "stack_s1234" / "meta.json").exists():
            continue
        # the comparison row needs item 1's v2 seed-1234 adapter; without it the decoder would silently use the base
        # model, so wait for it (item 1 runs in parallel), up to 2 h
        t_wait = time.time()
        while not (tv.ADIR / s / "v2_s1234" / "adapter_model.safetensors").exists() and time.time() - t_wait < 7200:
            time.sleep(60)
        if not (tv.ADIR / s / "v2_s1234" / "adapter_model.safetensors").exists():
            print(f"skip {s}: item-1 v2_s1234 adapter missing", flush=True)
            continue
        # make the LOSO stage-1 adapter visible next to the speaker's adapters for decoding
        link = tv.ADIR / s / "stage1_loso"
        if not link.exists():
            import shutil

            shutil.copytree(S1 / f"LOSO_{s}", link)
        rows = {"base": tv.decode(s, "base")}
        for row, uid in (("stage1", "stage1_loso"), ("v2s", "v2_s1234"), ("stack", "stack_s1234")):
            rows[row] = decode_uid(s, row, uid)
        r = tv.stats({"base": rows["base"], "v1": rows["v2s"], "v2": rows["stack"]})
        z = tv.stats({"base": rows["base"], "v1": rows["base"], "v2": rows["stage1"]})
        res[s] = {"severity": sev[s], "n_utts": r["n_utts"], "base": r["base"], "stage1_zero_shot": z["v2"], "personal_v2_s1234": r["v1"],
                  "stack": r["v2"], "stack-personal": r["v2-v1"], "stage1-base": z["v2-base"]}
        print(s, sev[s], {k: res[s][k]["top1"]["wer"] for k in ("base", "stage1_zero_shot", "personal_v2_s1234", "stack")}, flush=True)
        (ROOT / "logs" / "torgo_stage1.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    write_md(res)
    del adapters


def decode_uid(spk: str, row: str, uid: str) -> list[dict]:
    """Like torgo_v2.decode, for an arbitrary adapter dir under data/adapters_torgo/<spk>/."""
    from asr_torgo_prep import load_audio

    from ankahi.asr import adapters, models, transcribe
    from ankahi.asr.metrics import normalize, score_all

    cf = tv.CACHE / f"{spk}_{row}.json"
    if cf.exists():
        return json.loads(cf.read_text(encoding="utf-8"))
    df = read_split(spk, "test").reset_index(drop=True)
    audio = load_audio(df)
    old = adapters.ADAPTER_DIR
    adapters.ADAPTER_DIR = tv.ADIR / spk
    out = []
    try:
        for a, ref, key in zip(audio, df["transcription"], df["text_key"]):
            res = transcribe(a, "en", user_id=uid, n_best=5, model="turbo")
            hyps = [h.text for h in res.hypotheses] or [""]
            n = max(1, len(normalize(ref, "en", "strict").split()))
            w = [score_all(ref, h, "en")["wer_strict"] for h in hyps]
            out.append({"text_key": key, "n": n, "e1": w[0] * n, "e3": min(w[:3]) * n, "hyp": hyps[0], "ref": ref})
    finally:
        adapters.ADAPTER_DIR = old
        models.unload()
    cf.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def write_md(res: dict) -> None:
    def p(x):
        return f"{100 * x:.1f}"

    def ci(d):
        return f"{100 * d['delta']:+.1f} [{100 * d['ci95'][0]:+.1f}, {100 * d['ci95'][1]:+.1f}]"

    order = {"mild": 0, "moderate": 1, "moderate-severe": 2, "severe": 3}
    L = ["# TORGO stage-1 \"impaired speech\" adapter, leave-one-speaker-out", "",
         "Generated by `eval/torgo_stage1.py`. For each held-out speaker, the stage-1 adapter is trained on the OTHER 7 "
         "speakers (5 min each), excluding every utterance of the held-out speaker's test prompts. Then the v2 personal "
         "recipe (augmentation, seed 1234, ~5 min of the speaker) is trained on top. Compared with the same personal "
         "recipe without stage-1 (item 1, seed 1234). Test prompts never seen in any stage. WER strict top-1.", "",
         "| speaker | severity | base | stage-1 only (unseen speaker) | personal v2 (1 seed) | **stage-1 + personal** | best-of-3 (stack) | Δ stack − personal [95 % CI] | Δ stage-1 − base [95 % CI] |",
         "|---|---|---|---|---|---|---|---|---|"]
    for s in sorted(res, key=lambda s: (order.get(res[s]["severity"], 9), s)):
        r = res[s]
        L.append(f"| {s} | {r['severity']} | {p(r['base']['top1']['wer'])} % | {p(r['stage1_zero_shot']['top1']['wer'])} % | "
                 f"{p(r['personal_v2_s1234']['top1']['wer'])} % | **{p(r['stack']['top1']['wer'])} %** | {p(r['stack']['best3']['wer'])} % | "
                 f"{ci(r['stack-personal']['top1'])} | {ci(r['stage1-base']['top1'])} |")
    (ROOT / "docs" / "torgo-stage1.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["all", "loso"])
    ap.add_argument("--speakers", nargs="*", default=SPK)
    a = ap.parse_args()
    run_all() if a.mode == "all" else run_loso(a.speakers)


if __name__ == "__main__":
    main()
