"""Official 5-fold cross-validation of personal ASR adapters on the user's Personalise takes.

    ANKAHI_CLOUD_RETRY=0 PYTHONIOENCODING=utf-8 py -3.11 -m uv run python -m eval.cv_personal                # config v1
    ... -m eval.cv_personal --config v1 --langs hi                 # one language
    ... -m eval.cv_personal --folds-only                           # just (re)write eval/cv_folds.json
    ... -m eval.cv_personal --report-only                          # recompute tables from cached per-clip metrics
    ... -m eval.cv_personal --config <candidate>                   # a v2 candidate (add a recipe to CONFIGS below)

Data: eval/personal_manifest.csv (one row per take; re-read on every run, so newly recorded takes are picked up)
joined with eval/personal_sentences.csv (category). Folds: 5 per language, SENTENCE-disjoint (every take of a
sentence lives in one fold), stratified by category, fixed seed, persisted in eval/cv_folds.json. Sentences that
already have a fold keep it forever; a new sentence is assigned deterministically to the least-filled fold, so a
later version is always scored on the SAME folds (the file hash changes only when sentences are added; the registry
stores the hash that a score was produced with).

Per fold: train on the other 4 folds with scripts/asr_lora_train.py (recipe flags = the v1 meta.json files; a
sentence-disjoint ~20 % carve-out of the TRAINING folds is the dev set for val-loss early stopping, like v1's
22 train + 5-6 dev), then score the held-out fold with the guarded production decoder (ankahi.asr.transcribe,
n_best=5): top-1 and best-of-5 (oracle per metric), strict / indic / translit WER and CER from
ankahi.asr.metrics.score_all. Every take is scored exactly once out-of-fold, so the 5 folds pool to all takes.
Paired bootstrap (10000 resamples, SENTENCES resampled as clusters, percentile 95 % CI) vs base.

Fold adapters: data/adapters_cv/<config>/<row>/fold<k>/ (gitignored, never live). Per-clip metric caches (no
transcripts): data/cv/. Output: logs/cv_personal.json (config v1; logs/cv_personal_<config>.json otherwise); for v1
also eval/model_registry.json (versions.v1.scores.cv5) and docs/asr-notes.md "5-fold CV (v1 baseline)".
Sarvam STT (hi reference column) uses only cached outputs unless --sarvam-calls N (<= 35) is passed explicitly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("ANKAHI_CLOUD_RETRY", "0")
os.environ["ANKAHI_ASR_FORCE_ADAPTERS"] = "1"  # score the fold adapters themselves, regardless of their tiny-dev flag

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MANIFEST = ROOT / "eval" / "personal_manifest.csv"
SENTENCES = ROOT / "eval" / "personal_sentences.csv"
FOLDS_FILE = ROOT / "eval" / "cv_folds.json"
REGISTRY_FILE = ROOT / "eval" / "model_registry.json"
NOTES = ROOT / "docs" / "asr-notes.md"
CV_DATA = ROOT / "data" / "cv"
CV_ADAPTERS = ROOT / "data" / "adapters_cv"
FROZEN = ROOT / "data" / "adapters_frozen" / "v1"

K = 5
SEED = 20261129
B = 10000
LANGS = ("hi", "en")
METRICS = ("wer_strict", "wer_indic", "wer_translit", "cer_strict", "cer_indic", "cer_translit")
KINDS = ("top1", "best3", "best5")
HEADLINE = ("wer_strict", "wer_translit", "cer_strict", "cer_translit")

# Recipes: row name -> language, base model registry key, train flags. v1 = exactly the frozen v1 meta.json files
# (DHRUV_HI: lr 2e-4 from base; DHRUV_HI_VAANI: init from frozen VAANI_HI, lr 1e-4; DHRUV_EN: turbo layers 0-15).
_COMMON = dict(rank=16, dropout=0.1, epochs=8, batch_size=4, eval_every=6, patience=3, seed=1234)
CONFIGS: dict[str, dict] = {
    "v1": {
        "description": "frozen v1 recipe: lower-encoder LoRA r16 (hi layers 0-11, en layers 0-15), decoder frozen, 8 epochs, light SpecAugment",
        "rows": {
            "hi_personal": dict(lang="hi", base="indicwhisper-hi", **_COMMON, encoder_layers=12, lr=2e-4, init=None),
            "hi_vaani_personal": dict(lang="hi", base="indicwhisper-hi", **_COMMON, encoder_layers=12, lr=1e-4,
                                      init=str(FROZEN / "VAANI_HI")),
            "en_personal": dict(lang="en", base="turbo", **_COMMON, encoder_layers=16, lr=2e-4, init=None),
        },
    },
    # v2 candidates reuse the same folds automatically; `reuse` points a row at another config's cached fold adapters/decodes.
    "v2_xl": {
        "description": "v1 hi recipe, but the personal LoRA is initialised from VAANI_HI_XL (18 h Vaani, 50 % code-mixed) instead of VAANI_HI",
        "rows": {
            "hi_vaani_personal": dict(lang="hi", base="indicwhisper-hi", **_COMMON, encoder_layers=12, lr=1e-4,
                                      init=str(FROZEN / "VAANI_HI"), reuse="v1"),
            "hi_xl_personal": dict(lang="hi", base="indicwhisper-hi", **_COMMON, encoder_layers=12, lr=1e-4,
                                   init=str(ROOT / "data" / "adapters" / "VAANI_HI_XL")),
        },
    },
}
BASE_FOR_LANG = {"hi": "indicwhisper-hi", "en": "turbo"}
HI_BASES = ("indicwhisper-hi", "large-v3", "turbo")


# ------------------------------------------------------------------ data + folds

def _h(*parts) -> str:
    return hashlib.sha1(":".join(str(p) for p in parts).encode()).hexdigest()


TAKES_ONLY: set[str] | None = None  # cv_sweep.py freezes the take list during a sweep so every config sees the same takes


def load_takes() -> pd.DataFrame:
    m = pd.read_csv(MANIFEST, keep_default_na=False)
    s = pd.read_csv(SENTENCES, keep_default_na=False)[["id", "category"]].rename(columns={"id": "sentence_id"})
    d = m.merge(s, on="sentence_id", how="left")
    d["category"] = d["category"].replace("", np.nan).fillna("other")
    d = d[d["lang"].isin(LANGS)].copy()
    if TAKES_ONLY is not None:
        d = d[d["path"].isin(TAKES_ONLY)].copy()
    ok = [(ROOT / p).exists() for p in d["path"]]
    if not all(ok):
        print(f"WARNING: {len(ok) - sum(ok)} takes without a wav file are skipped", file=sys.stderr)
    return d[ok].sort_values(["lang", "path"]).reset_index(drop=True)


def assign_folds(items: list[tuple[str, str, int]], k: int = K, seed: int = SEED, existing: dict | None = None) -> dict[str, int]:
    """Sentence -> fold. items = (sentence_id, category, n_takes). Existing assignments are kept; new sentences are
    placed (category order, then seeded hash order, independent of input order) into the fold with the fewest
    sentences of that category, ties broken by fewest takes, then by a seeded fold permutation."""
    fold = {s: f for s, f in (existing or {}).items()}
    cat_n: dict[tuple[str, int], int] = {}
    take_n = [0] * k
    info = {s: (c, n) for s, c, n in items}
    for s, f in fold.items():
        if s in info:
            cat_n[(info[s][0], f)] = cat_n.get((info[s][0], f), 0) + 1
            take_n[f] += info[s][1]
    new = sorted((s for s in info if s not in fold), key=lambda s: (info[s][0], _h(seed, s)))
    perm = sorted(range(k), key=lambda f: _h(seed, "fold", f))
    for s in new:
        c, n = info[s]
        f = min(range(k), key=lambda f: (cat_n.get((c, f), 0), take_n[f], perm.index(f)))
        fold[s] = f
        cat_n[(c, f)] = cat_n.get((c, f), 0) + 1
        take_n[f] += n
    return {s: fold[s] for s in sorted(info) if s in fold}


def folds_hash(folds: dict) -> str:
    return hashlib.sha256(json.dumps(folds["langs"], sort_keys=True).encode()).hexdigest()


def ensure_folds(takes: pd.DataFrame, path: Path = FOLDS_FILE) -> dict:
    cur = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"k": K, "seed": SEED, "langs": {}}
    cur.setdefault("langs", {})
    changed = False
    for lang in LANGS:
        t = takes[takes["lang"] == lang]
        items = [(sid, g["category"].iloc[0], len(g)) for sid, g in t.groupby("sentence_id")]
        new = assign_folds(items, cur["k"], cur["seed"], existing=cur["langs"].get(lang))
        if new != cur["langs"].get(lang):
            cur["langs"][lang] = new
            changed = True
    cur["note"] = ("Sentence-disjoint, category-stratified 5 folds per language (sentence_id -> fold). Existing sentences "
                   "never change fold; new sentences are appended deterministically. Do not edit by hand.")
    cur["sha256"] = folds_hash(cur)
    if changed or not path.exists():
        path.write_text(json.dumps(cur, indent=1, ensure_ascii=False, sort_keys=False) + "\n", encoding="utf-8")
    return cur


def split_train_dev(train: pd.DataFrame, fold: int, seed: int = SEED, every: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sentence-disjoint dev carve-out (~1/every of the training sentences, spread over categories)."""
    sents = sorted({(r.category, r.sentence_id) for r in train.itertuples()}, key=lambda x: (x[0], _h(seed, "dev", x[1])))
    dev = {sid for i, (_, sid) in enumerate(sents) if i % every == fold % every}
    isdev = train["sentence_id"].isin(dev)
    return train[~isdev], train[isdev]


# ------------------------------------------------------------------ metrics

def _lens(ref: str, lang: str) -> dict[str, int]:
    from ankahi.asr import hinglish
    from ankahi.asr.metrics import normalize

    out = {}
    for lv in ("strict", "indic"):
        r = normalize(ref, lang, lv)
        out[f"wer_{lv}"], out[f"cer_{lv}"] = len(r.split()), len(r)
    keys = hinglish._keys(ref, lang)
    out["wer_translit"], out["cer_translit"] = len(keys), len(" ".join(keys))
    return out


def clip_metrics(ref: str, hyps: list[str], lang: str) -> dict:
    from ankahi.asr.metrics import score_all

    hyps = hyps or [""]
    sc = [score_all(ref, h, lang) for h in hyps]
    return {
        "lens": _lens(ref, lang),
        "top1": {m: round(sc[0][m], 6) for m in METRICS},
        "best3": {m: round(min(s[m] for s in sc[:3]), 6) for m in METRICS},
        "best5": {m: round(min(s[m] for s in sc), 6) for m in METRICS},
        "n_hyps": len(hyps), "empty": not (hyps[0] or "").strip(),
    }


def _arrays(recs: list[dict], sids: list[str]):
    """Per-sentence summed errors / ref lengths: E[kind][s, m], L[s, m] (kind top1/best5)."""
    uniq = sorted(set(sids))
    pos = {s: i for i, s in enumerate(uniq)}
    E = {k: np.zeros((len(uniq), len(METRICS))) for k in KINDS}
    L = np.zeros((len(uniq), len(METRICS)))
    for r, s in zip(recs, sids):
        for j, m in enumerate(METRICS):
            n = r["lens"][m]
            L[pos[s], j] += n
            for k in E:
                E[k][pos[s], j] += r[k][m] * n
    return E, L


def _rate(E, L, idx=None):
    if idx is None:
        return E.sum(0) / np.maximum(L.sum(0), 1)
    return E[idx].sum(1) / np.maximum(L[idx].sum(1), 1)


def summarize_rows(rows: dict[str, tuple[list[dict], list[str]]], pairs: list[tuple[str, str]], seed: int = 0) -> dict:
    """rows: name -> (clip metric records, sentence ids), all aligned to the same takes for paired comparisons."""
    out: dict = {"rows": {}, "paired": {}}
    arr = {n: _arrays(r, s) for n, (r, s) in rows.items()}
    rng = np.random.default_rng(seed)
    n_s = max((a[1].shape[0] for a in arr.values()), default=0)
    boots = rng.integers(0, max(n_s, 1), (B, max(n_s, 1)))
    for n, (recs, sids) in rows.items():
        E, L = arr[n]
        bidx = boots[:, : E["top1"].shape[0]] if E["top1"].shape[0] == n_s else rng.integers(0, E["top1"].shape[0], (B, E["top1"].shape[0]))
        d = {"n_takes": len(recs), "n_sentences": int(L.shape[0]), "n_empty_top1": int(sum(r["empty"] for r in recs))}
        for kind in KINDS:
            rate = _rate(E[kind], L)
            d[kind] = {m: round(float(rate[j]), 4) for j, m in enumerate(METRICS)}
        bt = _rate(E["top1"], L, bidx)
        d["top1_ci95"] = {m: [round(float(np.percentile(bt[:, j], 2.5)), 4), round(float(np.percentile(bt[:, j], 97.5)), 4)]
                          for j, m in enumerate(METRICS)}
        out["rows"][n] = d
    for a, b in pairs:
        if a not in rows or b not in rows:
            continue
        (ra, sa), (rb, sb) = rows[a], rows[b]
        if len(ra) != len(rb) or sa != sb:
            continue  # not the same takes
        Ea, La = arr[a]
        Eb, Lb = arr[b]
        ns = La.shape[0]
        bidx = boots if ns == n_s else rng.integers(0, ns, (B, ns))
        res: dict = {"n_takes": len(ra)}
        for kind in KINDS:
            delta = _rate(Ea[kind], La) - _rate(Eb[kind], Lb)
            bd = _rate(Ea[kind], La, bidx) - _rate(Eb[kind], Lb, bidx)
            res[kind] = {
                "delta": {m: round(float(delta[j]), 4) for j, m in enumerate(METRICS)},
                "ci95": {m: [round(float(np.percentile(bd[:, j], 2.5)), 4), round(float(np.percentile(bd[:, j], 97.5)), 4)]
                         for j, m in enumerate(METRICS)},
            }
        res["ci_excludes_zero_best3"] = {m: not (res["best3"]["ci95"][m][0] <= 0 <= res["best3"]["ci95"][m][1]) for m in HEADLINE}
        res["ci_excludes_zero_top1"] = {m: not (res["top1"]["ci95"][m][0] <= 0 <= res["top1"]["ci95"][m][1]) for m in HEADLINE}
        bws = {}
        for m in ("wer_strict", "wer_translit", "cer_strict", "cer_translit"):
            xa = np.array([r["top1"][m] for r in ra])
            xb = np.array([r["top1"][m] for r in rb])
            bws[m] = [int((xa < xb - 1e-9).sum()), int((xa > xb + 1e-9).sum()), int((abs(xa - xb) <= 1e-9).sum())]
        res["clips_better_worse_same"] = bws
        out["paired"][f"{a} - {b}"] = res
    return out


# ------------------------------------------------------------------ decoding

def load_audio(path: str) -> np.ndarray:
    import soundfile as sf

    a, sr = sf.read(ROOT / path, dtype="float32")
    if a.ndim > 1:
        a = a.mean(1)
    if sr != 16000:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(sr, 16000)
        a = resample_poly(a, 16000 // g, sr // g).astype("float32")
    return np.ascontiguousarray(a, dtype=np.float32)


def _refh(ref: str) -> str:
    return hashlib.sha1(ref.encode()).hexdigest()[:10]


def _load_cache(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _save_cache(p: Path, d: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d), encoding="utf-8")


def decode_clips(rows: pd.DataFrame, lang: str, model_key: str, user_for_row=None, sig_for_row=None, cache_file: Path | None = None,
                 tag: str = "") -> dict[str, dict]:
    """Guarded decode of takes -> {path: clip metrics}; cached by (path, reference hash, signature)."""
    from ankahi.asr import transcribe

    cache = _load_cache(cache_file) if cache_file else {}
    todo = 0
    t0 = time.time()
    for r in rows.itertuples():
        sig = f"{_refh(r.reference)}:{sig_for_row(r) if sig_for_row else ''}"
        c = cache.get(r.path)
        if c and c.get("sig") == sig and "best3" in c:
            continue
        res = transcribe(load_audio(r.path), lang, user_id=user_for_row(r) if user_for_row else None, n_best=5, model=model_key)
        m = clip_metrics(r.reference, [h.text for h in res.hypotheses], lang)
        m["sig"], m["reliable"] = sig, bool(res.reliable)
        cache[r.path] = m
        todo += 1
    if cache_file:
        _save_cache(cache_file, cache)
    print(f"  decode {tag or model_key}: {todo} new / {len(rows)} takes, {time.time() - t0:.0f}s", flush=True)
    return {r.path: cache[r.path] for r in rows.itertuples()}


def decode_base(rows, lang, model_key) -> dict[str, dict]:
    """Base model (guard on). large-v3 does not fit next to the shared training job -> CPU when < 5 GB free."""
    import torch

    from ankahi import config
    from ankahi.asr import models

    cpu = False
    if model_key == "large-v3" and torch.cuda.is_available() and torch.cuda.mem_get_info()[0] / 2**30 < 5.0:
        cpu = True
    old = config.DEVICE
    try:
        if cpu:
            models.unload()
            config.DEVICE = "cpu"
            print("  large-v3: GPU shared (<5 GB free), decoding on CPU fp32", flush=True)
        try:
            return decode_clips(rows, lang, model_key, cache_file=CV_DATA / "base" / f"{model_key}_{lang}.json", tag=model_key)
        except torch.cuda.OutOfMemoryError:
            models.unload()
            config.DEVICE = "cpu"
            print("  CUDA OOM: retrying on CPU fp32", flush=True)
            return decode_clips(rows, lang, model_key, cache_file=CV_DATA / "base" / f"{model_key}_{lang}.json", tag=model_key)
    finally:
        config.DEVICE = old
        models.unload()


# ------------------------------------------------------------------ training

def _sig(spec: dict, train: pd.DataFrame, dev: pd.DataFrame) -> str:
    spec = {k: v for k, v in spec.items() if k != "reuse"}
    return hashlib.sha256(json.dumps([spec, sorted(train["path"]), sorted(dev["path"]), sorted(train["reference"]),
                                      sorted(dev["reference"])], sort_keys=True).encode()).hexdigest()[:16]


def train_fold(config_name: str, row: str, spec: dict, fold: int, train: pd.DataFrame, dev: pd.DataFrame, redo: bool) -> dict:
    out = CV_ADAPTERS / spec.get("reuse", config_name) / row / f"fold{fold}"
    sig = _sig(spec, train, dev)
    sigf = out / "cv_sig.txt"
    if not redo and sigf.exists() and sigf.read_text().strip() == sig and (out / "meta.json").exists():
        print(f"  [{row} fold{fold}] cached adapter", flush=True)
        return json.loads((out / "meta.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    if spec.get("average_of"):
        from eval.lora_avg import average_adapters

        srcs = [CV_ADAPTERS / c / r / f"fold{fold}" for c, r in spec["average_of"]]
        meta = average_adapters(srcs, out)
        sigf.write_text(sig)
        print(f"  [{row} fold{fold}] averaged {len(srcs)} adapters (exact mean of LoRA deltas, rank {meta['rank']})", flush=True)
        return meta
    mdir = CV_ADAPTERS / "_manifests"
    mdir.mkdir(parents=True, exist_ok=True)
    mf = mdir / f"{config_name}_{row}_fold{fold}.csv"
    pd.concat([train.assign(split="train"), dev.assign(split="dev")])[["path", "reference", "split", "sentence_id"]].rename(
        columns={"reference": "transcript"}).to_csv(mf, index=False)
    cmd = [sys.executable, str(ROOT / "scripts" / "asr_lora_train.py"), "--base", spec["base"], "--manifest", str(mf),
           "--name", f"cv_{config_name}_{row}_f{fold}", "--out-dir", str(out), "--encoder-layers", str(spec["encoder_layers"]),
           "--rank", str(spec["rank"]), "--dropout", str(spec["dropout"]), "--lr", str(spec["lr"]), "--epochs", str(spec["epochs"]),
           "--batch-size", str(spec["batch_size"]), "--eval-every", str(spec["eval_every"]), "--patience", str(spec["patience"]),
           "--seed", str(spec["seed"]), "--wer-n", "2", "--max-minutes", "30", "--min-free-gb", "2.3", "--log-every", "6"]
    if spec.get("init"):
        cmd += ["--init-adapter", spec["init"]]
    if spec.get("augment"):
        cmd += ["--augment"]
    t0 = time.time()
    r = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "PYTHONIOENCODING": "utf-8"}, capture_output=True, text=True, encoding="utf-8")
    (ROOT / "logs").mkdir(exist_ok=True)
    with (ROOT / "logs" / "cv_train.log").open("a", encoding="utf-8") as f:
        f.write(f"=== {config_name} {row} fold{fold} rc={r.returncode}\n{(r.stdout or '')[-1500:]}\n{(r.stderr or '')[-1500:]}\n")
    if r.returncode != 0 or not (out / "meta.json").exists():
        raise RuntimeError(f"training failed for {row} fold{fold} (see logs/cv_train.log)")
    sigf.write_text(sig)
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    print(f"  [{row} fold{fold}] trained: n_train {meta['n_train']} n_dev {meta['n_val']} steps {meta['steps']} "
          f"stop={meta['stop']} peak {meta['peak_vram_gb']} GB, {time.time() - t0:.0f}s", flush=True)
    return meta


# ------------------------------------------------------------------ Sarvam reference (hi, informal)

def sarvam_hi(rows: pd.DataFrame, calls: int) -> dict[str, dict] | None:
    """Top-1 Sarvam STT per take from cached outputs; new API calls only if --sarvam-calls > 0."""
    cache_f = CV_DATA / "sarvam_hi.jsonl"
    cache: dict[str, str] = {}
    for f in [cache_f, *sorted((ROOT / "logs").glob("*sarvam*.jsonl"))]:
        if not f.exists():
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                j = json.loads(line)
            except json.JSONDecodeError:
                continue
            if j.get("path", "").startswith("data/personal/") and j.get("text") is not None and not j.get("error"):
                cache.setdefault(j["path"], j["text"])
    missing = [r for r in rows.itertuples() if r.path not in cache]
    if missing and calls > 0:
        from ankahi import config
        from ankahi.api.audio import to_wav_bytes
        from ankahi.fallback import sarvam

        if not config.SARVAM_API_KEY:
            print("  sarvam: no key", flush=True)
        else:
            CV_DATA.mkdir(parents=True, exist_ok=True)
            for r in missing[: min(calls, 35)]:
                try:
                    txt = sarvam.stt(to_wav_bytes(load_audio(r.path)), "hi", config.SARVAM_API_KEY)
                except Exception as e:  # noqa: BLE001
                    print(f"  sarvam call failed: {type(e).__name__}", flush=True)
                    continue
                cache[r.path] = txt
                with cache_f.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"path": r.path, "lang": "hi", "text": txt, "error": None}, ensure_ascii=False) + "\n")
    got = {r.path: cache[r.path] for r in rows.itertuples() if r.path in cache}
    if len(got) < len(rows):
        print(f"  sarvam: {len(got)}/{len(rows)} takes have cached outputs -> column omitted", flush=True)
        return None
    return {r.path: clip_metrics(r.reference, [got[r.path]], "hi") for r in rows.itertuples()}


# ------------------------------------------------------------------ main flow

def run(args) -> dict:
    t_start = time.time()
    cfg = CONFIGS[args.config]
    takes = load_takes()
    folds = ensure_folds(takes)
    fh = folds["sha256"]
    langs = [l for l in args.langs.split(",") if l]
    out: dict = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "config": args.config, "description": cfg["description"],
        "folds_file": "eval/cv_folds.json", "folds_sha256": fh, "k": folds["k"], "seed": folds["seed"],
        "decoder": "ankahi.asr.transcribe (guarded: VAD trim, hallucination rules), n_best=5; adapters forced on (scored regardless of tiny-dev flag)",
        "metrics": {
            "wer_strict": "ankahi.asr.metrics.normalize strict (NFC, lower, punctuation out, Hindi nukta stripped)",
            "wer_indic": "indic-nlp normaliser + strict",
            "wer_translit": "transliteration-aware: tokens mapped to a phonetic key so Devanagari/Latin spellings of the same word match (Hinglish)",
            "cer_*": "same normalisations, characters",
            "top1": "first guarded hypothesis", "best5": "oracle: per clip, hypothesis with the lowest error for that metric",
            "pooling": "corpus rate = summed errors / summed reference length over all out-of-fold takes",
            "ci": f"paired bootstrap, {B} resamples of SENTENCES (clusters), percentile 95 %, delta = row minus base (negative = better)"},
        "langs": {},
    }
    # fold bookkeeping
    for lang in langs:
        t = takes[takes["lang"] == lang].copy()
        t["fold"] = [folds["langs"][lang][s] for s in t["sentence_id"]]
        out["langs"][lang] = {
            "n_takes": len(t), "n_sentences": int(t["sentence_id"].nunique()),
            "fold_sentences": [int(t[t.fold == k]["sentence_id"].nunique()) for k in range(folds["k"])],
            "fold_takes": [int((t.fold == k).sum()) for k in range(folds["k"])],
            "categories": {c: int(n) for c, n in t.groupby("category")["sentence_id"].nunique().items()},
        }
        takes.loc[t.index, "fold"] = t["fold"]
    print({l: (v["n_takes"], v["fold_takes"]) for l, v in out["langs"].items()}, flush=True)
    if args.folds_only:
        return out

    # 1) train all folds (subprocess; nothing is on the GPU in this process yet)
    metas: dict = {}
    if not args.report_only:
        for row, spec in cfg["rows"].items():
            if spec["lang"] not in langs:
                continue
            t = takes[takes["lang"] == spec["lang"]]
            for k in range(folds["k"]):
                tr, dv = split_train_dev(t[t["fold"] != k], k)
                metas[f"{row}/fold{k}"] = train_fold(args.config, row, spec, k, tr, dv, args.retrain)

    # 2) out-of-fold scoring
    from ankahi.asr import adapters, models

    recs: dict[str, dict] = {}
    for lang in langs:
        t = takes[takes["lang"] == lang].reset_index(drop=True)
        sids = list(t["sentence_id"])
        base_key = BASE_FOR_LANG[lang]
        rows_lang: dict[str, tuple[list[dict], list[str]]] = {}
        if not args.report_only:
            models.unload()
        b = decode_base(t, lang, base_key) if not args.report_only else _load_cache(CV_DATA / "base" / f"{base_key}_{lang}.json")
        rows_lang["base"] = ([b[p] for p in t["path"]], sids)
        for row, spec in cfg["rows"].items():
            if spec["lang"] != lang:
                continue
            cf = CV_DATA / spec.get("reuse", args.config) / f"{row}.json"
            if not args.report_only:
                models.unload()
                old_dir = adapters.ADAPTER_DIR
                adapters.ADAPTER_DIR = CV_ADAPTERS / spec.get("reuse", args.config) / row
                try:
                    d = decode_clips(t, lang, base_key, user_for_row=lambda r: f"fold{int(r.fold)}",
                                     sig_for_row=lambda r: _sig(spec, *split_train_dev(t[t["fold"] != r.fold], int(r.fold))),
                                     cache_file=cf, tag=row)
                finally:
                    adapters.ADAPTER_DIR = old_dir
                    models.unload()
            else:
                d = _load_cache(cf)
            rows_lang[row] = ([d[p] for p in t["path"]], sids)
        pairs = [(r, "base") for r in rows_lang if r != "base"]
        if "hi_personal" in rows_lang and "hi_vaani_personal" in rows_lang:
            pairs.append(("hi_vaani_personal", "hi_personal"))
        if "hi_xl_personal" in rows_lang and "hi_vaani_personal" in rows_lang:
            pairs.append(("hi_xl_personal", "hi_vaani_personal"))
        pairs += [(x, y) for x, y in cfg.get("pairs", []) if x in rows_lang and y in rows_lang]
        summ = summarize_rows(rows_lang, pairs)
        out["langs"][lang].update(summ)
        out["langs"][lang]["adapter_runs"] = {
            k: {x: m.get(x) for x in ("n_train", "n_val", "steps", "stop", "peak_vram_gb", "wall_s", "best_val_loss", "init_val_loss")}
            for k, m in metas.items() if k.startswith(tuple(r for r, s in cfg["rows"].items() if s["lang"] == lang))
        }
        recs[lang] = rows_lang
    # 3) Hindi step 2: base comparison on ALL Hindi takes
    if args.base_compare and "hi" in langs:
        t = takes[takes["lang"] == "hi"].reset_index(drop=True)
        sids = list(t["sentence_id"])
        rows_b: dict[str, tuple[list[dict], list[str]]] = {}
        for key in HI_BASES:
            d = decode_base(t, "hi", key) if not args.report_only else _load_cache(CV_DATA / "base" / f"{key}_hi.json")
            rows_b[key] = ([d[p] for p in t["path"]], sids)
        sv = sarvam_hi(t, args.sarvam_calls)
        if sv:
            rows_b["sarvam-saaras:v4 (reference only)"] = ([sv[p] for p in t["path"]], sids)
        sm = summarize_rows(rows_b, [(k, "indicwhisper-hi") for k in rows_b if k != "indicwhisper-hi"])
        open_rows = {k: v for k, v in sm["rows"].items() if "sarvam" not in k}
        score = lambda v: v["top1"]["wer_translit"] + v["top1"]["wer_strict"]  # noqa: E731
        best = min(open_rows, key=lambda k: score(open_rows[k]))
        sm["recommended_open_hi_base"] = best
        sm["recommendation_rule"] = "lowest mean of top-1 strict and translit WER among OPEN models on all Hindi takes (n_takes in rows); differences within the CI are ties, then prefer the smaller model (cheaper to adapt)"
        sm["n_takes"] = len(t)
        out["hi_base_comparison"] = sm
    out["runtime_min"] = round((time.time() - t_start) / 60, 1)
    return out


# ------------------------------------------------------------------ reporting

def _fmt(v, ci=None) -> str:
    return f"{100 * v:.1f}" + (f" [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]" if ci else "")


def notes_section(out: dict) -> str:
    L = ["## 5-fold CV (v1 baseline)", "",
         f"`eval/cv_personal.py --config {out['config']}`, run {out['created']}. Folds `eval/cv_folds.json` (sha256 `{out['folds_sha256'][:16]}`): "
         f"{out['k']} per language, split by sentence, stratified by category, seed {out['seed']}. Each fold adapter is trained on the other 4 folds "
         "(a sentence-disjoint ~20 % carve-out of those is the early-stopping dev set), scored once on its held-out fold with the guarded decoder "
         "(n-best 5); the 5 folds pool to every take. Numbers are WER/CER in % (lower is better); [..] is the paired-bootstrap 95 % CI of the "
         "difference to base in points (sentences resampled, 10000 resamples; negative = better). These are the user's simulated mumbled takes "
         "(single speaker), so the sample is small and CIs are wide.", ""]
    for lang, d in out["langs"].items():
        L += [f"### {lang}: {d['n_takes']} takes, {d['n_sentences']} sentences; per-fold takes {d['fold_takes']}", "",
              "| row | WER strict | WER translit | CER strict | CER translit | best-of-5 WER strict | best-of-5 WER translit | better/worse/same (WER strict) |",
              "|---|---|---|---|---|---|---|---|"]
        for name, r in d["rows"].items():
            p = d["paired"].get(f"{name} - base")
            def c(m, kind="top1", r=r, p=p):
                return _fmt(r[kind][m], p[kind]["ci95"][m] if p else None)
            bws = "/".join(map(str, p["clips_better_worse_same"]["wer_strict"])) if p else "-"
            L.append(f"| {name} | {c('wer_strict')} | {c('wer_translit')} | {c('cer_strict')} | {c('cer_translit')} | "
                     f"{c('wer_strict', 'best5')} | {c('wer_translit', 'best5')} | {bws} |")
        pv = d["paired"].get("hi_vaani_personal - hi_personal")
        if pv:
            L += ["", f"hi_vaani_personal vs hi_personal: dWER strict {_fmt(pv['top1']['delta']['wer_strict'], pv['top1']['ci95']['wer_strict'])}, "
                      f"translit {_fmt(pv['top1']['delta']['wer_translit'], pv['top1']['ci95']['wer_translit'])}."]
        L.append("")
    hb = out.get("hi_base_comparison")
    if hb:
        L += [f"### Hindi base comparison (no training; all {hb['n_takes']} Hindi takes, guard on, top-1 / best-of-5)", "",
              "| base | WER strict | WER indic | WER translit | CER strict | CER translit | best-of-5 WER translit |", "|---|---|---|---|---|---|---|"]
        for name, r in hb["rows"].items():
            p = hb["paired"].get(f"{name} - indicwhisper-hi")
            L.append(f"| {name} | {_fmt(r['top1']['wer_strict'], p['top1']['ci95']['wer_strict'] if p else None)} | {_fmt(r['top1']['wer_indic'])} | "
                     f"{_fmt(r['top1']['wer_translit'], p['top1']['ci95']['wer_translit'] if p else None)} | {_fmt(r['top1']['cer_strict'])} | "
                     f"{_fmt(r['top1']['cer_translit'])} | {_fmt(r['best5']['wer_translit'])} |")
        L += ["", f"Recommended OPEN Hindi base to adapt: **{hb['recommended_open_hi_base']}**. Rule: {hb['recommendation_rule']}. "
              "CIs are vs indicwhisper-hi. The Sarvam row (if present) is an informal reference only (third-party cloud STT; the user's audio "
              "left the machine only for cached/explicitly allowed calls, ToS caveat) and was never used to select or train our models.", ""]
    L += [f"Runtime {out.get('runtime_min')} min on the shared RTX 4070 Ti Super (training job running alongside; large-v3 on CPU when < 5 GB free). "
          "Fold adapters: `data/adapters_cv/<config>/<row>/fold<k>/` (gitignored). Per-clip caches (no transcripts): `data/cv/`.", ""]
    return "\n".join(L)


def write_notes(text: str) -> None:
    s = NOTES.read_text(encoding="utf-8") if NOTES.exists() else ""
    pat = re.compile(r"\n## 5-fold CV \(v1 baseline\).*?(?=\n## |\Z)", re.S)
    s = pat.sub("", s).rstrip() + "\n\n" + text.rstrip() + "\n"
    NOTES.write_text(s, encoding="utf-8")


def write_registry(out: dict) -> None:
    reg = json.loads(REGISTRY_FILE.read_text(encoding="utf-8"))
    cv = {"note": "5-fold CV over the user's Personalise takes (eval/cv_personal.py --config v1); v1-recipe adapters retrained per fold, "
                  "scored out-of-fold with the guarded decoder. Candidates must beat these on the SAME folds file.",
          "folds_file": "eval/cv_folds.json", "folds_sha256": out["folds_sha256"], "created": out["created"], "metrics": out["metrics"]}
    live_row = {"hi": "hi_vaani_personal", "en": "en_personal"}
    for lang, d in out["langs"].items():
        entry = {"n_takes": d["n_takes"], "n_sentences": d["n_sentences"], "fold_takes": d["fold_takes"], "live_row": live_row[lang], "rows": {}}
        for name, r in d["rows"].items():
            p = d["paired"].get(f"{name} - base")
            entry["rows"][name] = {
                "top1": {m: r["top1"][m] for m in METRICS}, "top1_ci95_abs": {m: r["top1_ci95"][m] for m in HEADLINE},
                "best5": {m: r["best5"][m] for m in METRICS},
                **({"delta_vs_base_top1": p["top1"]["delta"], "delta_vs_base_ci95": {m: p["top1"]["ci95"][m] for m in HEADLINE},
                    "clips_better_worse_same_wer_strict": p["clips_better_worse_same"]["wer_strict"],
                    "clips_better_worse_same_wer_translit": p["clips_better_worse_same"]["wer_translit"]} if p else {}),
            }
        cv[lang] = entry
    if "hi_base_comparison" in out:
        cv["hi_base_recommendation"] = out["hi_base_comparison"]["recommended_open_hi_base"]
    reg["versions"]["v1"]["scores"]["cv5"] = cv
    REGISTRY_FILE.write_text(json.dumps(reg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default="v1", choices=sorted(CONFIGS))
    ap.add_argument("--langs", default="hi,en")
    ap.add_argument("--folds-only", action="store_true")
    ap.add_argument("--report-only", action="store_true", help="no training/decoding: rebuild tables from caches")
    ap.add_argument("--retrain", action="store_true", help="ignore cached fold adapters")
    ap.add_argument("--no-base-compare", dest="base_compare", action="store_false")
    ap.add_argument("--sarvam-calls", type=int, default=0, help="allow up to N (<=35) Sarvam STT calls on the user's Hindi takes (default 0: cached only)")
    ap.add_argument("--no-write", action="store_true", help="do not touch registry / notes (v1 only writes them by default)")
    args = ap.parse_args()
    out = run(args)
    if args.folds_only:
        print(json.dumps(out["langs"], indent=1))
        return
    (ROOT / "logs").mkdir(exist_ok=True)
    lf = ROOT / "logs" / ("cv_personal.json" if args.config == "v1" else f"cv_personal_{args.config}.json")
    lf.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", lf.relative_to(ROOT))
    if args.config == "v1" and not args.no_write and set(args.langs.split(",")) >= set(LANGS):
        write_registry(out)
        write_notes(notes_section(out))
        print("updated eval/model_registry.json and docs/asr-notes.md")
    for lang, d in out["langs"].items():
        for name, r in d["rows"].items():
            print(lang, name, {m: r["top1"][m] for m in HEADLINE})
    if "hi_base_comparison" in out:
        print("hi base ->", out["hi_base_comparison"]["recommended_open_hi_base"],
              {k: (v["top1"]["wer_strict"], v["top1"]["wer_translit"]) for k, v in out["hi_base_comparison"]["rows"].items()})
    print("runtime_min", out["runtime_min"])


if __name__ == "__main__":
    main()
