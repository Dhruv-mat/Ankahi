"""Independent M5 (TORGO LoRA) audit -> logs/torgo_audit.json.

    py -3.11 -m uv run python -m eval.torgo_audit            # leakage + decode (cached) + analysis
    py -3.11 -m uv run python -m eval.torgo_audit --no-decode  # reuse logs/torgo_audit_hyps.json

Decoding goes through the PUBLIC API, ``ankahi.asr.transcribe(audio, "en", user_id=...)``;
top-1 = hypotheses[0]. Base = ``user_id=None``. Both use identical settings (default
num_beams = max(8, 2*n_best) = 10, n_best=5) and the repetition/length guard of commit ea50ccf
(duration-aware cap max_new_tokens = min(444, ceil(1.5 * 3.9 tok/s * seconds) + 16) for en, plus
collapse of any 1..8-word phrase repeated more than 3 times; no repetition penalty, no in-beam
n-gram block). Pre-guard decodes (max_new_tokens = 444, no guard) are archived in
logs/pre_guard/torgo_audit_hyps.json. We assert that ``adapter_id`` equals the requested adapter for LoRA rows and
is None for base rows.

Text normalisation (fixed): ankahi.asr.metrics.normalize(text, "en") = NFC, lowercase,
apostrophes removed, punctuation -> space, whitespace collapsed. Corpus WER/CER =
total edits / total reference words (chars) over the bucket (jiwer).

Buckets per test utterance (prompt = normalised text):
  seen    prompt appears in the speaker's TRAIN or VAL rows
  unseen  prompt never appears in TRAIN/VAL  (headline: the only generalisation number)
    unseen_single / unseen_multi  one-word vs >=2-word prompts
    unseen_vocab_seen / unseen_oov  every prompt word occurs in some TRAIN/VAL prompt vs not
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import jiwer
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from ankahi.asr.metrics import normalize  # noqa: E402

SPLITS = ROOT / "data" / "torgo" / "splits"
TORGO_DATA = ROOT / "data" / "torgo" / "data"
LOGS = ROOT / "logs"
HYPS = LOGS / "torgo_audit_hyps.json"
OUT = LOGS / "torgo_audit.json"
# (adapter name, speaker). F03_5min = same speaker, adapter trained on the ~5 min subset.
ADAPTERS = [("F03", "F03"), ("M01", "M01"), ("F03_5min", "F03")]
SPEAKERS = ["F03", "M01"]


def rd(spk, which) -> pd.DataFrame:
    return pd.read_csv(SPLITS / f"{spk}_{which}.csv", keep_default_na=False)


def utt_key(path: str) -> tuple[str, str, str]:
    p = path.replace(".wav", "").split("_")
    return p[0], p[1], p[3]  # speaker, session, utterance number (mic dropped)


def audio_hashes(df: pd.DataFrame) -> dict[int, str]:
    out = {}
    for pfile, g in df.groupby("parquet"):
        col = pq.read_table(TORGO_DATA / pfile, columns=["audio"]).column("audio").combine_chunks().field("bytes")
        for idx, row in zip(g.index, g["row"]):
            out[idx] = hashlib.sha1(col[int(row)].as_py()).hexdigest()
    return out


# ------------------------------------------------------------------ leakage


def leakage(spk: str, other_texts: dict[str, set[str]]) -> dict:
    tr_all, te = rd(spk, "train"), rd(spk, "test")  # *_train.csv holds train + val
    val = tr_all[tr_all["split"] == "val"]
    tr = tr_all[tr_all["split"] == "train"]
    te_norm = te["transcription"].map(lambda t: normalize(t, "en"))
    tr_norm = set(tr_all["transcription"].map(lambda t: normalize(t, "en")))
    tr_raw = set(tr_all["transcription"])
    val_norm = set(val["transcription"].map(lambda t: normalize(t, "en")))
    raw_hit = te["transcription"].isin(tr_raw)
    norm_hit = te_norm.isin(tr_norm)
    # same text_key as stored by the prep script (must agree with a fresh normalize())
    stored_agree = bool((te["text_key"] == te_norm).all() and
                        (tr_all["text_key"] == tr_all["transcription"].map(lambda t: normalize(t, "en"))).all())
    # same recording on both sides (mic-agnostic key)
    tkeys = set(map(utt_key, tr_all["path"]))
    ekeys = list(map(utt_key, te["path"]))
    rec_overlap = [k for k in ekeys if k in tkeys]
    path_overlap = sorted(set(te["path"]) & set(tr_all["path"]))
    # same (parquet,row) on both sides
    row_overlap = set(zip(te["parquet"], te["row"])) & set(zip(tr_all["parquet"], tr_all["row"]))
    # audio bytes identical across sides
    h_te, h_tr = audio_hashes(te), audio_hashes(tr_all)
    hash_overlap = set(h_te.values()) & set(h_tr.values())
    # array/head pairs: do they agree on text and stay on the same side?
    allr = pd.concat([tr_all.assign(side="train"), te.assign(side="test")])
    allr["k"] = list(map(utt_key, allr["path"]))
    pair_split = 0
    pair_text_mismatch = 0
    for _, g in allr.groupby("k"):
        if g["side"].nunique() > 1:
            pair_split += 1
        if g["text_key"].nunique() > 1:
            pair_text_mismatch += 1
    # vocabulary overlap (words of unseen test prompts occurring in train/val prompts)
    voc = {w for t in tr_all["text_key"] for w in t.split()}
    te_prompts = sorted(set(te_norm))
    ex = [t for t in te_prompts if all(w in voc for w in t.split())][:5]
    other = set().union(*[v for k, v in other_texts.items() if k != spk]) if other_texts else set()
    in_other = [t for t in te_prompts if t in other]
    return {
        "n_test": len(te), "n_test_prompts": len(te_prompts),
        "n_train": len(tr), "n_val": len(val), "n_train_val_prompts": len(tr_norm),
        "test_in_train_raw_utts": int(raw_hit.sum()),
        "test_in_train_or_val_norm_utts": int(norm_hit.sum()),
        "test_in_val_norm_utts": int(te_norm.isin(val_norm).sum()),
        "test_in_train_norm_prompts": len(set(te_norm) & set(tr.assign(n=tr["transcription"].map(lambda t: normalize(t, "en")))["n"])),
        "test_prompts_all_words_in_train_vocab": int(sum(all(w in voc for w in t.split()) for t in te_prompts)),
        "examples_test_prompts_with_all_words_in_train_vocab": ex,
        "stored_text_key_matches_normalize": stored_agree,
        "same_path_both_sides": len(path_overlap),
        "same_parquet_row_both_sides": len(row_overlap),
        "same_recording_key_both_sides_(any_mic)": len(set(rec_overlap)),
        "identical_audio_bytes_both_sides": len(hash_overlap),
        "array_head_pairs_split_across_sides": pair_split,
        "array_head_pairs_text_mismatch": pair_text_mismatch,
        "mics_in_test": dict(Counter(te["mic"])),
        "sessions_train": dict(Counter(tr_all["session"].astype(str))),
        "sessions_test": dict(Counter(te["session"].astype(str))),
        "test_prompts_found_in_other_speakers_data": len(in_other),
        "examples_in_other_speakers": in_other[:5],
        "val_overlaps_train_prompts": len(val_norm & set(tr["transcription"].map(lambda t: normalize(t, "en")))),
    }


# ------------------------------------------------------------------ decode


def decode_all(force: bool = False) -> dict:
    cache = json.loads(HYPS.read_text(encoding="utf-8")) if HYPS.exists() else {}
    from ankahi.asr import transcribe
    from asr_torgo_prep import load_audio

    for spk in SPEAKERS:
        te = rd(spk, "test")
        runs = [("base", None)] + [(a, a) for a, s in ADAPTERS if s == spk]
        audio = None
        for name, uid in runs:
            key = f"{spk}/{name}"
            if key in cache and len(cache[key]) == len(te) and not force:
                continue
            audio = audio or load_audio(te)
            t0 = time.time()
            hyps = []
            for a in audio:
                r = transcribe(a, "en", user_id=uid)
                assert r.adapter_id == uid, f"{key}: adapter_id {r.adapter_id!r} != {uid!r}"
                hyps.append(r.hypotheses[0].text)
            cache[key] = hyps
            HYPS.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
            print(f"decoded {key} n={len(hyps)} in {time.time() - t0:.0f}s", flush=True)
    return cache


# ------------------------------------------------------------------ analysis


def is_halluc(ref: str, hyp: str) -> dict:
    r, h = normalize(ref, "en").split(), normalize(hyp, "en").split()
    length = len(h) >= 2 * max(1, len(r)) or (len(h) - len(r)) >= 3
    no_overlap = bool(h) and not (set(h) & set(r))
    return {"length": length, "no_overlap": no_overlap, "any": length or no_overlap}


_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def _num_words(tok: str) -> str:
    if not tok.isdigit():
        return tok
    n = int(tok)
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    return tok


def numnorm(text: str) -> str:
    return " ".join(_num_words(t) for t in normalize(text, "en").split())


def score(refs: list[str], hyps: list[str]) -> dict:
    n = len(refs)
    if n == 0:
        return {"n": 0}
    r = [normalize(x, "en") for x in refs]
    h = [normalize(x, "en") for x in hyps]
    # jiwer rejects empty references; prompts are non-empty by construction.
    po = jiwer.process_words(r, h)
    w = po.substitutions + po.deletions + po.insertions
    nref = po.hits + po.substitutions + po.deletions
    hall = [is_halluc(a, b) for a, b in zip(refs, hyps)]
    cap1 = sum(min(1.0, jiwer.wer(a, b if b else "")) if b else 1.0 for a, b in zip(r, h)) / n
    # character-level loops (e.g. "goatgoat..." with no spaces counts as ONE word but ~900 chars)
    keep = [i for i in range(n) if len(h[i]) <= 10 * max(1, len(r[i])) + 20]
    cer_ex = float(jiwer.cer([r[i] for i in keep], [h[i] for i in keep])) if keep else None
    # numerals: same WER if digits in the hypothesis are spelled out (the fixed metric does not do this)
    hn = [numnorm(x) for x in hyps]
    pn = jiwer.process_words([numnorm(x) for x in refs], hn)
    wn = (pn.substitutions + pn.deletions + pn.insertions) / max(1, pn.hits + pn.substitutions + pn.deletions)
    return {
        "n": n, "ref_words": nref,
        "char_loop_n": n - len(keep),
        "cer_excl_char_loops": None if cer_ex is None else round(cer_ex, 4),
        "wer_numerals_spelled": round(wn, 4),
        "hyp_with_digits_n": sum(any(c.isdigit() for c in x) for x in hyps),
        "ref_numeral_words_n": sum(any(w in _ONES[:11] + ["twenty"] for w in x.split()) for x in r),
        "wer": round(w / nref, 4),
        "cer": round(float(jiwer.cer(r, h)), 4),
        "mean_utt_wer_cap1": round(cap1, 4),
        "exact": round(sum(a == b for a, b in zip(r, h)) / n, 4),
        "S": po.substitutions, "D": po.deletions, "I": po.insertions,
        "insertion_share": round(po.insertions / w, 4) if w else 0.0,
        "halluc_n": sum(x["any"] for x in hall),
        "halluc_length_n": sum(x["length"] for x in hall),
        "halluc_no_overlap_n": sum(x["no_overlap"] for x in hall),
        "halluc_share": round(sum(x["any"] for x in hall) / n, 4),
        "halluc_length_share": round(sum(x["length"] for x in hall) / n, 4),
        "empty_hyp_n": sum(1 for b in h if not b),
        "max_hyp_words": max(len(b.split()) for b in h),
    }


def guard(hyp: str, dur_s: float) -> str:
    """Inference-time loop guard a production system could apply without any LoRA: cap the
    hypothesis at ceil(3 * duration) + 2 words and 20 * duration + 10 characters."""
    import math

    w = hyp.split()[: math.ceil(3 * dur_s) + 2]
    return " ".join(w)[: int(20 * dur_s) + 10]


def bucketise(te: pd.DataFrame, train_prompts: set[str], vocab: set[str]) -> dict[str, list[int]]:
    b = defaultdict(list)
    for i, t in enumerate(te["text_key"]):
        words = t.split()
        if t in train_prompts:
            b["seen"].append(i)
            continue
        b["unseen"].append(i)
        b["unseen_single" if len(words) == 1 else "unseen_multi"].append(i)
        b["unseen_vocab_seen" if all(w in vocab for w in words) else "unseen_oov"].append(i)
    b["all"] = list(range(len(te)))
    return b


def analyse(cache: dict) -> dict:
    out = {}
    for name, spk in ADAPTERS:
        te, tr = rd(spk, "test"), rd(spk, "train")
        if f"{spk}/base" not in cache or f"{spk}/{name}" not in cache:
            continue
        # F03_5min was trained on the 5-minute subset: its "seen" set is that subset only
        tr_rows = rd(spk, "train5min") if name.endswith("_5min") else tr
        # validation prompts are also excluded from "unseen" (they steer early stopping)
        seen_prompts = set(tr_rows["text_key"]) | set(tr["text_key"][tr["split"] == "val"])
        vocab = {w for t in seen_prompts for w in t.split()}
        buckets = bucketise(te, seen_prompts, vocab)
        refs = te["transcription"].tolist()
        base_h, lora_h = cache[f"{spk}/base"], cache[f"{spk}/{name}"]
        durs = te["duration"].tolist()
        base_g = [guard(h, d) for h, d in zip(base_h, durs)]
        lora_g = [guard(h, d) for h, d in zip(lora_h, durs)]
        res = {"speaker": spk, "adapter": name, "severity": te["severity"].iloc[0], "buckets": {}}
        for bk, idx in buckets.items():
            if not idx:
                res["buckets"][bk] = {"n": 0}
                continue
            res["buckets"][bk] = {
                "base": score([refs[i] for i in idx], [base_h[i] for i in idx]),
                "lora": score([refs[i] for i in idx], [lora_h[i] for i in idx]),
                "base_guard": score([refs[i] for i in idx], [base_g[i] for i in idx]),
                "lora_guard": score([refs[i] for i in idx], [lora_g[i] for i in idx]),
            }
            res["buckets"][bk]["n"] = len(idx)
        # worst base hallucinations on the unseen bucket (by hypothesis length ratio)
        u = buckets["unseen"]
        worst = sorted(u, key=lambda i: len(normalize(base_h[i], "en").split()) - len(normalize(refs[i], "en").split()), reverse=True)[:5]
        res["worst_base_halluc"] = [{"ref": refs[i], "base_words": len(normalize(base_h[i], "en").split()),
                                     "base_hyp": base_h[i][:160], "lora_hyp": lora_h[i][:160]} for i in worst]
        res["lora_worse_examples"] = [{"ref": refs[i], "base": base_h[i][:80], "lora": lora_h[i][:80]}
                                      for i in u if jiwer.wer(normalize(refs[i], "en"), normalize(lora_h[i], "en") or "") >
                                      jiwer.wer(normalize(refs[i], "en"), normalize(base_h[i], "en") or "")][:5]
        meta = json.loads((ROOT / "data" / "adapters" / name / "meta.json").read_text())
        res["adapter_meta"] = {k: meta.get(k) for k in ("use_adapter", "base_val_wer", "lora_val_wer", "n_train",
                                                       "train_minutes", "epochs_run", "steps", "stop", "train_split", "created")}
        out[name] = res
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-decode", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    all_texts = {s: set(pd.read_csv(f, keep_default_na=False)["text_key"])
                 for s in ["F01", "F03", "F04", "M01", "M02", "M03", "M04", "M05"]
                 for f in [SPLITS / f"{s}_train.csv", ] }
    for s in all_texts:
        all_texts[s] |= set(rd(s, "test")["text_key"])
    leak = {spk: leakage(spk, all_texts) for spk in SPEAKERS}
    cache = json.loads(HYPS.read_text(encoding="utf-8")) if (a.no_decode and HYPS.exists()) else decode_all(a.force)
    res = {
        "generated": time.strftime("%Y-%m-%d %H:%M"),
        "decode": "ankahi.asr.transcribe(audio,'en',user_id=...), top-1 of n-best; beam search num_beams=10 "
                  "(default max(8,2*n_best)), n_best=5, WITH the ea50ccf repetition/length guard (duration-aware max_new_tokens cap "
                  "min(444, ceil(1.5*3.9*s)+16) + collapse of >3x repeated 1..8-word phrases); identical for base and LoRA",
        "normalisation": "ankahi.asr.metrics.normalize(text,'en'); corpus WER/CER over bucket",
        "hallucination_def": "hyp words >= 2x ref words OR >= 3 extra words (length) ; OR non-empty hyp sharing no word with ref (no_overlap). 'any' = union",
        "leakage": leak,
        "results": analyse(cache),
    }
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
