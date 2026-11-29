"""Render the SYNTHETIC clean clips with AI4Bharat Indic Parler-TTS (Apache-2.0).

SYNTHETIC DATA: all output is machine-generated speech (see data/synthetic/README.md).
Sarvam/Bulbul is NOT used anywhere in this dataset (Sarvam ToS 10.5(a)).

Run inside the dedicated venv:
    .venv-parler/Scripts/python.exe scripts/synth_tts_parler.py [--langs hi en ta] [--smoke]

Each sentence is rendered once with one named speaker (rotating through the
speakers listed on the model card for that language) and a description whose
pace / pitch / expressiveness varies mildly per clip.  Output 16 kHz mono
PCM_16 at data/synthetic/clean/{lang}/{id}.wav plus a sidecar {id}.json (voice,
description, seed, duration, checks).  Resumable (existing clips are skipped); run scripts/tts_langcheck.py synthetic afterwards for the language-ID check;
failed clips are retried with a new seed up to --attempts times, then logged to
data/synthetic/clean_failures.jsonl.

The model repo is gated on Hugging Face (auto approval, shares HF username +
email with the authors): the account behind HF_TOKEN must have accepted the
terms once on the model page.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synth_common import LANGS, SR, SYN, clean_path, clip_rng, load_sentences  # noqa: E402

MODEL_ID = os.environ.get("PARLER_MODEL", "ai4bharat/indic-parler-tts")  # override only for env smoke tests

# Speakers from the model card table (https://huggingface.co/ai4bharat/indic-parler-tts).
# Card lists only 4 Hindi and 2 Tamil speakers, so those languages use fewer named
# speakers (see README / report); extra cross-language speakers are opt-in via VOICES_EXTRA.
VOICES = {
    "en": ["Thoma", "Mary", "Jatin", "Sneha", "Aakash", "Meera"],
    "hi": ["Rohit", "Divya", "Aman", "Rani"],
    "ta": ["Jaya", "Kavitha"],
}
VOICES_EXTRA: dict[str, list[str]] = {"hi": [], "ta": []}  # filled only if validated (see README)

# FALLBACK (Indic Parler-TTS gate not open): public ungated Apache-2.0 parler-tts-mini-v1, English only.
# Named speakers from its model card (recommended ones).
if MODEL_ID != "ai4bharat/indic-parler-tts":
    VOICES = {"en": ["Jon", "Lea", "Gary", "Jenna", "Mike", "Laura"], "hi": [], "ta": []}

PACE = ["at a slightly slow pace", "at a moderate pace", "at a moderate pace", "at a slightly fast pace"]
PITCH = ["with a slightly low pitch", "with a moderate pitch", "with a slightly high pitch"]
TONE = ["in a slightly monotone voice", "in a neutral tone", "in a mildly expressive tone"]


def describe(speaker: str, rng: np.random.Generator) -> str:
    pace = PACE[int(rng.integers(len(PACE)))]
    pitch = PITCH[int(rng.integers(len(PITCH)))]
    tone = TONE[int(rng.integers(len(TONE)))]
    return (f"{speaker} speaks {pace} {pitch}, {tone}. The recording is very clear audio, "
            f"close-sounding, with no background noise and excellent quality.")


def speakers_for(lang: str) -> list[str]:
    return VOICES[lang] + VOICES_EXTRA.get(lang, [])


def trim(x: np.ndarray, margin_s: float = 0.15, thr_db: float = -40.0) -> np.ndarray:
    peak = float(np.max(np.abs(x))) + 1e-9
    idx = np.where(np.abs(x) > peak * 10 ** (thr_db / 20))[0]
    if len(idx) == 0:
        return x
    a = max(0, idx[0] - int(margin_s * SR))
    b = min(len(x), idx[-1] + int(margin_s * SR))
    return x[a:b]


def check_clip(x: np.ndarray, n_words: int) -> list[str]:
    """Return a list of failure reasons (empty = ok)."""
    why = []
    dur = len(x) / SR
    if len(x) == 0 or float(np.max(np.abs(x))) < 1e-3:
        return ["empty"]
    if dur < 0.5:
        why.append("too_short_<0.5s")
    if dur > 20:
        why.append("too_long_>20s")
    wps = n_words / max(dur, 1e-3)
    if wps > 6.5:
        why.append(f"truncated_suspect_wps={wps:.1f}")
    if n_words >= 4 and wps < 0.8:
        why.append(f"babble_or_silence_suspect_wps={wps:.1f}")
    # cut-off end: energy still high in the last 60 ms (after trimming, margin is 150 ms of quiet)
    tail = x[-int(0.06 * SR):]
    body = x[: -int(0.06 * SR)] if len(x) > int(0.3 * SR) else x
    if np.sqrt(np.mean(tail**2)) > 0.5 * np.sqrt(np.mean(body**2)):
        why.append("cut_off_end_suspect")
    return why


def load_model(device: str):
    from dotenv import load_dotenv
    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import AutoTokenizer

    import torch

    load_dotenv(SYN.parents[1] / ".env")
    tok_kw = {"token": os.environ.get("HF_TOKEN")} if os.environ.get("HF_TOKEN") else {}
    model = ParlerTTSForConditionalGeneration.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, **tok_kw).to(device)
    prompt_tok = AutoTokenizer.from_pretrained(MODEL_ID, **tok_kw)
    desc_tok = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path, **tok_kw)
    return model, prompt_tok, desc_tok


def synth_batch(model, prompt_tok, desc_tok, texts, descs, seed, device):
    import torch

    torch.manual_seed(seed)
    d = desc_tok(descs, return_tensors="pt", padding=True).to(device)
    p = prompt_tok(texts, return_tensors="pt", padding=True).to(device)
    with torch.inference_mode():
        out = model.generate(input_ids=d.input_ids, attention_mask=d.attention_mask,
                             prompt_input_ids=p.input_ids, prompt_attention_mask=p.attention_mask,
                             do_sample=True, temperature=1.0)
    sr_model = model.config.sampling_rate
    audios = []
    lens = getattr(out, "audios_length", None)
    for i in range(out.shape[0]):
        a = out[i].float().cpu().numpy().squeeze()
        if lens is not None:
            a = a[: int(lens[i])]
        a = signal.resample_poly(a, SR, sr_model) if sr_model != SR else a
        audios.append(a.astype(np.float32))
    return audios


def run_batch_with_retry(model, prompt_tok, desc_tok, texts, descs, seed, device, bs_ref):
    import torch

    while True:
        try:
            res = []
            for i in range(0, len(texts), bs_ref[0]):
                res += synth_batch(model, prompt_tok, desc_tok, texts[i:i + bs_ref[0]],
                                   descs[i:i + bs_ref[0]], seed + i, device)
            return res
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            bs_ref[0] = max(1, bs_ref[0] // 2)
            print(f"OOM -> batch size {bs_ref[0]}, sleeping 20 s", flush=True)
            time.sleep(20)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="*", default=list(LANGS))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--smoke", action="store_true", help="one sentence per language into data/synthetic/_scratch")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, prompt_tok, desc_tok = load_model(device)
    bs_ref = [args.batch]
    fail_log = SYN / "clean_failures.jsonl"

    if args.smoke:
        scratch = SYN / "_scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        for lang in args.langs:
            r = load_sentences(lang)[0]
            spk = speakers_for(lang)[0]
            desc = describe(spk, clip_rng(r["id"], "smoke"))
            t0 = time.time()
            a = run_batch_with_retry(model, prompt_tok, desc_tok, [r["text"]], [desc], 0, device, bs_ref)[0]
            a = trim(a)
            sf.write(scratch / f"smoke_{lang}.wav", a, SR, subtype="PCM_16")
            print(lang, spk, f"{len(a)/SR:.2f}s in {time.time()-t0:.1f}s", check_clip(a, r["n_words"]), flush=True)
        return

    for lang in args.langs:
        rows = load_sentences(lang)
        if args.limit:
            rows = rows[: args.limit]
        spk_list = speakers_for(lang)
        todo = []
        for i, r in enumerate(rows):
            if clean_path(lang, r["id"]).exists():
                continue
            spk = spk_list[i % len(spk_list)]
            todo.append((r, spk, describe(spk, clip_rng(r["id"], "desc"))))
        print(f"[{lang}] {len(todo)} to render ({len(rows)-len(todo)} done)", flush=True)
        todo.sort(key=lambda t: len(t[0]["text"]))
        t0 = time.time()
        for attempt in range(args.attempts):
            if not todo:
                break
            retry = []
            for b in range(0, len(todo), args.batch):
                chunk = todo[b:b + args.batch]
                seed = 1000 * attempt + b + sum(map(ord, lang))
                audios = run_batch_with_retry(model, prompt_tok, desc_tok, [c[0]["text"] for c in chunk],
                                              [c[2] for c in chunk], seed, device, bs_ref)
                for (r, spk, desc), a in zip(chunk, audios):
                    a = trim(a)
                    why = check_clip(a, r["n_words"])
                    if why:
                        if attempt == args.attempts - 1:
                            with open(fail_log, "a", encoding="utf-8") as f:
                                f.write(json.dumps({"id": r["id"], "lang": lang, "voice": spk, "reasons": why,
                                                    "duration_s": round(len(a) / SR, 2)}, ensure_ascii=False) + "\n")
                        else:
                            retry.append((r, spk, desc))
                        continue
                    peak = float(np.max(np.abs(a)))
                    if peak > 0.891:
                        a = a * (0.891 / peak)
                    p = clean_path(lang, r["id"])
                    p.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(p, a, SR, subtype="PCM_16")
                    p.with_suffix(".json").write_text(json.dumps({
                        "voice": spk, "description": desc, "model": MODEL_ID, "seed": seed,
                        "attempt": attempt + 1, "duration_s": round(len(a) / SR, 3)}, ensure_ascii=False),
                        encoding="utf-8")
                print(f"[{lang}] attempt {attempt+1}: {min(b+args.batch, len(todo))}/{len(todo)} "
                      f"{time.time()-t0:.0f}s retry_queue={len(retry)}", flush=True)
            todo = retry


if __name__ == "__main__":
    main()
