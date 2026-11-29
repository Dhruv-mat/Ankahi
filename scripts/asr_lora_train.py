"""Per-speaker LoRA personalisation of whisper-large-v3-turbo on TORGO (M5).

    py -3.11 -m uv run python scripts/asr_lora_train.py --speaker F03
    py -3.11 -m uv run python scripts/asr_lora_train.py --speaker F03 --train-split train5min --name F03_5min

- Base frozen (bf16), LoRA (fp32 params, bf16 autocast) on q/k/v/out_proj of encoder
  self-attn, decoder self-attn and cross-attn. r=32, alpha=64, dropout 0.05.
- Light SpecAugment on log-mel input (2 freq masks <=15 bins, 2 time masks <=40
  frames inside the speech region, p=0.8).
- AdamW lr 5e-4, linear warmup then linear decay; gradient checkpointing.
- Validation = held-out 10% of the speaker's TRAIN prompt texts (never test). Val
  loss every --eval-every steps and at epoch ends; best-val-loss adapter saved to
  data/adapters/<name>/; early stop after --patience evals without improvement or at
  --max-minutes wall time.
- At the end, validation WER of base vs best adapter with the production decoder
  (beam n-best top-1). meta.json["use_adapter"] = lora_val_wer <= base_val_wer.
- Logs: logs/lora/<name>/train_log.jsonl (every --log-every steps) and one-line
  status in logs/lora_progress.log ("DONE <name>" / "CRASH <name>: <err>").
- M6 ablation additions (defaults unchanged for the M5 runs): --synthetic trains on
  data/synthetic/manifest.csv (en, split train, all conditions; dev for early stopping);
  --init-adapter continues from an existing adapter (stage 2); every run writes a
  resumable checkpoint (data/adapters/<name>/ckpt.pt, atomically, every <= 4.5 min and
  at each val eval) and --resume continues from it; the wall cap is hard-clamped to
  90 min of cumulative training time.
- VRAM gate: waits (polls 60 s, up to 45 min) for --min-free-gb free; after the wait
  it falls back to batch 4 (grad checkpointing is always on).
- Hindi / "Euphonia-style" recipe (Vaani stage-1, and later the personal adapter):
  --base indicwhisper-hi (the app's Hindi model, resolved via ankahi.asr.models) with
  --encoder-layers N: LoRA (attention q/k/v/out + FFN fc1/fc2) ONLY on encoder layers
  0..N-1, the rest of the encoder and the whole decoder frozen. Data comes from a CSV via
  --manifest (--vaani = data/vaani/manifest.csv; columns path|wav, transcript|transcription,
  split in {train, dev}). --init-adapter VAANI_HI continues training the stage-1 adapter
  (stacking: one adapter file = Vaani + personal). Fallback decision = dev WER/CER with the
  production decoder on the first --wer-n dev clips. See docs/asr-notes.md "Vaani stage-1".
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from asr_torgo_prep import load_audio, read_split  # noqa: E402

LOGS = ROOT / "logs"
PROGRESS = LOGS / "lora_progress.log"
BASE_ID = "openai/whisper-large-v3-turbo"
TARGETS = ["q_proj", "k_proj", "v_proj", "out_proj"]
VAANI_MANIFEST = ROOT / "data" / "vaani" / "manifest.csv"


def lower_encoder_targets(n_layers: int, ffn: bool = True) -> str:
    """PEFT target regex: attention (+ FFN) projections of encoder layers 0..n_layers-1 only."""
    layer = "|".join(str(i) for i in range(n_layers))
    mods = r"self_attn\.(?:q|k|v|out)_proj" + (r"|fc1|fc2" if ffn else "")
    return rf".*encoder\.layers\.(?:{layer})\.(?:{mods})"


def resolve_base(key: str):
    """(spec, source path/id, from_pretrained kwargs, language) for the base model."""
    from ankahi.asr import models

    spec = models.REGISTRY[key]
    if spec.source == "hub":
        return spec, spec.model_id, {"cache_dir": models.HF_CACHE}, "en"
    return spec, str(models.ensure_indicwhisper(spec.lang)), {}, spec.lang


def progress(msg: str) -> None:
    LOGS.mkdir(exist_ok=True)
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with PROGRESS.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def free_gb() -> float:
    free, _ = torch.cuda.mem_get_info()
    return free / 2**30


def wait_for_vram(name: str, need_gb: float, max_wait_min: float = 45, poll_s: int = 60) -> bool:
    """True if enough VRAM became free without timing out."""
    t0 = time.time()
    while True:
        f = free_gb()
        if f >= need_gb:
            return True
        if time.time() - t0 > max_wait_min * 60:
            progress(f"{name}: VRAM wait timed out ({f:.1f} GB free); trying smaller batch")
            return False
        progress(f"WAITING for VRAM {name}: {f:.1f} GB free < {need_gb} GB")
        time.sleep(poll_s)


# ------------------------------------------------------------------ data


def augment_audio(audio: list[np.ndarray], texts: list[str], seed: int = 0) -> tuple[list[np.ndarray], list[str]]:
    """Offline train-set augmentation on REAL takes: speed perturbation 0.9/1.0/1.1 (resampling, pitch moves too,
    Kaldi-style) x light white noise (SNR U(20, 35) dB) on half of the copies. 3x the utterances."""
    from scipy.signal import resample_poly

    rng = np.random.default_rng(seed)
    out_a, out_t = [], []
    for a, t in zip(audio, texts):
        for up, down in ((1, 1), (10, 9), (10, 11)):  # 1.0, 0.9x (slower, longer), 1.1x (faster)
            b = a if up == down else resample_poly(a, up, down).astype(np.float32)
            if rng.random() < 0.5:
                p = float(np.mean(b ** 2)) + 1e-10
                snr = rng.uniform(20, 35)
                b = (b + rng.standard_normal(len(b)).astype(np.float32) * np.sqrt(p / 10 ** (snr / 10))).astype(np.float32)
            out_a.append(np.clip(b[: 30 * 16000], -1, 1))
            out_t.append(t)
    return out_a, out_t


class Data:
    def __init__(self, df, processor, lang="en", augment=False, seed=0):
        self.texts = df["transcription"].tolist()
        if "wav" in df.columns:  # synthetic manifest rows
            import soundfile as sf

            audio = [np.ascontiguousarray(sf.read(w, dtype="float32")[0], dtype=np.float32) for w in df["wav"]]
        else:
            audio = load_audio(df)
        if augment:
            audio, self.texts = augment_audio(audio, self.texts, seed)
        self.frames = [min(3000, int(len(a) / 160) + 1) for a in audio]
        fe = processor.feature_extractor
        self.feats = np.stack(
            [fe(a, sampling_rate=16000, return_tensors="np").input_features[0].astype(np.float16) for a in audio]
        )
        tok = processor.tokenizer
        tok.set_prefix_tokens(language=lang, task="transcribe", predict_timestamps=False)
        self.labels = [tok(t).input_ids[:440] for t in self.texts]
        self.audio = audio
        self.minutes = sum(len(a) for a in audio) / 16000 / 60

    def __len__(self):
        return len(self.texts)


def spec_augment(x: torch.Tensor, frames: list[int], rng: np.random.Generator, p=0.8) -> torch.Tensor:
    x = x.clone()
    n_mel = x.shape[1]
    fill = x.amin(dim=(1, 2), keepdim=True)  # padded-silence level per example
    for i in range(x.shape[0]):
        if rng.random() > p:
            continue
        for _ in range(2):
            w = int(rng.integers(0, 16))
            f0 = int(rng.integers(0, n_mel - w))
            x[i, f0 : f0 + w, :] = fill[i]
        T = frames[i]
        for _ in range(2):
            w = int(rng.integers(0, min(40, max(1, T // 5)) + 1))
            if T - w <= 0:
                continue
            t0 = int(rng.integers(0, T - w))
            x[i, :, t0 : t0 + w] = fill[i]
    return x


def make_batch(data: Data, idx, processor, device, rng=None):
    feats = torch.from_numpy(data.feats[idx]).float()
    if rng is not None:
        feats = spec_augment(feats, [data.frames[i] for i in idx], rng)
    sot = processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
    n_prefix = 3  # <|lang|><|transcribe|><|notimestamps|> after SOT: not trained on
    seqs = [data.labels[i] for i in idx]
    L = max(len(s) for s in seqs)
    dec_in = torch.full((len(seqs), L - 1), processor.tokenizer.eos_token_id, dtype=torch.long)
    labels = torch.full((len(seqs), L - 1), -100, dtype=torch.long)
    for j, s in enumerate(seqs):
        assert s[0] == sot
        s = torch.tensor(s)
        dec_in[j, : len(s) - 1] = s[:-1]
        labels[j, : len(s) - 1] = s[1:]
        labels[j, :n_prefix] = -100
    return feats.to(device, torch.bfloat16), dec_in.to(device), labels.to(device)


@torch.no_grad()
def val_loss(model, data: Data, processor, device, bs: int) -> float:
    model.eval()
    tot, n = 0.0, 0
    for s in range(0, len(data), bs):
        idx = list(range(s, min(len(data), s + bs)))
        x, d, y = make_batch(data, idx, processor, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_features=x, decoder_input_ids=d).logits
        loss = torch.nn.functional.cross_entropy(logits.float().transpose(1, 2), y, ignore_index=-100, reduction="sum")
        tot += loss.item()
        n += int((y != -100).sum())
    model.train()
    return tot / max(1, n)



SYN_DIR = ROOT / "data" / "synthetic"
HARD_CAP_MIN = 90.0
CKPT_EVERY_S = 270.0


def synthetic_split(split: str):
    import pandas as pd

    m = pd.read_csv(SYN_DIR / "manifest.csv", keep_default_na=False)
    d = m[(m["lang"] == "en") & (m["split"] == split)].reset_index(drop=True)
    d["wav"] = [str(SYN_DIR / p) for p in d["path"]]
    d["transcription"] = d["reference"]
    return d


def manifest_split(path: Path, split: str):
    """Rows of a CSV manifest (path|wav, transcript|transcription, split) for one split."""
    import pandas as pd

    m = pd.read_csv(path, keep_default_na=False)
    d = m[m["split"] == split].reset_index(drop=True)
    if "parquet" in d.columns and "row" in d.columns:  # TORGO rows (audio inside parquet): Data() uses load_audio(df)
        if "transcription" not in d.columns:
            d["transcription"] = d["transcript"]
        return d
    col = "wav" if "wav" in d.columns else "path"
    d["wav"] = [str(p) if Path(p).is_absolute() else str(ROOT / p) for p in d[col]]
    if "transcription" not in d.columns:
        d["transcription"] = d["transcript"]
    return d


def decode_score(spec_key: str, lang: str, df, audio, adapter_dir, adapter_name) -> dict:
    """Production-decoder (beam n-best top-1) WER/CER of base (adapter None) or an adapter."""
    import jiwer

    from ankahi.asr import adapters, models
    from ankahi.asr.metrics import normalize
    from ankahi.asr.nbest import decode_nbest

    loaded = models.get(models.REGISTRY[spec_key])
    hyps = []
    with adapters.infer_lock:
        adapters.activate(loaded, adapter_name, adapter_dir)
        for a in audio:
            pairs = decode_nbest(loaded.model, loaded.processor, a, lang, n_best=5)
            hyps.append(pairs[0][0] if pairs else "")
        adapters.activate(loaded, None, None)
    r = [normalize(x, lang) for x in df["transcription"]]
    h = [normalize(x, lang) for x in hyps]
    return {"n": len(r), "wer": round(float(jiwer.wer(r, h)), 4), "cer": round(float(jiwer.cer(r, h)), 4)}


def overlap_check(train_df, log_dir: Path) -> dict:
    """Normalised synthetic train texts vs every TORGO prompt (test, plus train/val)."""
    import pandas as pd

    from ankahi.asr.metrics import normalize

    syn = {normalize(t, "en") for t in train_df["transcription"]}
    res = {"n_synthetic_train_texts": len(syn), "torgo": {}}
    tot = 0
    for f in sorted((ROOT / "data" / "torgo" / "splits").glob("*_test.csv")):
        t = pd.read_csv(f, keep_default_na=False)
        keys = set(t["text_key"])
        n = len(syn & keys)
        res["torgo"][f.stem] = {"n_test_prompts": len(keys), "overlap": n}
        tot += n
    allp = set()
    for f in (ROOT / "data" / "torgo" / "splits").glob("*_train.csv"):
        allp |= set(pd.read_csv(f, keep_default_na=False)["text_key"])
    res["overlap_with_torgo_train_val_prompts"] = len(syn & allp)
    res["overlap_with_torgo_test_prompts"] = tot
    (log_dir / "overlap_check.json").write_text(json.dumps(res, indent=2))
    return res


def atomic_save_adapter(model, out_dir: Path) -> None:
    tmp = out_dir.with_name(out_dir.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    for f in tmp.iterdir():
        os.replace(f, out_dir / f.name)
    shutil.rmtree(tmp, ignore_errors=True)


def save_ckpt(path: Path, model, opt, sched, st: dict) -> None:
    from peft import get_peft_model_state_dict

    tmp = path.with_suffix(".tmp")
    torch.save({"adapter": get_peft_model_state_dict(model), "opt": opt.state_dict(), "sched": sched.state_dict(), "st": st}, tmp)
    os.replace(tmp, path)


# ------------------------------------------------------------------ train


def train(a) -> None:
    from peft import LoraConfig, PeftModel, get_peft_model, set_peft_model_state_dict
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    from ankahi.asr.models import HF_CACHE

    name = a.name or a.speaker
    out_dir = Path(a.out_dir) if a.out_dir else ROOT / "data" / "adapters" / name  # --out-dir: eval/cv_personal.py fold adapters
    log_dir = LOGS / "lora" / name
    log_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "ckpt.pt"
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False) if (a.resume and ckpt_path.exists()) else None
    log_f = (log_dir / "train_log.jsonl").open("a" if ck else "w", encoding="utf-8")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    bs = ck["st"]["bs"] if ck else a.batch_size
    if not ck and not wait_for_vram(name, a.min_free_gb):
        bs = max(1, bs // 2)
        wait_for_vram(name, a.min_free_gb / 2, max_wait_min=30)
    # --chunk-minutes: long resumable run; the hard cap then applies per chunk, --max-minutes is the cumulative cap
    max_minutes = a.max_minutes if a.chunk_minutes else min(a.max_minutes, HARD_CAP_MIN)

    spec, src, kw, lang = resolve_base(a.base)
    base_id = spec.model_id
    mf = VAANI_MANIFEST if a.vaani else (Path(a.manifest) if a.manifest else None)
    if mf is not None and not mf.is_absolute():
        mf = ROOT / mf
    data_desc = f"manifest {mf.name}" if mf else ("synthetic en train" if a.synthetic else a.train_split)
    progress(f"START {name}: loading data ({data_desc}), base {base_id}" + (" RESUME" if ck else ""))
    processor = WhisperProcessor.from_pretrained(src, **kw)
    if mf is not None:
        tr_df, va_df = manifest_split(mf, "train"), manifest_split(mf, "dev")
        if a.val_n and len(va_df) > a.val_n:
            va_df = va_df.iloc[: a.val_n].reset_index(drop=True)
    elif a.synthetic:
        tr_df, va_df = synthetic_split("train"), synthetic_split("dev")
        ov = overlap_check(tr_df, log_dir)
        progress(
            f"{name}: overlap check synthetic train texts vs TORGO test prompts = {ov['overlap_with_torgo_test_prompts']}, "
            f"vs TORGO train/val prompts = {ov['overlap_with_torgo_train_val_prompts']}"
        )
        if ov["overlap_with_torgo_test_prompts"] != 0:
            raise RuntimeError("synthetic/TORGO test prompt overlap")
    else:
        tr_df, va_df = read_split(a.speaker, a.train_split), read_split(a.speaker, "val")
    tr = Data(tr_df, processor, lang, augment=a.augment, seed=a.seed)
    va = Data(va_df, processor, lang)
    progress(f"{name}: train {len(tr)} utts ({tr.minutes:.1f} min), val {len(va)} utts ({va.minutes:.1f} min), bs {bs}")

    device = "cuda"
    model = WhisperForConditionalGeneration.from_pretrained(src, dtype=torch.bfloat16, **kw)
    model.config.use_cache = False
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None
    if a.init_adapter:
        init = Path(a.init_adapter)
        if not init.is_absolute():
            init = ROOT / "data" / "adapters" / a.init_adapter
        model = PeftModel.from_pretrained(model, str(init), is_trainable=True)
        if a.dropout != 0.05:  # override the inherited LoRA dropout (small-data regularisation)
            for mod in model.modules():
                if hasattr(mod, "lora_dropout") and hasattr(mod.lora_dropout, "keys"):
                    for k in list(mod.lora_dropout.keys()):
                        mod.lora_dropout[k] = torch.nn.Dropout(a.dropout)
    else:
        targets = lower_encoder_targets(a.encoder_layers) if a.encoder_layers else TARGETS
        cfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=a.dropout, target_modules=targets, bias="none")
        model = get_peft_model(model, cfg)
    if ck:
        set_peft_model_state_dict(model, ck["adapter"])
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device).train()
    n_train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    targets_desc = (
        f"encoder layers 0..{a.encoder_layers - 1}: self_attn q/k/v/out_proj + fc1/fc2 (decoder frozen)"
        if a.encoder_layers else TARGETS
    )
    progress(f"{name}: LoRA r={a.rank} layers={a.encoder_layers or 'all'} trainable params {n_train_p / 1e6:.2f}M; VRAM free {free_gb():.1f} GB; init={a.init_adapter or 'fresh'}")

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(tr) / bs)
    total = steps_per_epoch * a.epochs
    warm = max(10, int(0.08 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.02, (total - s) / max(1, total - warm))
    )

    t0 = time.time()
    if ck:
        st = ck["st"]
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        rng.bit_generator.state = st["rng"]
        v0, best, bad, step = st["v0"], st["best"], st["bad"], st["step"]
        elapsed0, start_ep, start_b, order0 = st["elapsed"], st["ep"], st["b"], np.array(st["order"])
        progress(f"{name}: RESUMED at step {step} (ep {start_ep}, batch {start_b}), best {best:.4f}, {elapsed0 / 60:.1f} min already trained")
    else:
        v0 = val_loss(model, va, processor, device, bs)
        best, bad, step = v0, 0, 0
        elapsed0, start_ep, start_b, order0 = 0.0, 0, 0, None
        log_f.write(json.dumps({"step": 0, "epoch": 0.0, "train_loss": None, "val_loss": round(v0, 4), "lr": 0.0, "elapsed_s": round(time.time() - t0, 1)}) + "\n")
        log_f.flush()
        progress(f"{name}: step 0 val_loss {v0:.4f} ({'init adapter' if a.init_adapter else 'base, adapter is identity at init'})")
        atomic_save_adapter(model, out_dir)
    epoch_done, stop = 0, None
    epoch_f = float(start_ep)
    running, peak = [], 0.0
    last_ck = time.time()
    torch.cuda.reset_peak_memory_stats()
    for ep in range(start_ep, a.epochs):
        if ck and ep == start_ep and order0 is not None and start_b > 0:
            order = order0
        else:
            order = rng.permutation(len(tr))
        for b in range(start_b if ep == start_ep else 0, steps_per_epoch):
            idx = order[b * bs : (b + 1) * bs].tolist()
            x, d, y = make_batch(tr, idx, processor, device, rng)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_features=x, decoder_input_ids=d).logits
            loss = torch.nn.functional.cross_entropy(logits.float().transpose(1, 2), y, ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            running.append(loss.item())
            if not math.isfinite(running[-1]):
                raise RuntimeError(f"non-finite loss at step {step}")
            epoch_f = ep + (b + 1) / steps_per_epoch
            end_of_epoch = b == steps_per_epoch - 1
            elapsed = elapsed0 + time.time() - t0
            vl = None
            if step % a.eval_every == 0 or end_of_epoch:
                vl = val_loss(model, va, processor, device, bs)
                if vl < best - 1e-4:
                    best, bad = vl, 0
                    atomic_save_adapter(model, out_dir)
                else:
                    bad += 1
            if step % a.log_every == 0 or vl is not None:
                peak = max(peak, torch.cuda.max_memory_allocated() / 2**30)
                rec = {
                    "step": step,
                    "epoch": round(epoch_f, 3),
                    "train_loss": round(float(np.mean(running)), 4),
                    "val_loss": None if vl is None else round(vl, 4),
                    "lr": round(sched.get_last_lr()[0], 7),
                    "elapsed_s": round(elapsed, 1),
                    "peak_vram_gb": round(peak, 2),
                }
                running = []
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
                progress(f"{name}: step {step}/{total} ep {epoch_f:.2f} loss {rec['train_loss']} val {rec['val_loss']} best {best:.4f} {rec['elapsed_s']:.0f}s")
            if bad >= a.patience:
                stop = f"early stop (no val improvement in {a.patience} evals)"
            elif elapsed > max_minutes * 60:
                stop = f"wall cap {max_minutes:g} min"
            elif a.chunk_minutes and time.time() - t0 > min(a.chunk_minutes, HARD_CAP_MIN) * 60:
                stop = "CHUNK"
            if (not stop or stop == "CHUNK") and (vl is not None or stop == "CHUNK" or time.time() - last_ck >= CKPT_EVERY_S):
                nb, nep = (b + 1, ep) if not end_of_epoch else (0, ep + 1)
                save_ckpt(
                    ckpt_path, model, opt, sched,
                    {
                        "bs": bs, "v0": v0, "best": best, "bad": bad, "step": step, "elapsed": elapsed,
                        "ep": nep, "b": nb, "order": order.tolist(), "rng": rng.bit_generator.state,
                    },
                )
                last_ck = time.time()
            if stop:
                break
        epoch_done = ep + 1 if not stop else round(epoch_f, 2)
        if stop:
            break
    wall = elapsed0 + time.time() - t0
    if stop == "CHUNK":  # resumable pause: keep ckpt.pt, no final decode/meta; rerun with --resume
        log_f.close()
        progress(f"{name}: CHUNK done at step {step}/{total} ep {epoch_f:.2f}, best {best:.4f}, {wall / 60:.1f} min total; rerun with --resume")
        return
    progress(f"{name}: training finished after {step} steps ({stop or 'all epochs'}), best val_loss {best:.4f}, {wall / 60:.1f} min, peak {peak:.1f} GB")
    log_f.close()
    del model, opt, params
    gc.collect()
    torch.cuda.empty_cache()

    # ---------------- fallback decision with the production decoder
    from ankahi.asr import adapters, models

    if mf is not None:
        vdf = va_df.iloc[: a.wer_n].reset_index(drop=True)
        vaudio = va.audio[: a.wer_n]
        base_v = decode_score(a.base, lang, vdf, vaudio, None, None)
        lora_v = decode_score(a.base, lang, vdf, vaudio, out_dir, name + "_val")
    else:
        from asr_torgo_eval import decode_split, score

        vdf = va_df
        refs = vdf["transcription"].tolist()
        base_v = score(refs, decode_split(vdf, None, None, va.audio))
        lora_v = score(refs, decode_split(vdf, out_dir, name + "_val", va.audio))

    use = adapters.decide(base_v["wer"], lora_v["wer"])
    meta = {
        "user_id": name,
        "speaker": a.speaker,
        "base_model": base_id,
        "language": lang,
        "use_adapter": use,
        "rule": (
            f"use_adapter = lora_dev_wer <= base_dev_wer on the first {len(vdf)} dev clips of {mf.name} (speaker-disjoint), beam n-best top-1"
            if mf is not None
            else "use_adapter = lora_val_wer <= base_val_wer on SYNTHETIC dev clips (en, all conditions); synthetic val is not a headline metric"
            if a.synthetic
            else "use_adapter = lora_val_wer <= base_val_wer (held-out 10% of train prompts, beam n-best top-1)"
        ),
        "base_val_wer": base_v["wer"], "lora_val_wer": lora_v["wer"],
        "base_val_cer": base_v["cer"], "lora_val_cer": lora_v["cer"],
        "best_val_loss": round(best, 4), "init_val_loss": round(v0, 4),
        "train_data": (
            f"{mf.name} split=train"
            if mf is not None
            else "SYNTHETIC en train (manifest split=train; clean+whisper+slurred+noisy)"
            if a.synthetic else f"TORGO {a.speaker} real {a.train_split}"
        ),
        "val_data": f"{mf.name} split=dev" if mf is not None else "SYNTHETIC en dev" if a.synthetic else f"TORGO {a.speaker} real val",
        "n_wer_eval": len(vdf),
        "encoder_layers": a.encoder_layers, "trainable_params_m": round(n_train_p / 1e6, 2),
        "init_adapter": a.init_adapter,
        "train_split": "synthetic_train" if a.synthetic else a.train_split,
        "n_train": len(tr), "train_minutes": round(tr.minutes, 2),
        "n_val": len(va), "val_minutes": round(va.minutes, 2),
        "epochs_run": epoch_done, "steps": step, "stop": stop or "all epochs",
        "batch_size": bs, "lr": a.lr, "rank": a.rank, "alpha": 2 * a.rank, "dropout": a.dropout,
        "epochs_max": a.epochs, "eval_every": a.eval_every, "patience": a.patience, "max_minutes": max_minutes,
        "target_modules": targets_desc, "spec_augment": "2x freq<=15, 2x time<=40 (speech region), p=0.8",
        "augment": "speed 0.9/1.0/1.1 + white noise SNR 20-35 dB on 50 %" if a.augment else None,
        "wall_s": round(wall, 1), "peak_vram_gb": round(peak, 2),
        "resumed": bool(ck),
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    ckpt_path.unlink(missing_ok=True)
    models.unload()
    progress(f"{name}: val WER base {base_v['wer']:.3f} vs LoRA {lora_v['wer']:.3f} -> use_adapter={use}")
    progress(f"DONE {name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--speaker", default=None, help="TORGO speaker (not needed with --synthetic)")
    ap.add_argument("--synthetic", action="store_true", help="train on data/synthetic en train, early-stop on en dev")
    ap.add_argument("--init-adapter", default=None, help="adapter name under data/adapters/ (or path) to continue from")
    ap.add_argument("--resume", action="store_true", help="resume from data/adapters/<name>/ckpt.pt if present")
    ap.add_argument("--base", default="turbo", choices=["turbo", "indicwhisper-hi"], help="ASR base model (registry key)")
    ap.add_argument("--vaani", action="store_true", help="train on data/vaani/manifest.csv (hi); dev split early-stops")
    ap.add_argument("--manifest", default=None, help="CSV (path|wav, transcript|transcription, split train/dev) instead of TORGO")
    ap.add_argument("--encoder-layers", type=int, default=None, help="LoRA only on encoder layers 0..N-1 (attn+FFN), decoder frozen")
    ap.add_argument("--val-n", type=int, default=0, help="cap dev utterances used for val loss (0 = all)")
    ap.add_argument("--wer-n", type=int, default=150, help="dev clips for the final base-vs-adapter WER/CER decode")
    ap.add_argument("--name", default=None, help="adapter/user id (default = speaker)")
    ap.add_argument("--out-dir", default=None, help="absolute adapter output dir (default data/adapters/<name>); used by the CV harness")
    ap.add_argument("--train-split", default="train", choices=["train", "train5min"])
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05, help="LoRA dropout (also re-applied to a --init-adapter)")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--max-minutes", type=float, default=25)
    ap.add_argument("--chunk-minutes", type=float, default=0, help="pause (ckpt kept, exit 0) after this many minutes this run; --resume continues; --max-minutes becomes the cumulative cap")
    ap.add_argument("--min-free-gb", type=float, default=9.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--augment", action="store_true", help="3x train set: speed 0.9/1.0/1.1 + light noise (train split only)")
    a = ap.parse_args()
    if a.vaani or a.manifest:
        if not a.name:
            ap.error("--name is required with --vaani/--manifest")
    elif not a.synthetic and not a.speaker:
        ap.error("--speaker is required unless --synthetic/--vaani/--manifest")
    elif a.synthetic and not a.name:
        ap.error("--name is required with --synthetic")
    try:
        train(a)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        progress(f"CRASH {a.name or a.speaker}: {type(e).__name__}: {str(e)[:300]}")
        sys.exit(1)


if __name__ == "__main__":
    main()
