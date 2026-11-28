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
- VRAM gate: waits (polls 60 s, up to 45 min) for --min-free-gb free; after the wait
  it falls back to batch 4 (grad checkpointing is always on).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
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


class Data:
    def __init__(self, df, processor):
        self.texts = df["transcription"].tolist()
        audio = load_audio(df)
        self.frames = [min(3000, int(len(a) / 160) + 1) for a in audio]
        fe = processor.feature_extractor
        self.feats = np.stack(
            [fe(a, sampling_rate=16000, return_tensors="np").input_features[0].astype(np.float16) for a in audio]
        )
        tok = processor.tokenizer
        tok.set_prefix_tokens(language="en", task="transcribe", predict_timestamps=False)
        self.labels = [tok(t).input_ids for t in self.texts]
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
    n_prefix = 3  # <|en|><|transcribe|><|notimestamps|> after SOT: not trained on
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


# ------------------------------------------------------------------ train


def train(a) -> None:
    from peft import LoraConfig, get_peft_model
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    from ankahi.asr.models import HF_CACHE

    name = a.name or a.speaker
    out_dir = ROOT / "data" / "adapters" / name
    log_dir = LOGS / "lora" / name
    log_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_f = (log_dir / "train_log.jsonl").open("w", encoding="utf-8")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    bs = a.batch_size
    if not wait_for_vram(name, a.min_free_gb):
        bs = max(1, bs // 2)
        wait_for_vram(name, a.min_free_gb / 2, max_wait_min=30)

    progress(f"START {name}: loading data ({a.train_split})")
    processor = WhisperProcessor.from_pretrained(BASE_ID, cache_dir=HF_CACHE)
    tr = Data(read_split(a.speaker, a.train_split), processor)
    va = Data(read_split(a.speaker, "val"), processor)
    progress(f"{name}: train {len(tr)} utts ({tr.minutes:.1f} min), val {len(va)} utts ({va.minutes:.1f} min), bs {bs}")

    device = "cuda"
    model = WhisperForConditionalGeneration.from_pretrained(BASE_ID, dtype=torch.bfloat16, cache_dir=HF_CACHE)
    model.config.use_cache = False
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None
    cfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, target_modules=TARGETS, bias="none")
    model = get_peft_model(model, cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device).train()
    n_train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    progress(f"{name}: LoRA r={a.rank} trainable params {n_train_p / 1e6:.2f}M; VRAM free {free_gb():.1f} GB")

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(tr) / bs)
    total = steps_per_epoch * a.epochs
    warm = max(10, int(0.08 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.02, (total - s) / max(1, total - warm))
    )

    t0 = time.time()
    v0 = val_loss(model, va, processor, device, bs)
    best, bad, step, epoch_done, stop = v0, 0, 0, 0, None
    log_f.write(json.dumps({"step": 0, "epoch": 0.0, "train_loss": None, "val_loss": round(v0, 4), "lr": 0.0, "elapsed_s": round(time.time() - t0, 1)}) + "\n")
    log_f.flush()
    progress(f"{name}: step 0 val_loss {v0:.4f} (base, adapter is identity at init)")
    model.save_pretrained(out_dir)
    running, peak = [], 0.0
    torch.cuda.reset_peak_memory_stats()
    for ep in range(a.epochs):
        order = rng.permutation(len(tr))
        for b in range(steps_per_epoch):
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
            vl = None
            if step % a.eval_every == 0 or end_of_epoch:
                vl = val_loss(model, va, processor, device, bs)
                if vl < best - 1e-4:
                    best, bad = vl, 0
                    model.save_pretrained(out_dir)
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
                    "elapsed_s": round(time.time() - t0, 1),
                    "peak_vram_gb": round(peak, 2),
                }
                running = []
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
                progress(f"{name}: step {step}/{total} ep {epoch_f:.2f} loss {rec['train_loss']} val {rec['val_loss']} best {best:.4f} {rec['elapsed_s']:.0f}s")
            if bad >= a.patience:
                stop = f"early stop (no val improvement in {a.patience} evals)"
            elif time.time() - t0 > a.max_minutes * 60:
                stop = f"wall cap {a.max_minutes} min"
            if stop:
                break
        epoch_done = ep + 1 if not stop else round(epoch_f, 2)
        if stop:
            break
    wall = time.time() - t0
    progress(f"{name}: training finished after {step} steps ({stop or 'all epochs'}), best val_loss {best:.4f}, {wall / 60:.1f} min, peak {peak:.1f} GB")
    log_f.close()
    del model, opt, params
    gc.collect()
    torch.cuda.empty_cache()

    # ---------------- fallback decision with the production decoder
    from asr_torgo_eval import decode_split, score

    vdf = read_split(a.speaker, "val")
    refs = vdf["transcription"].tolist()
    base_v = score(refs, decode_split(vdf, None, None, va.audio))
    lora_v = score(refs, decode_split(vdf, out_dir, name + "_val", va.audio))
    from ankahi.asr import adapters, models

    use = adapters.decide(base_v["wer"], lora_v["wer"])
    meta = {
        "user_id": name,
        "speaker": a.speaker,
        "base_model": BASE_ID,
        "use_adapter": use,
        "rule": "use_adapter = lora_val_wer <= base_val_wer (held-out 10% of train prompts, beam n-best top-1)",
        "base_val_wer": base_v["wer"], "lora_val_wer": lora_v["wer"],
        "base_val_cer": base_v["cer"], "lora_val_cer": lora_v["cer"],
        "best_val_loss": round(best, 4), "init_val_loss": round(v0, 4),
        "train_split": a.train_split, "n_train": len(tr), "train_minutes": round(tr.minutes, 2),
        "n_val": len(va), "epochs_run": epoch_done, "steps": step, "stop": stop or "all epochs",
        "batch_size": bs, "lr": a.lr, "rank": a.rank, "alpha": 2 * a.rank, "dropout": 0.05,
        "target_modules": TARGETS, "spec_augment": "2x freq<=15, 2x time<=40 (speech region), p=0.8",
        "wall_s": round(wall, 1), "peak_vram_gb": round(peak, 2),
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    models.unload()
    progress(f"{name}: val WER base {base_v['wer']:.3f} vs LoRA {lora_v['wer']:.3f} -> use_adapter={use}")
    progress(f"DONE {name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--speaker", required=True)
    ap.add_argument("--name", default=None, help="adapter/user id (default = speaker)")
    ap.add_argument("--train-split", default="train", choices=["train", "train5min"])
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--max-minutes", type=float, default=25)
    ap.add_argument("--min-free-gb", type=float, default=9.0)
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()
    try:
        train(a)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        progress(f"CRASH {a.name or a.speaker}: {type(e).__name__}: {str(e)[:300]}")
        sys.exit(1)


if __name__ == "__main__":
    main()
