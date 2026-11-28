"""M6 ablation driver: synthetic -> real LoRA (two stages), resumable and crash-tolerant.

    PYTHONIOENCODING=utf-8 py -3.11 -m uv run python scripts/asr_lora_ablation.py

Runs (each a subprocess of scripts/asr_lora_train.py, same LoRA config as M5):
  SYN            synthetic en train (all conditions), early stop on synthetic en dev, <= 90 min
  SYN_F03        init SYN, TORGO F03 real train (same settings as the real-only F03 run)
  SYN_M01        init SYN, TORGO M01 real train (same settings as the real-only M01 run)
  SYN_F03_5min   init SYN, TORGO F03 train5min (same settings as the real-only F03_5min run)

A run with a complete meta.json is skipped; a run with data/adapters/<name>/ckpt.pt is
resumed. Each run gets two attempts (the second resumes from the last checkpoint); if both
fail it is skipped and logged in docs/blocked.md. If SYN is skipped, stage 2 is skipped too.
Stage-2 hyperparameters are identical to the existing real-only adapters F03, M01, F03_5min
(lr 5e-4, r 32, bs 8, epochs 6, patience 3, 25 min cap; eval every 50 steps, 20 for 5min),
so those adapters are reused as the reference rows.
"""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "scripts" / "asr_lora_train.py"
AD = ROOT / "data" / "adapters"
PROGRESS = ROOT / "logs" / "lora_progress.log"
BLOCKED = ROOT / "docs" / "blocked.md"

RUNS = [
    ("SYN", ["--synthetic", "--epochs", "3", "--eval-every", "100", "--max-minutes", "90"]),
    ("SYN_F03", ["--speaker", "F03", "--init-adapter", "SYN", "--eval-every", "50", "--max-minutes", "25"]),
    ("SYN_M01", ["--speaker", "M01", "--init-adapter", "SYN", "--eval-every", "50", "--max-minutes", "25"]),
    ("SYN_F03_5min", ["--speaker", "F03", "--train-split", "train5min", "--init-adapter", "SYN", "--eval-every", "20", "--max-minutes", "25"]),
]


def note(msg: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    PROGRESS.parent.mkdir(exist_ok=True)
    with PROGRESS.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def block(name: str, why: str) -> None:
    BLOCKED.parent.mkdir(exist_ok=True)
    with BLOCKED.open("a", encoding="utf-8") as f:
        f.write(f"\n## M6 ablation run {name} skipped ({datetime.now():%Y-%m-%d %H:%M})\n\n{why}\nSee logs/lora_progress.log and logs/lora/{name}.out.\n")


def main() -> None:
    only = sys.argv[1:]
    failed: set[str] = set()
    for name, extra in RUNS:
        if only and name not in only:
            continue
        if (AD / name / "meta.json").exists():
            note(f"{name}: already complete, skipping")
            continue
        if "--init-adapter" in extra and "SYN" in failed:
            note(f"SKIP {name}: SYN adapter missing")
            block(name, "Stage 1 (SYN) failed twice, so stage 2 could not start.")
            failed.add(name)
            continue
        ok = False
        for attempt in (1, 2):
            resume = (AD / name / "ckpt.pt").exists()
            cmd = [sys.executable, str(TRAIN), "--name", name, "--min-free-gb", "5", *extra] + (["--resume"] if resume else [])
            note(f"LAUNCH {name} attempt {attempt}{' (resume)' if resume else ''}")
            (ROOT / "logs" / "lora").mkdir(parents=True, exist_ok=True)
            with (ROOT / "logs" / "lora" / f"{name}.out").open("a", encoding="utf-8") as out:
                rc = subprocess.call(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
            if rc == 0 and (AD / name / "meta.json").exists():
                ok = True
                break
            note(f"{name}: attempt {attempt} failed (rc {rc})")
        if not ok:
            failed.add(name)
            block(name, "Training process failed on both attempts (second attempt resumed from the last checkpoint if one existed).")
    note("ABLATION DRIVER FINISHED" + (f" (skipped: {sorted(failed)})" if failed else ""))


if __name__ == "__main__":
    main()
