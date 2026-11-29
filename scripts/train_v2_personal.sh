#!/bin/bash
# v2 personal adapters = overnight-sweep winners (eval/cv_sweep.py, docs/asr-sweep.md), trained on the SAME
# train/dev split as v1 (data/personal/lora_manifest_{hi,en}.csv; the 20 % held-out takes stay unseen),
# 3 seeds each, then the exact average of the LoRA deltas (eval/lora_avg.py).
set -e
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8 ANKAHI_CLOUD_RETRY=0
COMMON="--rank 16 --dropout 0.1 --lr 2e-4 --epochs 8 --batch-size 4 --eval-every 18 --patience 3 --augment --min-free-gb 2.3 --log-every 6 --max-minutes 30"
for s in 1234 1 2; do
  py -3.11 -m uv run python scripts/asr_lora_train.py --base indicwhisper-hi --manifest data/personal/lora_manifest_hi.csv \
     --name DHRUV_HI_V2_s$s --encoder-layers 12 --init-adapter VAANI_HI_XL --seed $s $COMMON
  py -3.11 -m uv run python scripts/asr_lora_train.py --base turbo --manifest data/personal/lora_manifest_en.csv \
     --name DHRUV_EN_V2_s$s --encoder-layers 16 --seed $s $COMMON
done
py -3.11 -m uv run python -c "
from pathlib import Path
from eval.lora_avg import average_adapters
A = Path('data/adapters')
for n in ('DHRUV_HI_V2', 'DHRUV_EN_V2'):
    m = average_adapters([A / f'{n}_s{s}' for s in (1234, 1, 2)], A / n)
    print(n, 'rank', m['rank'])
"
echo "DONE train_v2_personal" >> logs/lora_progress.log
