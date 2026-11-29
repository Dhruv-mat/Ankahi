#!/usr/bin/env bash
# VAANI_HI_XL: resumable 85-min chunks until DONE, then base/VAANI_HI/VAANI_HI_XL dev comparison.
cd "$(dirname "$0")/.." || exit 1
export PYTHONIOENCODING=utf-8
for i in $(seq 1 14); do
  py -3.11 -m uv run python scripts/asr_lora_train.py --base indicwhisper-hi --manifest data/vaani/manifest_xl.csv \
    --name VAANI_HI_XL --encoder-layers 12 --rank 16 --lr 3e-4 --epochs 2 --batch-size 8 --eval-every 250 --patience 4 \
    --wer-n 60 --max-minutes 2400 --chunk-minutes 85 --min-free-gb 5.5 --resume >> logs/vaani/train_xl.out 2>&1
  rc=$?
  if grep -q "DONE VAANI_HI_XL" logs/lora_progress.log; then break; fi
  [ $rc -ne 0 ] && { echo "chunk $i rc=$rc, retry in 120s" >> logs/vaani/train_xl.out; sleep 120; }
done
py -3.11 -m uv run python scripts/asr_vaani_eval.py --adapter VAANI_HI_XL --n 80 --compare VAANI_HI >> logs/vaani/eval_xl.out 2>&1
echo "XLDONE" >> logs/vaani/train_xl.out
