#!/usr/bin/env bash
# Slide-held-out robustness check (see scripts/slide_holdout.py): retrain the
# reference restoration model and the reference codec without any crop from the
# 13 held-out test slides (all regions), then evaluate. GPU jobs hold a slot (gpu_slots.sh).
cd "$(dirname "$0")/.."
mkdir -p logs
source scripts/gpu_slots.sh
python scripts/slide_holdout.py > logs/slide_holdout.log
[ -f runs/restoration/main_holdout/resources.json ] || \
  with_slot python restoration/train.py --config configs/restoration/main_holdout.json > logs/restoration_main_holdout.log 2>&1
c=L2_K256_st_lam1e-2_holdout
if [ ! -f runs/compression/$c/resources.json ]; then
  rm -rf runs/compression/$c
  with_slot python compression/train.py --config configs/compression/$c.json > logs/compression_$c.log 2>&1
fi
[ -f results/compression/codec/${c}_crop256_summary.json ] || \
  with_slot python compression/evaluate_codec.py runs/compression/$c --workers 4 > logs/eval_$c.log 2>&1
echo HOLDOUT_DONE
