#!/usr/bin/env bash
# Train every Part 1 configuration, two runs at a time (each run uses 8 loader
# workers). Finished runs (resources.json present) are skipped.
cd "$(dirname "$0")/.."
mkdir -p logs
source scripts/gpu_slots.sh
lane() {
  for c in "$@"; do
    out=$(python -c "import json;print(json.load(open('configs/restoration/$c.json'))['out_dir'])")
    [ -f "$out/resources.json" ] && continue
    with_slot python restoration/train.py --config configs/restoration/$c.json > logs/restoration_$c.log 2>&1 \
      || echo "FAILED $c"
  done
}
lane main main_s43 mse_loss &
lane wide_deep main_s44 q10_20_30 &
wait
