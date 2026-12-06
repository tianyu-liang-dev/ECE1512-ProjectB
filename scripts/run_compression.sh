#!/usr/bin/env bash
# Train and evaluate every Part 2 configuration.
# Training runs in two lanes; evaluation (real bitstreams on the test split)
# runs in one separate queue, one run at a time, as training runs finish.
# Every job holds a GPU slot (scripts/gpu_slots.sh), so at most GPU_SLOTS jobs
# use the GPU at once, including jobs started by the other run_*.sh scripts.
# A run that fails (non-zero exit, or a FAILED marker from the divergence
# check) is reported and not evaluated. Finished runs are skipped, so the
# script can be restarted. Do not start two copies at the same time.
cd "$(dirname "$0")/.."
mkdir -p logs
source scripts/gpu_slots.sh

LANE1="L2_K256_st_lam1e-2 L2_K256_st_lam1e-3 L2_K256_st_lam3e-2 L2_K256_st_lam0 L2_K256_st_lam3e-3
  L2_K256_st_lam1e-1 L2_K16_st_lam1e-2 L2_K64_st_lam1e-2 L2_K1024_st_lam1e-2 L2_K16_st_lam0 L2_K256_st_lam1e-2_seed1513"
LANE2="L1_K256_st_lam1e-2 L1_K256_st_lam0 L1_K256_st_lam3e-2 L1_K256_st_lam3e-3
  L2_K256_st_norelax_lam1e-2 L2_K256_st_norelax_lam1e-1 L2_K256_soft_lam1e-2 L2_K256_soft_lam1e-3 L2_K64_st_lam0 L2_K1024_st_lam0
  L2_K256_st_lam1e-2_seed1514
  L2_K256_soft_lam1e-2_tauend001 L2_K256_soft_lam0"  # last two entries: post-hoc runs, added after the results were known
EVAL_WORKERS=${EVAL_WORKERS:-4}
rm -f logs/compression_lane_*.done

train_lane() {
  local id=$1; shift
  for c in "$@"; do
    [ -f runs/compression/$c/resources.json ] && continue
    rm -rf runs/compression/$c results/compression/codec/${c}_*
    with_slot python compression/train.py --config configs/compression/$c.json > logs/compression_$c.log 2>&1 \
      || echo "FAILED $c"
  done
  touch logs/compression_lane_$id.done
}

eval_queue() {
  while :; do
    local pending=0
    for c in $LANE1 $LANE2; do
      [ -f runs/compression/$c/resources.json ] || continue
      [ -f runs/compression/$c/FAILED ] && continue
      [ -f results/compression/codec/${c}_crop256_summary.json ] && continue
      [ -f logs/eval_$c.failed ] && continue
      pending=1
      with_slot python compression/evaluate_codec.py runs/compression/$c --official64 --workers $EVAL_WORKERS \
        > logs/eval_$c.log 2>&1 || { echo "EVAL FAILED $c"; touch logs/eval_$c.failed; }
    done
    if [ $pending = 0 ] && [ -f logs/compression_lane_1.done ] && [ -f logs/compression_lane_2.done ]; then break; fi
    [ $pending = 0 ] && sleep 60
  done
}

train_lane 1 $LANE1 &
train_lane 2 $LANE2 &
eval_queue &
wait
echo ALL_DONE
