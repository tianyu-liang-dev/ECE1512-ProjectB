#!/usr/bin/env bash
# Full reproduction of every result, table and figure, from the repository root:
#   bash scripts/reproduce_all.sh
# Needs the dataset at data/data_1um_bicubic/{train,val,test} and a CUDA GPU.
# Approximate time on one RTX 4080: Part 1 training ~6 h, Part 2 grid ~12 h,
# robustness check ~2 h, evaluation and figures ~1 h.
set -e
cd "$(dirname "$0")/.."
mkdir -p logs
python -m pytest -q tests

# Part 1: JPEG restoration
bash scripts/run_restoration.sh
python restoration/evaluate_test.py --runs runs/restoration/main_s42 runs/restoration/main_s43 \
    runs/restoration/main_s44 runs/restoration/mse_loss runs/restoration/wide_deep \
    runs/restoration/q10_20_30 --out results/restoration

# Part 2: JPEG baselines (all test images at 256x256, and the starter's 64x64 protocol)
python scripts/official_protocol_list.py
python compression/jpeg_baseline.py
python compression/jpeg_baseline.py --size 64 --indices results/compression/official_protocol_test_images.json --tag official64
python compression/other_codecs.py

# Part 2: learned codec grid (training + bitstream evaluation)
bash scripts/run_compression.sh

# Robustness check with 13 test slides (all their regions) removed from training
bash scripts/run_holdout.sh
python restoration/evaluate_test.py --runs runs/restoration/main_s42 runs/restoration/main_holdout \
    --out results/restoration/holdout

# Tables and figures (select_restoration.py copies every Part 1 run, the held-out one included)
python scripts/select_restoration.py
python scripts/collect_checkpoints.py
python scripts/aggregate_results.py
python scripts/figures_jpeg.py
python scripts/figures_restoration.py
python scripts/figures_compression.py
python scripts/robustness.py

# Notebooks (re-executed in place)
jupyter nbconvert --to notebook --execute --inplace notebooks/JPEG_Restoration.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/DNN_Compression.ipynb
