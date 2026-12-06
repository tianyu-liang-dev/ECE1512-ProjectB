# ECE1512 Project B: JPEG restoration and a small RDVQ-style codec

Tianyu Liang, University of Toronto

Report: [`report/ECE1512_ProjectB_Report.pdf`](report/ECE1512_ProjectB_Report.pdf)
Repository: <https://github.com/tianyu-liang-dev/ECE1512-ProjectB> (to be published)

The project has two parts that use the same pathology image crops:

1. **JPEG restoration (Part 1).** A small residual CNN, x̂ = clamp(y + f(y)), is trained to remove JPEG
   artifacts at Q = 10 to 30. The JPEG file is not changed, so the bit rate is the same as JPEG's.
2. **Learned compression (Part 2).** A small autoencoder with a vector-quantized latent is trained with
   a rate–distortion loss L = MSE + λR, following the main ideas of RDVQ (Jiang et al., CVPR 2026): a
   soft (differentiable) codebook assignment during training, hard nearest-codeword indices at test
   time, and an entropy model over the indices. The indices are written to a real bitstream with an
   arithmetic coder and decoded again, and the codec is compared with JPEG on the same images.

<!-- RESULTS -->
## Main results (test split, 1,576 crops, 256×256)

**Part 1.** The residual CNN (`main_s42`, 29,507 parameters) improves every
JPEG quality it was trained on, at exactly the JPEG file size (JPEG 4:4:4, PSNR in dB / SSIM;
the last column is the PSNR gain with a 95% slide-bootstrap interval):

| Q | JPEG | JPEG + CNN | ΔPSNR (dB) |
|---|---|---|---|
| 10 | 26.37 / 0.772 | 28.73 / 0.841 | +2.37 ± 0.11 |
| 15 | 27.85 / 0.813 | 30.31 / 0.875 | +2.46 ± 0.14 |
| 20 | 28.87 / 0.838 | 31.26 / 0.893 | +2.39 ± 0.15 |
| 25 | 29.64 / 0.856 | 31.90 / 0.903 | +2.26 ± 0.17 |
| 30 | 30.24 / 0.868 | 32.36 / 0.910 | +2.12 ± 0.18 |

Measured over Q = 5 to 50, this is a Bjøntegaard rate saving of 28.7% against JPEG alone.

**Part 2.** The reference codec (`L2_K256_st_lam1e-2`: 4× down-sampling to a 64×64×16 latent, K = 256 codewords,
λ = 0.01) reaches 27.63 dB / SSIM 0.828 at 0.209 bpp of
arithmetic-coded payload (0.229 bpp for the complete bitstream). Every test image was
decoded from its bitstream and matched the model's hard reconstruction exactly
(1576/1576). Baseline JPEG needs
0.643 bpp of scan data for the same PSNR and cannot go below
0.275 bpp at all (where it reaches 20.87 dB).
Over the PSNR range where both curves exist, the λ sweep saves 69.4% of the rate
(BD-rate, payload against payload; 95% slide-bootstrap interval 67.5% to
70.9%) and 58.7% against JPEG 4:2:0 with optimized
Huffman tables (complete files). These intervals cover test-set sampling only; across three
training seeds the reference codec varies by 27.32–27.83 dB and 0.207–0.224 bpp.

The decoder of the reference codec always receives hard codewords (straight-through training),
so its reconstruction has no train/test mismatch; the mismatch is in the rate: the soft rate
optimized in training (0.294 bpp) is above the learned prior's estimate for the hard indices
(0.269 bpp), and the context coder used at test time reaches 0.209 bpp. When the
decoder is instead trained on soft mixtures (`L2_K256_soft_*`), the hard path collapses during
training and the selected checkpoint is the first epoch.

The numbers in this section are copied by a script from `results/restoration/summary.csv` and
`results/compression/{codec_runs,jpeg_matched,bd_rate,bd_rate_bootstrap}.csv`.
<!-- /RESULTS -->
## Repository layout

| Path | Contents |
|---|---|
| `restoration/` | Part 1: dataset with online JPEG, residual CNN, PSNR/SSIM written from scratch, training, test evaluation |
| `compression/` | Part 2: codec model, soft/straight-through quantization, warm start, training, arithmetic coder, bitstream container, JPEG baseline, codec evaluation |
| `configs/` | One JSON file per run; each file only lists what differs from the defaults in the training script |
| `scripts/` | Run queues, aggregation, figures, slide-held-out check, full reproduction script |
| `notebooks/` | `JPEG_Restoration.ipynb` and `DNN_Compression.ipynb`: the starter notebooks with the exercises completed, executed (the restoration notebook scores unrounded network outputs, so its PSNR/SSIM differ from the report's 8-bit-rounded numbers in the second decimal) |
| `results/` | The CSV/JSON result files written by the scripts; every number in the report is read from them or derived from them (interpolations, ratios, break-even counts) by the report's build script, or read from a run's `history.csv` |
| `figures/` | Every figure in the report, plus one supplementary plot (`compression_codebook_usage.png`) |
| `checkpoints/` | Trained weights and training records (config, warm-up, history) of every Part 1 and Part 2 run |
| `logs/` | Console logs of every run, including the discarded first grid (`superseded_v1/`) and runs cut by a power failure and restarted (`interrupted_poweroff/`) |
| `docs/` | Reproducibility checklist |
| `tests/` | Unit tests for metrics, quantization, coder round trips, and protocol helpers |
| `report/` | The report PDF; its numbers are filled in from `results/` by a build script kept with the report source, outside this repository |

## Setup

Tested with Python 3.12.10, PyTorch 2.5.1 + CUDA 12.1, Windows 11, one RTX 4080 (16 GB).

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt                      # install the CUDA build of torch first if needed
```

Data: download the course dataset from https://huggingface.co/datasets/LeonYe/ADPPatches (the link
given in the starter notebooks) and put `data_1um_bicubic/{train,val,test}` under `data/` (a copy or a
link). It is not included in the repository and is used only for this course project. The splits are the ones provided with the dataset:
12,616 train, 1,576 validation and 1,576 test crops of 272×272 pixels. Training uses random crops
(256×256 for Part 1, 128×128 for Part 2); validation and test use 256×256 center crops.

## Reproducing everything

```bash
bash scripts/reproduce_all.sh
```

This runs the tests, trains every model, evaluates on the test split, and rebuilds every table,
figure and notebook. Finished runs are skipped, so the script can be restarted after an interruption.
On one RTX 4080 it takes about a day. At most three GPU jobs run at once
(`GPU_SLOTS` in `scripts/gpu_slots.sh`); set `GPU_SLOTS=1` on a smaller GPU.

The steps can also be run one at a time:

```bash
# Part 1
bash scripts/run_restoration.sh            # 6 runs: 3 seeds, MSE loss, wider/deeper, Q in {10,20,30} only
python scripts/select_restoration.py       # validation-set summary of the runs
python restoration/evaluate_test.py --runs runs/restoration/main_s42 runs/restoration/main_s43 \
    runs/restoration/main_s44 runs/restoration/mse_loss runs/restoration/wide_deep \
    runs/restoration/q10_20_30 --out results/restoration
python scripts/figures_restoration.py
python scripts/figures_jpeg.py             # JPEG background figure

# Part 2
python scripts/official_protocol_list.py
python compression/jpeg_baseline.py
python compression/jpeg_baseline.py --size 64 --indices results/compression/official_protocol_test_images.json --tag official64
python compression/other_codecs.py         # WebP and JPEG 2000 curves (CPU)
bash scripts/run_compression.sh            # 22 planned codec runs + 2 post-hoc runs, each followed by bitstream evaluation
python scripts/collect_checkpoints.py
python scripts/aggregate_results.py
python scripts/figures_compression.py

# Slide-held-out robustness check (both parts)
bash scripts/run_holdout.sh
python restoration/evaluate_test.py --runs runs/restoration/main_s42 runs/restoration/main_holdout --out results/restoration/holdout
python scripts/robustness.py
```

To check the provided weights without training, run the notebooks (by default each loads its checkpoint
from `checkpoints/`; with `TRAIN_MODELS = True` or `REUSE_CHECKPOINT = None` they retrain in the notebook instead), or point the evaluation
scripts at `checkpoints/` instead of `runs/`, e.g.
`python compression/evaluate_codec.py checkpoints/compression/L2_K256_st_lam1e-2 --out results/reverify`.
`figures/codec_pipeline.svg` is drawn by hand; every other figure is written by a script.

## Experimental protocol

- **Model selection uses the validation split only.** Each Part 1 run keeps the epoch with the
  best validation PSNR; each Part 2 run keeps the epoch with the lowest validation loss
  MSE + λ·(estimated bpp) on the hard (test-time) quantization path. The primary Part 1 model
  (`main_s42`) and the Part 2 reference codec (`L2_K256_st_lam1e-2`) were fixed in advance.
  A first version of the Part 2 grid was discarded after a warm-up diverged; two of its runs had
  been evaluated on the test split while the evaluation script was being written. No setting was
  chosen from test results (details in the checklist). Two runs
  (`L2_K256_soft_lam1e-2_tauend001`, `L2_K256_soft_lam0`), the WebP/JPEG 2000 curves and the placebo in
  `results/robustness.json` were added after the results were known and are labeled post hoc.
- **Seeds.** Part 1: 42 (primary), 43, 44. Part 2: nominal seed 1512 for every run, plus 1513 and
  1514 for the reference configuration. A diverging warm-up is redone with seed + 100, so the
  warm-up seeds actually used for the two repeats are 1613 and 1614 (all other runs, the
  held-out-slides run included, use 1512; `warm_start_seed` in `results/compression/codec_runs.csv`). Part 2 does not
  force deterministic cuDNN kernels: retraining reproduces the results to within about the seed
  spread, while the shipped checkpoints reproduce the test numbers exactly.
- **JPEG.** Pillow/libjpeg, 4:4:4 chroma, standard Huffman tables (`baseline`). Two more settings are
  reported for Part 2: `optimized` (image-specific Huffman tables) and `subsampled420` (4:2:0 with
  optimized tables).
- **Metrics.** PSNR and SSIM on RGB images in [0, 1], computed on 8-bit rounded outputs for every
  method. SSIM uses an 11×11 Gaussian window (σ = 1.5) with reflect padding; it agrees with
  TorchMetrics to a relative tolerance of 1e-5 and an absolute one of 1e-6 (`tests/test_metrics.py`).
- **Split caveat.** The provided split is at crop level: all test slides also appear in training.
  Confidence intervals are therefore computed with a slide-cluster bootstrap, and a separate check
  retrains both reference models without 13 of the 62 test slides, every region of each (`results/robustness.json`, which also
  holds a placebo: the same comparison between training seeds that all saw every slide).

### Rate accounting (Part 2)

| Name | Learned codec | JPEG |
|---|---|---|
| payload | arithmetic-coded index payload | entropy-coded scan data (file minus headers and tables) |
| complete | whole bitstream: container header, coder choice, CRC32, model fingerprint, payload | whole `.jpg` file |

Both are reported. The codec's model weights, codebook and context tables are shared by encoder
and decoder and are not counted. JPEG's header, which in these files carries its quantization and
Huffman tables, is excluded from "payload" for symmetric accounting and included in "complete".
At 64×64 a baseline JPEG header (623 bytes) alone costs 1.22 bpp, so the starter notebook's 64×64
protocol is reported separately and is not used for the main comparison.

### Index-decoding checks

Every test image is encoded to a real bitstream and decoded from the bytes alone, on the CPU.
The decoder checks the CRC32 of the decoded indices against the header, and the decoded image must
equal the model's own hard-quantized reconstruction exactly (`decode_exact`). The bitstream keeps the
smallest of three payloads (zlib, arithmetic coding with left context, arithmetic coding with upper
context); every candidate coder, including an arithmetic coder started from the learned prior, is
decoded again and compared with the original indices (`all_coders_lossless`). Reported PSNR and SSIM
are computed on the decoded image.

## Reproducibility checklist

See [`docs/reproducibility_checklist.md`](docs/reproducibility_checklist.md).

## Code provenance

`restoration/` and `compression/` start from the course starter code. Files are either kept as
provided, edited, or new:

| Status | Files |
|---|---|
| As provided | `compression/`: `arithmetic.py`, `checks.py`, `codec.py` (bitstream container), `data.py`, `entropy_context.py`; `restoration/`: `checks.py`, `dataset.py`, `measure_bpp.py`, `model.py`, `notebook_utils.py`, `visualize.py` |
| Edited | `restoration/metrics.py`, `compression/metrics.py` (PSNR/SSIM exercises); `compression/model.py` (rate-relaxation switch, soft/hard path diagnostics); `restoration/train.py` (training loop exercise, slide exclusion); docstrings only in `compression/engine.py`, `compression/warm_start.py`, `compression/comparison.py`, `restoration/evaluate.py` |
| New | `compression/`: `quantize.py` (soft quantization exercise), `train.py`, `gpu_data.py`, `evaluate_codec.py`, `jpeg_baseline.py`; `restoration/evaluate_test.py`; everything in `scripts/` and `tests/` |
| Removed | `restoration/losses.py` (unused), the starter's results-notebook helpers |
