# Reproducibility checklist

Based on the Machine Learning Reproducibility Checklist (Pineau et al.), with the items the
Project B handout asks for. Each answer points to the file that holds the detail.

## Models and algorithms

| Item | Answer |
|---|---|
| Clear description of the models | Report Sec. III. Part 1: `restoration/model.py` (5 conv layers, 32 channels, 29,507 parameters). Part 2: `compression/model.py`, reference configuration width 64, latent dimension 16, 2 down-sampling levels, K = 256 (1,325,395 parameters including codebook and prior). |
| Training objective | Part 1: L1 between restored and clean image (MSE as an ablation). Part 2: L = MSE + λ·R_soft, R_soft = Σ_k p_k·(−log₂ r_k) / (H·W), `compression/model.py`, `compression/train.py`. |
| Soft vs hard quantization | Training: p = softmax(−‖z − c_k‖² / τ) always gives the rate. Reconstruction path: straight-through (the decoder receives the hard codeword, gradients flow through the soft mixture; all runs except the two `soft` ablations) or pure soft (the decoder receives the soft mixture). Evaluation: nearest codeword only. For straight-through runs the soft-mixture PSNR in the result files is a diagnostic (the decoder never saw soft mixtures); for soft runs it is the training path. Soft diagnostics are evaluated at the temperature of the selected epoch. |
| Complexity | Parameter counts in `checkpoints/*/*/resources.json`. Training time: sum of the per-epoch `seconds` column of each `history.csv` (the wall-clock `training_seconds` in `resources.json` also includes waiting for a GPU slot and, for four Part 2 runs, a power cut, so it overstates the cost). |

## Datasets

| Item | Answer |
|---|---|
| Source | Course copy of the ADP pathology crops, `data_1um_bicubic` (Hosseini et al., CVPR 2019). Not redistributed here; place it at `data/data_1um_bicubic/`. |
| Splits | As provided: 12,616 train / 1,576 validation / 1,576 test crops (272×272 PNG). The split is at crop level: training crops come from 64 slides, validation from 61 and test from 62 (atlas images named `<slide>_Rxx` are regions of one slide and are grouped; the test crops come from 94 such images), and every test slide also appears in training (`results/slide_holdout.json`). |
| Image sizes | Training: random 256×256 crops (Part 1) and 128×128 crops (Part 2). Validation and test: 256×256 centre crops. Starter 64×64 protocol: 256 test images listed in `results/compression/official_protocol_test_images.json` (`scripts/official_protocol_list.py`). |
| Pre-processing and augmentation | RGB in [0, 1]. Training crops are flipped horizontally and vertically at random (both parts). Part 1 applies JPEG online, Q drawn uniformly from the training set of qualities. |
| Held-out slides check | 13 of the 62 test slides drawn at random with seed 1512, all regions of each (`scripts/slide_holdout.py`); both reference models retrained without any crop from those slides (`scripts/run_holdout.sh`). |

## JPEG settings

| Item | Answer |
|---|---|
| Encoder | Pillow 11.1.0 (libjpeg). |
| Part 1 | Quality Q ∈ {10, 15, 20, 25, 30} for training; test at Q ∈ {5, 10, 15, 20, 25, 30, 40, 50}; 4:4:4 chroma, standard Huffman tables. |
| Part 2 baselines | `baseline` (4:4:4, standard tables), `optimized` (4:4:4, image-specific Huffman tables), `subsampled420` (4:2:0, optimized tables), 20 quality values from Q = 1 to 95 (`compression/jpeg_baseline.py`). |

## Codec settings

| Item | Answer |
|---|---|
| Codebook | K = 256 (ablation 16, 64, 1024), dimension 16, initialised by k-means on warm-start latents; prior logits initialised from index frequencies. |
| Temperature | τ starts at the median squared distance from each initial codeword to its nearest other codeword (`compression/warm_start.py`) and is annealed geometrically to 0.2× that value over training (`compression/train.py`). |
| Rate weight λ | 0, 1e-3, 3e-3, 1e-2 (reference), 3e-2, 1e-1. |
| Training hyperparameters (Part 2) | 40 epochs, random 128×128 crops, batch 32, Adam, learning rate 2e-4 with cosine decay to 2e-5, gradient-norm clipping 1.0. Warm start: 3 epochs of continuous autoencoder training (Adam 1e-3), k-means (20 iterations) on 32,768 training latents, prior from smoothed index frequencies (`compression/train.py` `DEFAULTS`). The value `temperature_end` inside `warmup.json` is the starter's suggestion (0.1×) and is not used; the schedule in `config.json` (0.2×) is. |
| Training hyperparameters (Part 1) | 30 epochs, random 256×256 crops, batch 16, AdamW (learning rate 2e-4, weight decay 1e-4), cosine schedule, mixed precision for the convolutions (loss in float32), 8 data-loader workers (`restoration/train.py` `DEFAULTS`). |
| Stored integers | Latent 64×64 indices for a 256×256 image, arithmetic-coded with a causal context (left or upper neighbour); context tables fitted on training crops only. |

## Rate accounting

| Item | Answer |
|---|---|
| Codec "payload" | Arithmetic-coded index bytes only. |
| Codec "complete" | Whole bitstream file: container header (size, coder choice, CRC32, model fingerprint) + payload. |
| JPEG "payload" | Entropy-coded scan data between the start-of-scan header and the end-of-image marker; everything before it (markers, quantization and Huffman tables, frame and scan headers) is header. |
| JPEG "complete" | Whole `.jpg` file. |
| Not counted | Codec: model weights, codebook and context tables (shared by encoder and decoder; the two context tables are about 0.5 MB per model). JPEG "payload" excludes the header, which in these files carries the quantization and Huffman tables (623 bytes for `baseline`); the exclusion is for symmetric accounting, not because the decoder already has the tables. The "complete" numbers count everything that is transmitted on both sides. |
| bpp | Bytes × 8 / (H × W) of the coded image. |

## Index-decoding checks

| Item | Answer |
|---|---|
| Round trip | Every test image is compressed to bytes and decompressed from the bytes alone on the CPU (`compression/evaluate_codec.py`). |
| Checks | CRC32 of the decoded indices against the header; decoded image equal to the model's hard reconstruction (`decode_exact`); every candidate coder decoded and compared (`all_coders_lossless`). Counts are in `results/compression/codec/*_summary.json`. |

## Experiments and statistics

| Item | Answer |
|---|---|
| Seeds | Part 1: 42 (primary), 43, 44 (cuDNN deterministic mode). Part 2: nominal seed 1512 for every run, 1513 and 1514 for two repeats of the reference configuration. Warm starts are cached and shared between runs that differ only in λ, quantizer or relaxation. A warm-up whose training MSE does not fall is rejected and redone with seed + 100; the warm-up seeds actually used are 1512 for all grid runs and the held-out-slides run, and 1613 and 1614 for the two repeats (column `warm_start_seed` in `results/compression/codec_runs.csv`, file `warmup.json` per run). Part 2 does not force deterministic cuDNN kernels, so retraining reproduces results to within roughly the seed spread, not bit for bit; the shipped checkpoints reproduce the reported test numbers exactly. |
| Hyperparameter selection | Part 1 runs keep the epoch with the best validation PSNR; Part 2 runs keep the epoch with the lowest hard-path validation loss MSE + λ·(estimated bpp). The primary Part 1 model and the Part 2 reference configuration were fixed in advance. A first version of the Part 2 grid was discarded after a warm-up diverged in one run; while the evaluation script was being developed, two of its runs (the reference configuration and its 2× counterpart) had been evaluated on the test split. The retrained grid changed the warm-start handling and the learning-rate schedule and added K ∈ {16, 64, 1024} at λ = 0, for reasons found on training and validation data; no setting was chosen from test results. Two runs were added after the main results were known (post hoc): `L2_K256_soft_lam1e-2_tauend001`, to test whether the soft ablation depends on the final temperature, and `L2_K256_soft_lam0`, to test whether it depends on the rate term. The WebP and JPEG 2000 curves (`compression/other_codecs.py`) and the placebo in `results/robustness.json` are also post hoc. The held-out-slides check was first run with atlas images (`<slide>_Rxx`) as the unit; it was redone with whole slides, and the first version is archived locally under `runs/superseded/holdout_by_region/` (not in the repository). |
| Number of runs | Part 1: 6 configurations + 1 held-out-slides run. Part 2: 22 planned configurations + 2 post-hoc configurations + 1 held-out-slides run. Each Part 2 ablation point is a single training run; only the reference configuration has three seeds. |
| Metrics | PSNR and SSIM (11×11 Gaussian window, σ = 1.5, reflect padding) on RGB, on 8-bit rounded outputs; checked against TorchMetrics in `tests/test_metrics.py`. BD-rate: cubic fit of log-rate against PSNR (and, separately, against SSIM) over the overlapping range; points that are dominated (higher rate and lower quality than another point of the same curve) are dropped first. With four points (the 2× sweep) the cubic passes through every point. |
| Uncertainty | 95% intervals from a bootstrap that resamples whole test slides (2,000 resamples), because crops from the same slide are not independent. These cover test-set sampling only; training variation is shown by the seed spread of both reference models. The held-out-slides comparison is a single retrain with a slide bootstrap within each group. |
| Post-hoc analyses | Marked "post hoc" in the report: the texture correlation (`results/restoration/posthoc_texture_correlation.json`, figure `restoration_gain_vs_texture.png`) the runs `L2_K256_soft_lam1e-2_tauend001` and `L2_K256_soft_lam0`, the WebP/JPEG 2000 comparison (`compression/other_codecs.py`, `results/compression/bd_rate_other.csv`) and the seed placebo in `results/robustness.json`. |
| Compute | One RTX 4080 (16 GB), Windows 11, Python 3.12.10, PyTorch 2.5.1, CUDA 12.1. Per-run time and peak memory in `resources.json`. |

## Code

| Item | Answer |
|---|---|
| Dependencies | `requirements.txt` (pinned versions). |
| Training and evaluation code | `restoration/`, `compression/`, `scripts/`. |
| Trained models | `checkpoints/restoration/` (all Part 1 models including the held-out-slides run). `checkpoints/compression/<run>/best_arithmetic.pt` for every Part 2 run reported in the paper (all λ sweeps, seeds, codebook sizes, relaxation ablations, soft runs and the held-out-slides run); training records (config, warm-up, history) for every run. |
| One command | `bash scripts/reproduce_all.sh`. |
| Tests | `python -m pytest -q tests`. |
