"""Copy the Part 2 training records into checkpoints/compression/<run>/.

For every finished run: config.json, warmup.json, resources.json, history.csv.
For the runs listed in WEIGHTS also best_arithmetic.pt (model weights plus the
context tables fitted on training images), so their bitstreams and test
results can be re-verified without retraining:
    python compression/evaluate_codec.py checkpoints/compression/<run> --out results/reverify
(best_arithmetic.pt holds the same state as the selected best.pt plus the tables.)
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'runs' / 'compression'
DEST = ROOT / 'checkpoints' / 'compression'
WEIGHTS = ['L2_K256_st_lam1e-2', 'L2_K256_st_lam1e-2_seed1513', 'L2_K256_st_lam1e-2_seed1514',
           'L2_K256_st_lam1e-3', 'L2_K256_st_lam3e-3', 'L2_K256_st_lam3e-2', 'L2_K256_st_lam1e-1',
           'L1_K256_st_lam1e-2', 'L1_K256_st_lam0', 'L1_K256_st_lam3e-3', 'L1_K256_st_lam3e-2',
           # ablation and robustness runs used in the figures and the slide-held-out check
           'L2_K256_st_lam0', 'L2_K16_st_lam1e-2', 'L2_K1024_st_lam1e-2', 'L2_K256_soft_lam1e-2',
           'L2_K256_soft_lam1e-2_tauend001', 'L2_K256_soft_lam0', 'L2_K256_st_norelax_lam1e-2', 'L2_K256_st_lam1e-2_holdout',
           'L2_K16_st_lam0', 'L2_K64_st_lam0', 'L2_K64_st_lam1e-2', 'L2_K1024_st_lam0',
           'L2_K256_soft_lam1e-3', 'L2_K256_st_norelax_lam1e-1']


def main():
    copied = 0
    for run in sorted(RUNS.iterdir()):
        if run.name.startswith('_') or not (run / 'resources.json').exists():
            continue
        out = DEST / run.name
        out.mkdir(parents=True, exist_ok=True)
        files = ['config.json', 'warmup.json', 'resources.json', 'history.csv']
        if run.name in WEIGHTS:
            files += ['best_arithmetic.pt']
        for f in files:
            if (run / f).exists():
                shutil.copy2(run / f, out / f)
                copied += (run / f).stat().st_size
    print(f'copied {copied / 2**20:.1f} MiB into {DEST.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
