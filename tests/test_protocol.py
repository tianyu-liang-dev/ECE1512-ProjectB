"""Checks of the evaluation protocol helpers (no dataset needed)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


SHARED = ('model', 'metrics', 'train', 'evaluate', 'data', 'dataset')


def _load(name, path):
    """Import a script with its own folder first on sys.path; restoration/ and
    compression/ both define model.py, metrics.py and train.py."""
    folder = str((ROOT / path).parent)
    saved = {k: sys.modules.pop(k) for k in SHARED if k in sys.modules}
    sys.path.insert(0, folder)
    try:
        spec = importlib.util.spec_from_file_location(name, ROOT / path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(folder)
        for k in SHARED:
            sys.modules.pop(k, None)
        sys.modules.update(saved)
    return module


def test_slide_names_are_parsed_consistently():
    gpu_data = _load('gpu_data_t', 'compression/gpu_data.py')
    holdout = _load('slide_holdout', 'scripts/slide_holdout.py')
    for name in ['000001_BY73.png_crop_324.png', '001539_P2.png_crop_3.png', '000002_BC38_R04.png_crop_285.png']:
        assert gpu_data.slide_of(name) == holdout.slide_of(name)
    assert gpu_data.slide_of('000002_BC38_R04.png_crop_285.png') == 'BC38.png'


def test_cluster_bootstrap_is_wider_for_correlated_crops():
    ev = _load('evaluate_test', 'restoration/evaluate_test.py')
    rng = np.random.default_rng(1)
    clusters = np.repeat(np.arange(40), 25)
    slide_effect = rng.normal(0, 1, 40)[clusters]
    values = slide_effect + rng.normal(0, 0.2, clusters.size)
    naive = 1.96 * values.std(ddof=1) / np.sqrt(values.size)
    assert ev.cluster_bootstrap_halfwidth(values, clusters) > 2 * naive


def test_warm_start_key_ignores_lambda_and_quantizer():
    train = _load('codec_train_t', 'compression/train.py')
    base = dict(train.DEFAULTS)
    other = dict(base, rate_weight=0.1, model=dict(base['model'], straight_through=False))
    assert train.warm_start_key(base)[0] == train.warm_start_key(other)[0]
    assert train.warm_start_key(base)[0] != train.warm_start_key(dict(base, seed=1513))[0]
    k64 = dict(base, model=dict(base['model'], codebook_size=64))
    assert train.warm_start_key(base)[0] != train.warm_start_key(k64)[0]


def test_warm_start_divergence_check():
    train = _load('codec_train_t', 'compression/train.py')
    assert train.warm_start_ok(dict(training_mse=[0.008, 0.0014, 0.001]))
    assert not train.warm_start_ok(dict(training_mse=[0.0075, 0.099, 0.2025]))
    assert not train.warm_start_ok(dict(training_mse=[0.008, float('nan'), 0.001]))


def test_bd_rate_recovers_a_known_rate_factor():
    agg = _load('aggregate_results', ROOT / 'scripts' / 'aggregate_results.py')
    psnr = np.linspace(24, 34, 6)
    rate = np.exp((psnr - 20) / 4)  # any smooth monotone curve
    value, lo, hi = agg.bd_rate(rate, psnr, 0.7 * rate, psnr)
    assert abs(value - (-30.0)) < 1e-6 and lo == 24 and hi == 34
    r, q = agg.monotone([0.1, 0.2, 0.15, 0.4], [20, 25, 26, 24])
    assert list(r) == [0.1, 0.15] and list(q) == [20, 26]  # sorted by rate, dominated points dropped
    assert abs(agg.rate_at(22.5, [0.1, 0.4], [20, 25]) - np.exp(np.interp(22.5, [20, 25], np.log([0.1, 0.4])))) < 1e-12
