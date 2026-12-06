"""Our PSNR/SSIM against closed forms and against an independent reference (TorchMetrics)."""
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


restoration_metrics = _load(ROOT / 'restoration' / 'metrics.py', 'restoration_metrics')
compression_metrics = _load(ROOT / 'compression' / 'metrics.py', 'compression_metrics')


def test_psnr_closed_form():
    zeros = torch.zeros(2, 3, 16, 16)
    torch.testing.assert_close(restoration_metrics.psnr(zeros, torch.full_like(zeros, 0.1)), torch.full((2,), 20.0))
    torch.testing.assert_close(restoration_metrics.psnr(zeros, zeros), torch.full((2,), 100.0))
    torch.testing.assert_close(compression_metrics.psnr_per_image(zeros, zeros), torch.full((2,), 120.0))


def test_psnr_is_per_image():
    x = torch.rand(2, 3, 16, 16)
    y = x.clone()
    y[1] += 0.05
    out = compression_metrics.psnr_per_image(y.clamp(0, 1), x)
    assert out[0] == 120.0 and out[1] < 40


def test_ssim_identity_and_bounds():
    x = torch.rand(3, 3, 32, 32)
    torch.testing.assert_close(restoration_metrics.ssim_per_image(x, x), torch.ones(3))
    s = restoration_metrics.ssim_per_image(torch.rand_like(x), x)
    assert (s < 0.2).all() and (s > -1).all()


@pytest.mark.parametrize('shape', [(4, 3, 64, 64), (2, 3, 19, 23), (2, 3, 256, 256)])
def test_ssim_matches_reference(shape):
    tm = pytest.importorskip('torchmetrics.functional.image')
    g = torch.Generator().manual_seed(0)
    x = torch.rand(shape, generator=g)
    y = (x + 0.1 * torch.randn(shape, generator=g)).clamp(0, 1)
    ref = tm.structural_similarity_index_measure(y, x, data_range=1.0, reduction='none')
    torch.testing.assert_close(restoration_metrics.ssim_per_image(y, x), ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(compression_metrics.ssim_per_image(y, x), ref, rtol=1e-5, atol=1e-6)


def test_valid_border_differs_slightly():
    g = torch.Generator().manual_seed(1)
    x = torch.rand(2, 3, 256, 256, generator=g)
    y = (x + 0.05 * torch.randn(x.shape, generator=g)).clamp(0, 1)
    a = restoration_metrics.ssim_per_image(y, x)
    b = restoration_metrics.ssim_per_image(y, x, border='valid')
    assert (a - b).abs().max() < 1e-3
