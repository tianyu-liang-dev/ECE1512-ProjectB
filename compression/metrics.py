"""Per-image RGB PSNR and SSIM for the compression experiments, written from first principles.

Inputs are [B, 3, H, W] tensors in [0, 1]. PSNR uses an MSE floor of 1e-12
(120 dB for identical images), as required by the starter notebook check.
SSIM is identical to restoration/metrics.py: 11x11 Gaussian window,
sigma = 1.5, K1 = 0.01, K2 = 0.03, population moments, reflect padding by
five pixels (the protocol of the course reference implementation).
"""
import numpy as np
import torch
import torch.nn.functional as F

SSIM_WINDOW, SSIM_SIGMA, SSIM_K1, SSIM_K2 = 11, 1.5, 0.01, 0.03


def _metric_inputs(pred, target):
    if pred.shape != target.shape or pred.ndim != 4 or pred.shape[1] != 3:
        raise ValueError('Expected matching [B,3,H,W] RGB tensors')
    if pred.device != target.device:
        raise ValueError('Prediction and target must be on the same device')
    return pred.float(), target.float()


def psnr_per_image(pred, target):
    pred, target = _metric_inputs(pred, target)
    mse = (pred - target).square().flatten(1).mean(1)
    return -10.0 * mse.clamp_min(1e-12).log10()


def _gaussian_window(device, dtype):
    coords = torch.arange(SSIM_WINDOW, device=device, dtype=dtype) - (SSIM_WINDOW - 1) / 2
    g = torch.exp(-(coords ** 2) / (2 * SSIM_SIGMA ** 2))
    g = g / g.sum()
    return torch.outer(g, g)


def ssim_per_image(pred, target, border='reflect'):
    pred, target = _metric_inputs(pred, target)
    if min(pred.shape[-2:]) < SSIM_WINDOW:
        raise ValueError('SSIM requires images at least 11x11 pixels')
    if border == 'reflect':
        pad = (SSIM_WINDOW - 1) // 2
        pred = F.pad(pred, (pad,) * 4, mode='reflect')
        target = F.pad(target, (pad,) * 4, mode='reflect')
    elif border != 'valid':
        raise ValueError("border must be 'reflect' or 'valid'")
    window = _gaussian_window(pred.device, pred.dtype).expand(3, 1, SSIM_WINDOW, SSIM_WINDOW).contiguous()
    mean = lambda t: F.conv2d(t, window, groups=3)  # noqa: E731
    mu_x, mu_y = mean(pred), mean(target)
    var_x = (mean(pred * pred) - mu_x ** 2).clamp_min(0)
    var_y = (mean(target * target) - mu_y ** 2).clamp_min(0)
    cov = mean(pred * target) - mu_x * mu_y
    c1, c2 = SSIM_K1 ** 2, SSIM_K2 ** 2
    ssim = ((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2))
    return ssim.flatten(1).mean(1)


def array_ssim(original, reconstruction):
    """SSIM of two HxWx3 float arrays in [0, 1] (used by comparison.py)."""
    a = torch.from_numpy(np.array(original, dtype=np.float32, copy=True)).permute(2, 0, 1)[None]
    b = torch.from_numpy(np.array(reconstruction, dtype=np.float32, copy=True)).permute(2, 0, 1)[None]
    return float(ssim_per_image(b, a)[0])
