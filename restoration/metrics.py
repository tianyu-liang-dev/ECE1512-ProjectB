"""RGB PSNR and SSIM written from first principles (no image-quality libraries).

Both functions take tensors shaped [B, 3, H, W] with values in [0, 1].

PSNR: 10 log10(MAX^2 / MSE). The MSE is averaged over the channels and pixels
of each image separately, so a batch returns one value per image.

SSIM (Wang et al., 2004): local means, variances and covariance are computed
with an 11x11 Gaussian window (sigma = 1.5) on each RGB channel separately,
with C1 = (0.01 L)^2, C2 = (0.03 L)^2 and L = 1. Variances are population
(biased) moments, clipped at zero against round-off.

Border handling. The default ``border='reflect'`` pads each image by five
pixels with reflection and averages the full-size SSIM map. This is what the
course reference (TorchMetrics, used by the starter code and its notebook
check) computes. ``border='valid'`` keeps only windows that lie fully inside
the image, as in the original MATLAB implementation. The starter notebook
text describes the second rule but checks against the first; the two differ by
about 1e-4 on 256x256 crops (see tests/test_metrics.py). All reported numbers
use the default.
"""
import torch
import torch.nn.functional as F

SSIM_WINDOW = 11
SSIM_SIGMA = 1.5
SSIM_K1, SSIM_K2 = 0.01, 0.03


def psnr(pred, target, data_range=1.0):
    """One PSNR value (dB) per image; the MSE floor 1e-10 caps identical images at 100 dB."""
    mse = torch.mean((pred.float() - target.float()) ** 2, dim=(1, 2, 3))
    return 10.0 * torch.log10((data_range ** 2) / torch.clamp(mse, min=1e-10))


def gaussian_window(size=SSIM_WINDOW, sigma=SSIM_SIGMA, device=None, dtype=torch.float32):
    coords = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return torch.outer(g, g)


def ssim_map(pred, target, data_range=1.0, border='reflect'):
    """Per-pixel, per-channel SSIM map [B, C, H', W']."""
    pred, target = pred.float(), target.float()
    if pred.shape != target.shape or pred.ndim != 4:
        raise ValueError('Expected matching [B,C,H,W] tensors')
    if min(pred.shape[-2:]) < SSIM_WINDOW:
        raise ValueError('SSIM needs images of at least 11x11 pixels')
    if border not in ('reflect', 'valid'):
        raise ValueError("border must be 'reflect' or 'valid'")
    if border == 'reflect':
        pad = (SSIM_WINDOW - 1) // 2
        pred = F.pad(pred, (pad, pad, pad, pad), mode='reflect')
        target = F.pad(target, (pad, pad, pad, pad), mode='reflect')
    channels = pred.shape[1]
    window = gaussian_window(device=pred.device, dtype=pred.dtype)
    window = window.expand(channels, 1, SSIM_WINDOW, SSIM_WINDOW).contiguous()

    def local_mean(t):
        return F.conv2d(t, window, groups=channels)

    mu_x, mu_y = local_mean(pred), local_mean(target)
    var_x = torch.clamp(local_mean(pred * pred) - mu_x ** 2, min=0.0)
    var_y = torch.clamp(local_mean(target * target) - mu_y ** 2, min=0.0)
    cov_xy = local_mean(pred * target) - mu_x * mu_y
    c1 = (SSIM_K1 * data_range) ** 2
    c2 = (SSIM_K2 * data_range) ** 2
    return ((2 * mu_x * mu_y + c1) * (2 * cov_xy + c2)) / (
        (mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2))


def ssim_per_image(pred, target, data_range=1.0, border='reflect'):
    """Return [B] SSIM, averaged over RGB channels and map positions."""
    return ssim_map(pred, target, data_range, border).flatten(1).mean(1)


def batch_ssim(pred, target):
    """Mean RGB SSIM of a batch (scalar tensor), as used by the training loop."""
    return ssim_per_image(pred, target).mean()
