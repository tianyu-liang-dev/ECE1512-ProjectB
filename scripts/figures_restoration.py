"""Figures for Part 1 (JPEG restoration). Reads results/restoration/*, writes figures/restoration_*.png."""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'restoration'))
from plot_style import COL, COLORS, PAGE, plt, save, setup  # noqa: E402
from evaluate import load_checkpoint  # noqa: E402
from metrics import psnr, ssim_per_image  # noqa: E402

RES = ROOT / 'results' / 'restoration'
FIG = ROOT / 'figures'
CKPT = ROOT / 'checkpoints' / 'restoration'
TEST = ROOT / 'data' / 'data_1um_bicubic' / 'test'
RUBRIC_Q = [10, 15, 20, 25, 30]


def selected_model():
    return json.loads((RES / 'selection.json').read_text())['selected']


def quality_curves(summary, model):
    fig, axes = plt.subplots(1, 3, figsize=(PAGE, 1.9))
    j = summary[summary.method == 'JPEG'].sort_values('quality')
    m = summary[summary.method == model].sort_values('quality')
    for ax, key, label in [(axes[0], 'psnr', 'PSNR (dB)'), (axes[1], 'ssim', 'SSIM')]:
        ax.plot(j.quality, j[key], 'o-', color=COLORS['jpeg'], label='JPEG (decoded)')
        ax.plot(m.quality, m[key], 's-', color=COLORS['cnn'], label='JPEG + residual CNN')
        ax.set(xlabel='JPEG quality factor $Q$', ylabel=label)
        ax.axvspan(10, 30, color='#eeeeee', zorder=0, lw=0)
    axes[0].legend(loc='lower right')
    seeds = summary[summary.method.str.startswith('main_s')]
    ax = axes[2]
    for name, g in seeds.groupby('method'):
        g = g.sort_values('quality')
        ax.plot(g.quality, g.dpsnr, '-', color=COLORS['cnn'], alpha=0.35, lw=0.8)
    ax.errorbar(m.quality, m.dpsnr, yerr=m.dpsnr_std, fmt='s-', color=COLORS['cnn'], capsize=2, lw=1.2,
                label='seed 42: mean $\\pm$ 1 s.d. over images (not a CI)\n(thin lines: seeds 43, 44)')
    ax.axvspan(10, 30, color='#eeeeee', zorder=0, lw=0)
    ax.axhline(0, color='k', lw=0.5)
    ax.set(xlabel='JPEG quality factor $Q$', ylabel='$\\Delta$PSNR over JPEG (dB)')
    ax.legend(loc='upper center', fontsize=6)
    ax.set_ylim(0, 4.4)
    fig.tight_layout(w_pad=1.0)
    save(fig, FIG / 'restoration_quality_curves.png')


def load_crop(name, size=256):
    with Image.open(TEST / name) as im:
        im = im.convert('RGB')
        w, h = im.size
        l, t = (w - size) // 2, (h - size) // 2
        return np.asarray(im.crop((l, t, l + size, t + size)))


def jpeg(a, q):
    b = io.BytesIO()
    Image.fromarray(a).save(b, format='JPEG', quality=q, subsampling=0, optimize=False)
    n = b.tell()
    return np.asarray(Image.open(io.BytesIO(b.getvalue())).convert('RGB')), n


def gradient_energy(a):
    g = a.astype(np.float64).mean(-1)
    return float(np.mean(np.abs(np.diff(g, axis=0))) + np.mean(np.abs(np.diff(g, axis=1))))


@torch.no_grad()
def qualitative(per_image, model_name, q=10, rows=(0, 1, 2)):
    """Three test images chosen by a rule on the clean image only (lowest, median and
    highest gradient energy), shown at quality q with a fixed central zoom."""
    names = sorted(per_image.image.unique())
    energy = pd.Series({n: gradient_energy(load_crop(n)) for n in names}).sort_values()
    picks = [energy.index[0], energy.index[len(energy) // 2], energy.index[-1]]
    labels = ['smoothest', 'median gradient', 'most textured']
    all_picks, all_labels = picks, labels
    picks, labels = [picks[r] for r in rows], [labels[r] for r in rows]
    model, _ = load_checkpoint(CKPT / model_name / 'best.pt', 'cpu')
    fig, axes = plt.subplots(len(rows), 6, figsize=(PAGE, 0.25 + 1.25 * len(rows)), squeeze=False,
                             gridspec_kw=dict(wspace=0.04, hspace=0.32))
    z0, zs = 96, 64
    for r, (n, lab) in enumerate(zip(picks, labels)):
        x = load_crop(n)
        y, nbytes = jpeg(x, q)
        xt = torch.from_numpy(x).permute(2, 0, 1)[None].float() / 255
        yt = torch.from_numpy(y).permute(2, 0, 1)[None].float() / 255
        rt = (model(yt).clamp(0, 1) * 255).round() / 255  # 8-bit output, as in evaluate_test.py
        rr = (rt[0].permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)
        pj, pr = psnr(yt, xt).item(), psnr(rt, xt).item()
        sj, sr = ssim_per_image(yt, xt).item(), ssim_per_image(rt, xt).item()
        ej = np.abs(y.astype(float) - x).mean(-1)
        er = np.abs(rr.astype(float) - x).mean(-1)
        vmax = np.percentile(ej, 99.5)
        crop = lambda a: a[z0:z0 + zs, z0:z0 + zs]  # noqa: E731
        panels = [(x, f'clean: {lab}'), (crop(x), 'clean (zoom)'),
                  (crop(y), f'JPEG Q{q}, {8 * nbytes / 65536:.2f} bpp\n{pj:.2f} dB / {sj:.3f}'),
                  (crop(rr), f'restored (same bits)\n{pr:.2f} dB / {sr:.3f}'),
                  (crop(ej), '|error| JPEG'), (crop(er), '|error| restored')]
        for c, (img, title) in enumerate(panels):
            ax = axes[r, c]
            if img.ndim == 2:
                ax.imshow(img, cmap='magma', vmin=0, vmax=vmax, interpolation='nearest')
            else:
                ax.imshow(img, interpolation='nearest')
            if c == 0:
                ax.add_patch(plt.Rectangle((z0, z0), zs, zs, fill=False, ec='white', lw=0.8))
            ax.set_title(title, fontsize=6.6, pad=2)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
    save(fig, FIG / ('restoration_examples.png' if q == 10 else f'restoration_examples_q{q}.png'))
    if q == 10:
        (RES / 'qualitative_picks.json').write_text(json.dumps(dict(zip(all_labels, all_picks)), indent=2))
    return energy


def gain_vs_texture(per_image, model_name, energy):
    """Post-hoc: per-image PSNR gain at Q=10 and Q=30 against clean-image gradient energy."""
    fig, ax = plt.subplots(figsize=(COL, 2.1))
    jp = per_image[per_image.method == 'JPEG'].set_index(['image', 'quality'])
    md = per_image[per_image.method == model_name].set_index(['image', 'quality'])
    out = {}
    for q, color in [(10, COLORS['cnn']), (30, COLORS['dnn2'])]:
        d = (md.xs(q, level='quality').psnr - jp.xs(q, level='quality').psnr)
        e = energy.reindex(d.index)
        ax.scatter(e, d, s=2, alpha=0.35, color=color, lw=0, label=f'Q = {q} (post hoc)')
        out[q] = float(np.corrcoef(e, d)[0, 1])
    ax.axhline(0, color='k', lw=0.5)
    ax.set(xlabel='gradient energy of clean crop (8-bit levels)', ylabel='$\\Delta$PSNR (dB)')
    leg = ax.legend(markerscale=4, loc='upper right')
    save(fig, FIG / 'restoration_gain_vs_texture.png')
    return out


def main():
    setup()
    summary = pd.read_csv(RES / 'summary.csv')
    per_image = pd.read_csv(RES / 'per_image.csv.gz')
    model = selected_model()
    quality_curves(summary, model)
    energy = qualitative(per_image, model)
    qualitative(per_image, model, q=30, rows=(1,))
    corr = gain_vs_texture(per_image, model, energy)
    (RES / 'posthoc_texture_correlation.json').write_text(json.dumps(
        {f'pearson_r_q{q}': r for q, r in corr.items()}, indent=2))
    print('figures written; texture correlation', corr)


if __name__ == '__main__':
    main()
