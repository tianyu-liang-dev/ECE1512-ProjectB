"""Figures for Part 2 (learned compression) and the JPEG comparison.

Reads results/compression/{codec_runs.csv, jpeg/summary_crop256.csv, codec/*}, the
Part 1 summary, and run histories in checkpoints/compression/*/history.csv.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'compression'))
from plot_style import COL, COLORS, PAGE, plt, save, setup  # noqa: E402

RES = ROOT / 'results' / 'compression'
FIG = ROOT / 'figures'
CK = ROOT / 'checkpoints' / 'compression'


def lam_label(x):
    return '0' if x == 0 else f'{x:.0e}'.replace('e-0', 'e-')


def main_curve(runs, levels):
    """The lambda sweep (K=256, straight-through, relaxed rate, seed 1512), sorted by rate."""
    d = runs[(runs.levels == levels) & (runs.K == 256) & (runs.quantizer == 'straight-through')
             & runs.rate_relaxation & (runs.seed == 1512) & ~runs.run.str.contains('tauend')]
    return d.sort_values('bpp')


def dominated(d, rate='bpp', metric='psnr'):
    """Points of a sweep with both a higher rate and a lower metric than another point."""
    return np.array([((d[rate] < r[rate]) & (d[metric] > r[metric])).any() for _, r in d.iterrows()])


def rd_figure(runs, jpeg, resto, other=None):
    fig, axes = plt.subplots(1, 2, figsize=(PAGE, 2.55))
    base = jpeg[jpeg.setting == 'baseline'].sort_values('bpp_file')
    s420 = jpeg[jpeg.setting == 'subsampled420'].sort_values('bpp_file')
    for ax, key, ylabel in [(axes[0], 'psnr', 'PSNR (dB)'), (axes[1], 'ssim', 'SSIM')]:
        ax.plot(base.bpp_file, base[key], '-', color=COLORS['jpeg'], marker='o', ms=2.5,
                label='JPEG 4:4:4, whole file')
        ax.plot(base.bpp_payload, base[key], '--', color=COLORS['jpeg'], lw=1.0,
                label='JPEG 4:4:4, scan data only')
        ax.plot(s420.bpp_file, s420[key], ':', color=COLORS['grey'], lw=1.2,
                label='JPEG 4:2:0 + optimized Huffman, whole file')
        if other is not None:
            for setting, label, mk, ls in [('webp', 'WebP, whole file', 'x', '-'),
                                           ('jpeg2000', 'JPEG 2000, whole file', '+', '-.')]:
                o = other[other.setting == setting].sort_values('bpp_file')
                ax.plot(o.bpp_file, o[key], ls, color='#8a8a8a', lw=0.9, marker=mk, ms=3, label=label)
        r = resto.sort_values('bpp')
        ax.plot(r.bpp, r[key], '-', color=COLORS['cnn'], marker='s', ms=3,
                label='JPEG 4:4:4 + residual CNN (Part 1), whole file')
        for lv, color, mk in [(2, COLORS['dnn'], 'D'), (1, COLORS['dnn2'], '^')]:
            c = main_curve(runs, lv)
            if not len(c):
                continue
            off = dominated(c)
            k = c[~off]
            ax.plot(k.bpp_stream, k[key], '-', color=color, marker=mk, ms=3.5,
                    label=f'VQ codec, {2 ** lv}$\\times$ down-sampling, complete stream')
            ax.plot(k.bpp, k[key], '--', color=color, lw=1.0,
                    label=f'VQ codec, {2 ** lv}$\\times$ down-sampling, index payload only')
            if off.any():
                ax.plot(c[off].bpp_stream, c[off][key], ls='', marker=mk, ms=3.5, mfc='none', color=color)
        ax.set(xlabel='bits per pixel', ylabel=ylabel, xscale='log', xlim=(0.05, 2.2))
        ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2])
        ax.set_xticklabels(['0.05', '0.1', '0.2', '0.5', '1', '2'])
    axes[0].set_ylim(19, 35.5)
    axes[1].set_ylim(0.5, 0.96)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, bbox_to_anchor=(0.5, 1.0), fontsize=6.1)
    fig.tight_layout(w_pad=1.5)
    save(fig, FIG / 'compression_rd.png')


def ablation_figure(runs):
    fig, axes = plt.subplots(1, 3, figsize=(PAGE, 3.5))
    ref = main_curve(runs, 2)
    off = dominated(ref)
    base = (runs.levels == 2) & (runs.seed == 1512)
    for ax in axes:
        ax.plot(ref[~off].bpp, ref[~off].psnr, '-', color='#bbbbbb', lw=1.0, marker='o', ms=2.5,
                label='$\\lambda$ sweep (K=256, ST, relaxed)', zorder=1)
        ax.plot(ref[off].bpp, ref[off].psnr, ls='', marker='o', mfc='none', color='#bbbbbb', ms=2.5, zorder=1)
        ax.set(xlabel='bits per pixel (index payload)', ylabel='PSNR (dB)')
    # (a) codebook size, with and without rate pressure
    for lam, color, mk in [(0.0, COLORS['dnn2'], 'o'), (1e-2, COLORS['dnn'], 'D')]:
        k = runs[base & (runs.rate_weight == lam) & (runs.quantizer == 'straight-through')
                 & runs.rate_relaxation].sort_values('K')
        axes[0].plot(k.bpp, k.psnr, '-', color=color, marker=mk, ms=3.5, label=f'K sweep, $\\lambda$={lam_label(lam)}')
        offset = (4, -9) if lam == 0 else (-13, 5)
        for _, r in k.iterrows():
            axes[0].annotate(f'{r.K}', (r.bpp, r.psnr), xytext=offset, textcoords='offset points',
                             fontsize=5.8, color=color)
    axes[0].set_title('(a) codebook size K', fontsize=7.5)
    # (b) what the decoder sees during training: hard codewords (ST) or soft mixtures (soft)
    soft_runs = runs[base & (runs.K == 256) & runs.rate_relaxation]
    groups = [('ST', soft_runs[(soft_runs.quantizer == 'straight-through') & soft_runs.rate_weight.isin([1e-3, 1e-2])],
               COLORS['dnn'], 'D', 'soft mixture (diagnostic)'),
              ('soft', soft_runs[(soft_runs.quantizer == 'soft') & soft_runs.rate_weight.isin([1e-3, 1e-2]) & ~soft_runs.run.str.contains('tauend')],
               COLORS['red'], 'v', 'soft mixture (training path)'),
              ('soft, $\\tau_\\mathrm{end}$=0.01$\\tau_0$ (post hoc)', soft_runs[soft_runs.run.str.contains('tauend')],
               COLORS['yellow'], 's', 'soft mixture (training path)')]
    for lab, d, color, mk, soft_lab in groups:
        if not len(d):
            continue
        axes[1].plot(d.bpp, d.psnr, color=color, marker=mk, ms=4, ls='', label=f'{lab}: hard decode')
        axes[1].plot(d.bpp, d.soft_psnr, ls='', marker=mk, mfc='none', color=color, ms=4,
                     label=f'{lab}: {soft_lab}')
        for _, r in d.iterrows():
            axes[1].plot([r.bpp, r.bpp], [r.psnr, r.soft_psnr], color=color, lw=0.6)
    axes[1].set_title('(b) decoder input in training: hard (ST) or soft', fontsize=7.5)
    axes[1].set_ylim(14, 34)
    # (c) rate relaxation on/off: without relaxation the rate gradient never reaches
    # the encoder, so lambda cannot move the operating point (points, not a sweep).
    d = runs[base & (runs.K == 256) & (runs.quantizer == 'straight-through') & ~runs.rate_relaxation]
    axes[2].plot(d.bpp, d.psnr, ls='', marker='x', color=COLORS['red'], ms=5,
                 label='hard-index rate (no relaxation)')
    if len(d):
        lams = ' and '.join(lam_label(v) for v in sorted(d.rate_weight))
        axes[2].annotate(f'$\\lambda$={lams}', (d.bpp.mean(), d.psnr.mean()), xytext=(-75, -2),
                         textcoords='offset points', fontsize=5.8, color=COLORS['red'],
                         arrowprops=dict(arrowstyle='-', color=COLORS['red'], lw=0.5))
    for _, r in ref.iterrows():
        if r.rate_weight in (1e-1, 3e-2, 1e-2, 3e-3):
            axes[2].annotate(f'$\\lambda$={lam_label(r.rate_weight)}', (r.bpp, r.psnr), xytext=(5, -7),
                             textcoords='offset points', fontsize=5.6, color='#888888')
    axes[2].set_xlim(0.06, 0.42)
    axes[2].set_ylim(22.8, 30.6)
    axes[2].set_title('(c) rate gradient to the encoder', fontsize=7.5)
    for ax in axes:
        ax.legend(fontsize=6.3, loc='upper center', bbox_to_anchor=(0.5, -0.24), ncol=1, frameon=False)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.93, bottom=0.50, wspace=0.3)
    save(fig, FIG / 'compression_ablations.png')


def gap_figure():
    """Validation curves of the reference ST run and the soft-reconstruction runs.
    Dotted: the training loss expressed as PSNR (computed on what the decoder saw in
    training: hard codewords for ST, soft mixtures for the soft runs)."""
    fig, axes = plt.subplots(1, 3, figsize=(PAGE, 3.8))
    runs = [('L2_K256_st_lam1e-2', COLORS['dnn'], 'ST', 'soft mixture (diagnostic)'),
            ('L2_K256_soft_lam1e-2', COLORS['red'], 'soft', 'soft mixture (training path)'),
            ('L2_K256_soft_lam1e-2_tauend001', COLORS['yellow'], 'soft, $\\tau_\\mathrm{end}$=0.01$\\tau_0$', 'soft mixture')]
    for name, color, lab, soft_lab in runs:
        p = CK / name / 'history.csv'
        if not p.exists():
            if 'tauend' in name:
                continue
            raise FileNotFoundError(f'{p} missing: run scripts/collect_checkpoints.py first')
        h = pd.read_csv(p)
        axes[0].plot(h.epoch, h.val_psnr, '-', color=color, label=f'{lab}: hard decode')
        axes[0].plot(h.epoch, h.val_soft_psnr, '--', color=color, label=f'{lab}: {soft_lab}')
        axes[0].plot(h.epoch, 10 * np.log10(1 / h.train_mse), ':', color=color, lw=1.0,
                     label=f'{lab}: training loss (as PSNR)')
        axes[1].plot(h.epoch, h.val_estimated_bpp, '-', color=color, label=f'{lab}: hard-index rate')
        axes[1].plot(h.epoch, h.val_soft_bpp, '--', color=color, label=f'{lab}: soft rate')
        axes[2].plot(h.epoch, h.val_max_probability, '-', color=color, label=lab)
    axes[0].set(xlabel='epoch', ylabel='PSNR (dB)')
    axes[1].set(xlabel='epoch', ylabel='estimated bpp (validation)')
    axes[2].set(xlabel='epoch', ylabel='mean max$_k\\,p_{ik}$ (validation)')
    axes[0].set_ylim(0, 37)
    axes[1].set_ylim(0, 0.62)
    for ax in axes:
        ax.legend(fontsize=6.3, loc='upper center', bbox_to_anchor=(0.5, -0.24), ncol=1, frameon=False)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.93, bottom=0.50, wspace=0.3)
    save(fig, FIG / 'compression_train_eval_gap.png')


def coder_figure(runs):
    d = main_curve(runs, 2)
    d = d[d.rate_weight > 0].copy()
    d['bpp_order0'] = d.index_entropy_bits / (2 ** d.levels) ** 2
    cols = [('bpp_estimated', 'learned prior (training rate model)'),
            ('bpp_order0', 'order-0 entropy of test indices (oracle)'),
            ('bpp_fixed', 'fixed-length $\\log_2 K$'), ('bpp_zlib', 'zlib'),
            ('bpp_arith_prior', 'arithmetic, left ctx, start = prior'),
            ('bpp_arith_left', 'arithmetic, left ctx, start = train counts'),
            ('bpp_arith_up', 'arithmetic, up ctx, start = train counts')]
    colors = ['#bbbbbb', '#888888', COLORS['grey'], COLORS['jpeg'], COLORS['yellow'], COLORS['dnn'], COLORS['dnn2']]
    fig, ax = plt.subplots(figsize=(COL, 2.0))
    x = np.arange(len(d))
    w = 0.115
    for i, ((c, lab), col) in enumerate(zip(cols, colors)):
        ax.bar(x + (i - 3) * w, d[c], width=w * 0.92, color=col, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels([f'$\\lambda$={lam_label(v)}' for v in d.rate_weight])
    ax.set(ylabel='bits per pixel', ylim=(0, 0.8))
    ax.legend(fontsize=5.0, ncol=2, loc='upper left')
    save(fig, FIG / 'compression_entropy_coders.png')


def usage_figure(runs):
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    d = main_curve(runs, 2)
    cmap = plt.get_cmap('Blues')
    for i, (_, r) in enumerate(d.sort_values('rate_weight').iterrows()):
        c = np.load(RES / 'codec' / f'{r.run}_crop256_index_counts.npy')
        p = np.sort(c / c.sum())[::-1]
        ax.plot(np.arange(1, len(p) + 1), p, color=cmap(0.35 + 0.65 * i / max(len(d) - 1, 1)),
                label=f'$\\lambda$={lam_label(r.rate_weight)}: {r.codewords_used} used, H={r.index_entropy_bits:.2f} b')
    ax.set(xscale='log', yscale='log', xlabel='codeword rank', ylabel='index frequency (test)')
    ax.legend(fontsize=5.5)
    save(fig, FIG / 'compression_codebook_usage.png')


REFERENCE = 'L2_K256_st_lam1e-2'


def _to8(t):
    return (t.clamp(0, 1)[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)


def codec_examples():
    """Reconstruction examples on the three test crops picked for Part 1 (rule on the
    clean image only: smoothest, median and most textured). For each crop: the
    reference codec's decoded bitstream; JPEG 4:4:4 at the smallest file whose PSNR
    reaches the codec's; and JPEG 4:2:0 + optimized Huffman with the file size
    closest to the codec's complete stream."""
    from PIL import Image
    from codec import compress, decompress, payload_size
    from engine import load_checkpoint
    from jpeg_baseline import encode
    from metrics import psnr_per_image, ssim_per_image
    from quantize import soft_quantize
    picks = json.loads((ROOT / 'results' / 'restoration' / 'qualitative_picks.json').read_text())
    model, _ = load_checkpoint(CK / REFERENCE / 'best_arithmetic.pt', soft_quantize, 'cpu')
    test = ROOT / 'data' / 'data_1um_bicubic' / 'test'
    fig, axes = plt.subplots(3, 5, figsize=(PAGE, 4.8), gridspec_kw=dict(wspace=0.06, hspace=0.5))
    z0, zs = 96, 64
    crop = lambda a: a[z0:z0 + zs, z0:z0 + zs]  # noqa: E731
    score = lambda a, x: (float(psnr_per_image(torch.from_numpy(a).permute(2, 0, 1)[None].float() / 255, x)[0]),  # noqa: E731
                          float(ssim_per_image(torch.from_numpy(a).permute(2, 0, 1)[None].float() / 255, x)[0]))
    record = {}
    for r, (label, name) in enumerate(picks.items()):
        with Image.open(test / name) as im:
            a = np.asarray(im.convert('RGB'))
        h, w = a.shape[:2]
        a = np.ascontiguousarray(a[(h - 256) // 2:(h + 256) // 2, (w - 256) // 2:(w + 256) // 2])
        x = torch.from_numpy(a).permute(2, 0, 1)[None].float() / 255
        with torch.no_grad():
            stream = compress(model, x)
            dec = _to8(decompress(model, stream))
        pc, sc = score(dec, x)
        pay, full = 8 * payload_size(stream) / 65536, 8 * len(stream) / 65536
        matched = None
        for q in range(1, 101):
            rec, nbytes, _, _ = encode(a, q, 'baseline')
            pj, sj = score(rec, x)
            if pj >= pc:
                matched = (q, rec, 8 * nbytes / 65536, pj, sj)
                break
        best = min(((q,) + encode(a, q, 'subsampled420')[:2] for q in range(1, 101)),
                   key=lambda t: abs(8 * t[2] / 65536 - full))
        q2, rec2, n2 = best
        p2, s2 = score(rec2, x)
        record[label] = dict(image=name, codec_psnr=pc, codec_ssim=sc, codec_bpp_payload=pay, codec_bpp_stream=full,
                             jpeg_matched_psnr=dict(quality=matched[0], bpp=matched[2], psnr=matched[3], ssim=matched[4]),
                             jpeg420_matched_bits=dict(quality=q2, bpp=8 * n2 / 65536, psnr=p2, ssim=s2))
        panels = [(a, f'clean ({label})'), (crop(a), 'clean (zoom)'),
                  (crop(dec), f'VQ codec: {full:.3f} bpp stream\n({pay:.3f} bpp payload)\n'
                              f'{pc:.2f} dB, SSIM {sc:.3f}'),
                  (crop(matched[1]), f'JPEG Q{matched[0]} (PSNR $\\geq$ codec)\n{matched[2]:.3f} bpp file\n'
                                     f'{matched[3]:.2f} dB, SSIM {matched[4]:.3f}'),
                  (crop(rec2), f'JPEG 4:2:0 Q{q2} (same size)\n{8 * n2 / 65536:.3f} bpp file\n'
                               f'{p2:.2f} dB, SSIM {s2:.3f}')]
        for c, (img, title) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(img, interpolation='nearest')
            if c == 0:
                ax.add_patch(plt.Rectangle((z0, z0), zs, zs, fill=False, ec='white', lw=0.8))
            ax.set_title(title, fontsize=6.3, pad=2, linespacing=1.1)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
    save(fig, FIG / 'compression_examples.png')
    (RES / 'codec_examples.json').write_text(json.dumps(record, indent=2))


def ablation_examples():
    """The same test crop (the 'median gradient' pick of Part 1) decoded by the
    ablation codecs. Images come from each model's hard (deployed) path, which is
    bit-identical to its decoded bitstream (decode_exact); rate and PSNR are read
    from the per-image evaluation tables."""
    from PIL import Image
    from engine import load_checkpoint
    from quantize import soft_quantize
    picks = json.loads((ROOT / 'results' / 'restoration' / 'qualitative_picks.json').read_text())
    label = [k for k in picks if k.startswith('median')][0]
    name = picks[label]
    with Image.open(ROOT / 'data' / 'data_1um_bicubic' / 'test' / name) as im:
        a = np.asarray(im.convert('RGB'))
    h, w = a.shape[:2]
    a = np.ascontiguousarray(a[(h - 256) // 2:(h + 256) // 2, (w - 256) // 2:(w + 256) // 2])
    x = torch.from_numpy(a).permute(2, 0, 1)[None].float() / 255
    z0, zs = 96, 96
    crop = lambda img: img[z0:z0 + zs, z0:z0 + zs]  # noqa: E731
    panels = [(None, 'clean'),
              ('L2_K256_st_lam1e-1', '$\\lambda$=0.1'), ('L2_K256_st_lam1e-2', '$\\lambda$=0.01 (reference)'),
              ('L2_K256_st_lam1e-3', '$\\lambda$=0.001'),
              ('L2_K16_st_lam1e-2', 'K=16, $\\lambda$=0.01'), ('L2_K1024_st_lam1e-2', 'K=1024, $\\lambda$=0.01'),
              ('L2_K256_soft_lam1e-2', 'soft training, $\\lambda$=0.01 (epoch 1)'),
              ('L2_K256_st_norelax_lam1e-2', 'no relaxation, $\\lambda$=0.01')]
    fig, axes = plt.subplots(2, 4, figsize=(PAGE, 3.9), gridspec_kw=dict(wspace=0.05, hspace=0.36))
    for ax, (run, title) in zip(axes.flat, panels):
        if run is None:
            img, text = a, f'{title}'
        else:
            model, _ = load_checkpoint(CK / run / 'best_arithmetic.pt', soft_quantize, 'cpu')
            model.eval()
            with torch.no_grad():
                img = _to8(model(x)['reconstruction'])
            row = pd.read_csv(RES / 'codec' / f'{run}_crop256_per_image.csv.gz').set_index('image').loc[name]
            text = f'{title}\n{8 * row.payload_bytes / row.pixels:.3f} bpp, {row.psnr:.2f} dB, SSIM {row.ssim:.3f}'
        ax.imshow(crop(img), interpolation='nearest')
        ax.set_title(text, fontsize=6.5, pad=2, linespacing=1.1)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    save(fig, FIG / 'compression_ablation_examples.png')


def main():
    setup()
    runs = pd.read_csv(RES / 'codec_runs.csv')
    jpeg = pd.read_csv(RES / 'jpeg' / 'summary_crop256.csv')
    resto_sum = pd.read_csv(ROOT / 'results' / 'restoration' / 'summary.csv')
    sel = json.loads((ROOT / 'results' / 'restoration' / 'selection.json').read_text())['selected']
    resto = resto_sum[resto_sum.method == sel]
    other = RES / 'other' / 'summary_crop256.csv'
    rd_figure(runs, jpeg, resto, pd.read_csv(other) if other.exists() else None)
    ablation_figure(runs)
    gap_figure()
    coder_figure(runs)
    usage_figure(runs)
    codec_examples()
    ablation_examples()
    print('compression figures written')


if __name__ == '__main__':
    main()
