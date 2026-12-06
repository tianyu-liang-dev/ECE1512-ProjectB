"""Final held-out evaluation of trained restoration CNNs.

Every one of the 1,576 test images (256x256 centre crop, as in the starter
protocol) is JPEG-compressed at every listed quality factor, so each Q is
evaluated on all test images. For each image and Q we store the JPEG file
size, the PSNR/SSIM of the JPEG decoding and of every restored output, all
against the clean crop. The restored image is produced from the same decoded
JPEG pixels, so its bitrate is the JPEG bitrate. Restored outputs are rounded
to 8-bit levels before scoring, as the decoded JPEG is.

Confidence intervals: the test crops come from 62 source slides (94 atlas
images; images named <slide>_Rxx are regions of one slide), so crops from one
slide are not independent. dpsnr_ci95 / dssim_ci95 are half-widths of a
95% percentile bootstrap that resamples whole slides (2,000 resamples, seed 0).

Usage:
    python restoration/evaluate_test.py --runs runs/restoration/main_s42 ... \
        --qualities 5 10 15 20 25 30 40 50 --out results/restoration
    python restoration/evaluate_test.py --summary_only --out results/restoration
        (recompute summary.csv from an existing per_image.csv.gz, no models needed)
"""
import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
import re

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from evaluate import load_checkpoint  # noqa: E402
from metrics import psnr, ssim_per_image  # noqa: E402


def load_crops(test_dir, size):
    paths = sorted(p for p in Path(test_dir).iterdir() if p.suffix.lower() == '.png')
    crops = []
    for p in paths:
        with Image.open(p) as im:
            im = im.convert('RGB')
            w, h = im.size
            left, top = max(0, (w - size) // 2), max(0, (h - size) // 2)
            crops.append(np.asarray(im.crop((left, top, left + size, top + size))))
    return paths, np.stack(crops)


def slide_of(name):
    """Source slide of a crop: '000002_BC38_R04.png_crop_285.png' -> 'BC38.png'. Atlas images
    named <slide>_Rxx are regions of one slide and are grouped together."""
    return re.sub(r'_R\d+(?=\.png$)', '', re.sub(r'^\d+_', '', name).split('_crop_')[0])


def cluster_bootstrap_halfwidth(values, clusters, reps=2000, seed=0):
    """Half-width of the 95% percentile interval of the mean, resampling clusters."""
    rng = np.random.default_rng(seed)
    labels, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=values)
    counts = np.bincount(inv)
    draws = rng.integers(0, len(labels), size=(reps, len(labels)))
    means = sums[draws].sum(1) / counts[draws].sum(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (hi - lo) / 2


def jpeg(array, quality):
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format='JPEG', quality=int(quality), subsampling=0, optimize=False)
    data = buf.getvalue()
    with Image.open(io.BytesIO(data)) as d:
        return np.asarray(d.convert('RGB')), len(data)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', nargs='+', type=Path)
    parser.add_argument('--summary_only', action='store_true')
    parser.add_argument('--test_dir', default='data/data_1um_bicubic/test')
    parser.add_argument('--qualities', type=int, nargs='+', default=[5, 10, 15, 20, 25, 30, 40, 50])
    parser.add_argument('--size', type=int, default=256)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--out', type=Path, default=Path('results/restoration'))
    args = parser.parse_args()
    if args.summary_only:
        summarize(pd.read_csv(args.out / 'per_image.csv.gz'), args.out)
        return
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = False
    models = {}
    for run in args.runs:
        model, cfg = load_checkpoint(run / 'best.pt', device)
        ckpt = torch.load(run / 'best.pt', map_location='cpu', weights_only=True)
        models[run.name] = (model, cfg, ckpt['epoch'])
    paths, clean = load_crops(args.test_dir, args.size)
    names = [p.name for p in paths]
    clean_t = torch.from_numpy(clean).permute(0, 3, 1, 2)
    rows, timing = [], {name: [0.0, 0] for name in models}
    for q in args.qualities:
        decoded, sizes = zip(*(jpeg(a, q) for a in clean))
        dec_t = torch.from_numpy(np.stack(decoded)).permute(0, 3, 1, 2)
        per = {'JPEG': ([], [])}
        for name in models:
            per[name] = ([], [])
        for s in range(0, len(names), args.batch):
            x = clean_t[s:s + args.batch].to(device).float() / 255
            y = dec_t[s:s + args.batch].to(device).float() / 255
            per['JPEG'][0].append(psnr(y, x).cpu())
            per['JPEG'][1].append(ssim_per_image(y, x).cpu())
            for name, (model, _, _) in models.items():
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                r = (model(y).clamp(0, 1) * 255).round() / 255
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                timing[name][0] += time.perf_counter() - t0
                timing[name][1] += len(y)
                per[name][0].append(psnr(r, x).cpu())
                per[name][1].append(ssim_per_image(r, x).cpu())
        for method, (ps, ss) in per.items():
            ps, ss = torch.cat(ps).numpy(), torch.cat(ss).numpy()
            for n, b, p, s in zip(names, sizes, ps, ss):
                rows.append(dict(image=n, quality=q, method=method, jpeg_bytes=b,
                                 bpp=8 * b / args.size ** 2, psnr=float(p), ssim=float(s)))
        jp = np.mean([r['psnr'] for r in rows if r['quality'] == q and r['method'] == 'JPEG'])
        print(f'Q{q}: JPEG {jp:.3f} dB, ' + ', '.join(
            f"{m} {np.mean([r['psnr'] for r in rows if r['quality'] == q and r['method'] == m]):.3f}"
            for m in models), flush=True)
    df = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / 'per_image.csv.gz', index=False)
    summarize(df, args.out)
    meta = {name: dict(config=cfg, selected_epoch=ep, train_qualities=cfg['qualities'],
                       ms_per_image=1000 * timing[name][0] / timing[name][1])
            for name, (_, cfg, ep) in models.items()}
    (args.out / 'models.json').write_text(json.dumps(meta, indent=2))


def summarize(df, out):
    jpeg_ref = df[df.method == 'JPEG'][['image', 'quality', 'psnr', 'ssim']]
    merged = df.merge(jpeg_ref, on=['image', 'quality'], suffixes=('', '_jpeg'))
    merged['dpsnr'] = merged.psnr - merged.psnr_jpeg
    merged['dssim'] = merged.ssim - merged.ssim_jpeg
    g = merged.groupby(['method', 'quality'])
    summary = g.agg(images=('image', 'size'), bpp=('bpp', 'mean'), psnr=('psnr', 'mean'),
                    psnr_std=('psnr', 'std'), ssim=('ssim', 'mean'), ssim_std=('ssim', 'std'),
                    dpsnr=('dpsnr', 'mean'), dpsnr_std=('dpsnr', 'std'), dssim=('dssim', 'mean'),
                    dssim_std=('dssim', 'std'),
                    frac_psnr_improved=('dpsnr', lambda v: float((v > 0).mean())),
                    frac_ssim_improved=('dssim', lambda v: float((v > 0).mean()))).reset_index()
    merged['slide'] = merged.image.map(slide_of)
    ci = {key: (cluster_bootstrap_halfwidth(d.dpsnr.to_numpy(), d.slide.to_numpy()),
                cluster_bootstrap_halfwidth(d.dssim.to_numpy(), d.slide.to_numpy()))
          for key, d in merged.groupby(['method', 'quality'])}
    summary['dpsnr_ci95'] = [ci[(m, q)][0] for m, q in zip(summary.method, summary.quality)]
    summary['dssim_ci95'] = [ci[(m, q)][1] for m, q in zip(summary.method, summary.quality)]
    summary['slides'] = merged.slide.nunique()
    summary.to_csv(out / 'summary.csv', index=False)
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
