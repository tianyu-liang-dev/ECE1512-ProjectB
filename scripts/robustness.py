"""Slide-held-out robustness check (see scripts/slide_holdout.py).

Compares, on the test crops of the 13 held-out slides, the original models
(trained with crops from every slide) against models retrained without any
crop from those slides:
  Part 1: main_s42 vs main_holdout (results/restoration/holdout/per_image.csv.gz)
  Part 2: L2_K256_st_lam1e-2 vs L2_K256_st_lam1e-2_holdout (codec per-image CSVs)
The same comparison on the other 49 test slides is reported as a control, and the
difference between the two changes isolates the effect of having seen the slide
(95% interval from a bootstrap over whole slides within each group; one retrain,
so training-seed variation is not included).
Writes results/robustness.json.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results'


def slide_of(name):
    """Source slide of a crop: '000002_BC38_R04.png_crop_285.png' -> 'BC38.png'. Atlas images
    named <slide>_Rxx are regions of one slide and are grouped together."""
    return re.sub(r'_R\d+(?=\.png$)', '', re.sub(r'^\d+_', '', name).split('_crop_')[0])


def paired(a, b):
    d = b - a
    return dict(mean_a=float(a.mean()), mean_b=float(b.mean()), mean_diff=float(d.mean()),
                diff_std=float(d.std(ddof=1)), images=int(len(d)))


def did_interval(diff, held_mask, slides, reps=2000, seed=0):
    """95% bootstrap interval of mean(diff | held slides) - mean(diff | other slides).
    Whole slides are resampled with replacement, separately within each group."""
    rng = np.random.default_rng(seed)
    groups = {}
    for flag in (True, False):
        d = pd.DataFrame(dict(diff=diff[held_mask == flag], slide=slides[held_mask == flag]))
        g = d.groupby('slide')['diff'].agg(['sum', 'size'])
        groups[flag] = (g['sum'].to_numpy(), g['size'].to_numpy())
    values = []
    for _ in range(reps):
        means = []
        for flag in (True, False):
            sums, sizes = groups[flag]
            pick = rng.integers(0, len(sums), len(sums))
            means.append(sums[pick].sum() / sizes[pick].sum())
        values.append(means[0] - means[1])
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def main():
    held = set(json.loads((RES / 'slide_holdout.json').read_text())['slides'])
    out = dict(held_out_slides=sorted(held))
    df = pd.read_csv(RES / 'restoration' / 'holdout' / 'per_image.csv.gz')
    df['held'] = df.image.map(slide_of).isin(held)
    resto = {}
    for q, g in df.groupby('quality'):
        w = g.pivot_table(index=['image', 'held'], columns='method', values='psnr').reset_index()
        for flag, part in w.groupby('held'):
            key = 'held_out_slides' if flag else 'other_slides'
            resto.setdefault(key, {})[int(q)] = dict(
                jpeg=float(part.JPEG.mean()),
                gain_original=float((part.main_s42 - part.JPEG).mean()),
                gain_retrained=float((part.main_holdout - part.JPEG).mean()),
                retrained_minus_original=paired(part.main_s42, part.main_holdout))
    out['restoration_psnr'] = resto
    codec = {}
    a = pd.read_csv(RES / 'compression' / 'codec' / 'L2_K256_st_lam1e-2_crop256_per_image.csv.gz')
    b = pd.read_csv(RES / 'compression' / 'codec' / 'L2_K256_st_lam1e-2_holdout_crop256_per_image.csv.gz')
    m = a.merge(b, on='image', suffixes=('_orig', '_ret'))
    m['held'] = m.image.map(slide_of).isin(held)
    for flag, part in m.groupby('held'):
        key = 'held_out_slides' if flag else 'other_slides'
        pix = part.pixels_orig.sum()
        codec[key] = dict(
            images=int(len(part)),
            psnr=paired(part.psnr_orig, part.psnr_ret),
            ssim=paired(part.ssim_orig, part.ssim_ret),
            bpp_payload_original=float(8 * part.payload_bytes_orig.sum() / pix),
            bpp_payload_retrained=float(8 * part.payload_bytes_ret.sum() / pix))
    # The retrained codec lands at a slightly different rate-distortion point, so the
    # informative quantity is the held-out effect relative to the control slides
    # (difference of the retrained-minus-original changes).
    codec['held_minus_other_psnr_change'] = (codec['held_out_slides']['psnr']['mean_diff']
                                             - codec['other_slides']['psnr']['mean_diff'])
    codec['held_minus_other_psnr_ci95'] = did_interval(
        (m.psnr_ret - m.psnr_orig).to_numpy(), m.held.to_numpy(), m.image.map(slide_of).to_numpy())
    for q, r in resto['held_out_slides'].items():
        r['held_minus_other_change'] = (r['retrained_minus_original']['mean_diff']
                                        - resto['other_slides'][q]['retrained_minus_original']['mean_diff'])
        g = df[df.quality == int(q)].pivot_table(index=['image', 'held'], columns='method', values='psnr').reset_index()
        r['held_minus_other_ci95'] = did_interval(
            (g.main_holdout - g.main_s42).to_numpy(), g.held.to_numpy(), g.image.map(slide_of).to_numpy())
    out['codec'] = codec
    # Placebo: the same difference of differences between two models that both saw every
    # slide (other training seeds against the original). Any value here is training noise,
    # which gives a scale for the held-out effects above.
    placebo = {'restoration': {}, 'codec': {}}
    full = pd.read_csv(RES / 'restoration' / 'per_image.csv.gz')
    full['held'] = full.image.map(slide_of).isin(held)
    for seed in ('main_s43', 'main_s44'):
        for q, g in full.groupby('quality'):
            w = g.pivot_table(index=['image', 'held'], columns='method', values='psnr').reset_index()
            d = w[seed] - w.main_s42
            placebo['restoration'].setdefault(seed, {})[int(q)] = float(d[w.held].mean() - d[~w.held].mean())
    for seed in ('seed1513', 'seed1514'):
        c = pd.read_csv(RES / 'compression' / 'codec' / f'L2_K256_st_lam1e-2_{seed}_crop256_per_image.csv.gz')
        mm = a.merge(c, on='image', suffixes=('_orig', '_rep'))
        hm = mm.image.map(slide_of).isin(held)
        d = mm.psnr_rep - mm.psnr_orig
        placebo['codec'][seed] = float(d[hm].mean() - d[~hm].mean())
    out['placebo_seed_did'] = placebo
    (RES / 'robustness.json').write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != 'held_out_slides'}, indent=1)[:3000])


if __name__ == '__main__':
    main()
