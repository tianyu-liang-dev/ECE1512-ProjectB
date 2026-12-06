"""Collect per-run summaries into the result tables used by the figures and the report.

Writes
  results/compression/codec_runs.csv     one row per trained codec (test, 256x256 crops)
  results/compression/codec_runs_official64.csv
  results/compression/jpeg_matched.csv   JPEG rate needed to reach each codec's PSNR or SSIM,
                                         JPEG quality at the codec's rate (NaN when JPEG cannot
                                         reach that rate), and JPEG's lowest-rate point
  results/compression/bd_rate.csv        Bjontegaard rate differences against JPEG
  results/compression/bd_rate_bootstrap.csv  95% intervals of the codec BD-rates (crop256)
                                         from a bootstrap that resamples whole test slides
                                         (test-sampling uncertainty only; training seeds
                                         are not resampled)

BD-rates are computed over PSNR and over SSIM (column "metric").

Rate definitions: "payload" compares the codec's entropy-coded index payload with
JPEG's entropy-coded scan data (headers and tables excluded on both sides);
"complete" compares the codec's whole bitstream (container included) with the
whole JPEG file. JPEG curves are restricted to their monotone part (Q=1 and Q=2
give nearly the same file because the quantizer steps saturate at 255).
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results' / 'compression'


def load_codec(protocol):
    rows = []
    for path in sorted((RES / 'codec').glob(f'*_{protocol}_summary.json')):
        s = json.loads(path.read_text())
        if s['run'].endswith('_holdout'):
            continue  # slide-held-out retrain: reported only by scripts/robustness.py
        cfg = s['model_config']
        v = s['validation']
        warm = ROOT / 'checkpoints' / 'compression' / s['run'] / 'warmup.json'
        warm_seed = json.loads(warm.read_text())['warm_start_seed'] if warm.exists() else np.nan
        rows.append(dict(
            run=s['run'], levels=cfg['levels'], K=cfg['codebook_size'], latent_dim=cfg['latent_dim'],
            width=cfg['width'], quantizer='straight-through' if cfg['straight_through'] else 'soft',
            rate_relaxation=cfg.get('rate_relaxation', True), rate_weight=s['rate_weight'],
            seed=1512 if 'seed' not in s['run'] else int(s['run'].split('seed')[-1]),
            warm_start_seed=warm_seed, soft_temperature=s.get('soft_temperature', np.nan),
            selected_epoch=s['selected_epoch'], images=s['images'],
            psnr=s['psnr'], psnr_std=s['psnr_std'], ssim=s['ssim'], ssim_std=s['ssim_std'],
            bpp=s['bpp_payload'], bpp_stream=s['bpp_stream'], bpp_estimated=s['bpp_estimated'],
            bpp_fixed=s['bpp_fixed'], bpp_zlib=s['bpp_zlib'], bpp_arith_prior=s['bpp_arith_prior'],
            bpp_arith_left=s['bpp_arith_left'], bpp_arith_up=s['bpp_arith_up'],
            container_bytes=s['container_bytes_mean'], decode_exact=s['decode_exact'],
            all_coders_lossless=s.get('all_coders_lossless'), psnr_float=s.get('psnr_float'),
            soft_psnr=s['soft_psnr'], soft_bpp=s['soft_bpp'], max_probability=s['max_probability'],
            codewords_used=s['codewords_used'], index_entropy_bits=s['index_entropy_bits'],
            val_psnr=v['psnr'], val_bpp_estimated=v['estimated_bpp'], val_soft_psnr=v['soft_psnr'],
            checkpoint_bytes=s['checkpoint_bytes'], temperature_end=s['temperature_end'],
            **{f'mode_{k}': n for k, n in s['coding_modes'].items()}))
    return pd.DataFrame(rows)


def bd_rate(r1, p1, r2, p2):
    """Bjontegaard delta rate (%) of curve 2 against curve 1 over the overlapping quality range.

    Cubic fit of log-rate as a function of quality (PSNR, or SSIM for the SSIM
    variant), integrated over the common interval (VCEG-M33). Negative means
    curve 2 needs fewer bits."""
    lr1, lr2 = np.log(r1), np.log(r2)
    lo, hi = max(min(p1), min(p2)), min(max(p1), max(p2))
    if hi <= lo:
        return np.nan, lo, hi
    c1, c2 = np.polyfit(p1, lr1, 3), np.polyfit(p2, lr2, 3)
    i1 = np.polyint(c1)
    i2 = np.polyint(c2)
    a1 = np.polyval(i1, hi) - np.polyval(i1, lo)
    a2 = np.polyval(i2, hi) - np.polyval(i2, lo)
    return (np.exp((a2 - a1) / (hi - lo)) - 1) * 100, lo, hi


def monotone(bpp, psnr):
    """Keep the points of a rate-distortion curve where both rate and PSNR increase."""
    order = np.argsort(bpp)
    keep_r, keep_p = [], []
    for r, q in zip(np.asarray(bpp)[order], np.asarray(psnr)[order]):
        if not keep_p or (q > keep_p[-1] and r > keep_r[-1]):
            keep_r.append(r)
            keep_p.append(q)
    return np.array(keep_r), np.array(keep_p)


def rate_at(target, bpp, psnr):
    """Rate needed on a monotone curve to reach `target` PSNR (log-rate interpolated)."""
    r, q = monotone(bpp, psnr)
    if target < q[0] or target > q[-1]:
        return np.nan
    return float(np.exp(np.interp(target, q, np.log(r))))


def metric_at(rate, bpp, metric):
    """Metric of a curve at `rate`, interpolated in log-rate; NaN outside the measured rates."""
    if not np.isfinite(rate):
        return np.nan
    order = np.argsort(bpp)
    r, m = np.asarray(bpp)[order], np.asarray(metric)[order]
    if rate < r[0] or rate > r[-1]:
        return np.nan
    return float(np.interp(np.log(rate), np.log(r), m))


JPEG_RATE = {'payload': 'bpp_payload', 'complete': 'bpp_file', 'starter': 'bpp_file'}
CODEC_RATE = {'payload': 'bpp', 'complete': 'bpp_stream', 'starter': 'bpp'}
# 'starter' reproduces the starter notebook's rule (codec index payload against the whole JPEG file);
# it is asymmetric and reported only to show how much it changes the comparison.


def sweep(runs, levels):
    """The lambda sweep of one down-sampling factor (K=256, straight-through, relaxed rate, seed 1512)."""
    return runs[(runs.levels == levels) & (runs.K == 256) & (runs.quantizer == 'straight-through')
                & runs.rate_relaxation & (runs.seed == 1512) & ~runs.run.str.contains('tauend')]


def jpeg_comparisons(runs, jpeg):
    matched, bd = [], []
    for setting, j in jpeg.groupby('setting'):
        for definition in ('payload', 'complete', 'starter'):
            jr, jp = j[JPEG_RATE[definition]].to_numpy(), j.psnr.to_numpy()
            js = j.ssim.to_numpy()
            lowest = int(np.argmin(jr))
            for _, r in runs.iterrows():
                need = rate_at(r.psnr, jr, jp)
                need_ssim = rate_at(r.ssim, jr, js)
                have = r[CODEC_RATE[definition]]
                matched.append(dict(
                    run=r.run, jpeg_setting=setting, rate_definition=definition, psnr=r.psnr, ssim=r.ssim,
                    codec_bpp=have, jpeg_bpp_same_psnr=need, rate_ratio=have / need,
                    jpeg_ssim_same_psnr=metric_at(need, jr, js),
                    jpeg_bpp_same_ssim=need_ssim, rate_ratio_ssim=have / need_ssim,
                    jpeg_psnr_same_rate=metric_at(have, jr, jp), jpeg_ssim_same_rate=metric_at(have, jr, js),
                    jpeg_lowest_bpp=jr[lowest], jpeg_psnr_at_lowest=jp[lowest], jpeg_ssim_at_lowest=js[lowest]))
            for levels in (1, 2):
                c = sweep(runs, levels)
                if len(c) < 4:
                    continue
                for metric, jm in (('psnr', jp), ('ssim', js)):
                    cr, cp = monotone(c[CODEC_RATE[definition]].to_numpy(), c[metric].to_numpy())
                    mr, mp = monotone(jr, jm)
                    value, lo, hi = bd_rate(mr, mp, cr, cp) if len(cr) >= 4 else (np.nan, np.nan, np.nan)
                    bd.append(dict(curve=f'VQ codec, levels={levels}, lambda sweep', jpeg_setting=setting,
                                   rate_definition=definition, metric=metric, bd_rate_percent=value,
                                   psnr_low=lo, psnr_high=hi, codec_points=len(cr)))
    return pd.DataFrame(matched), pd.DataFrame(bd)


def slide_of(name):
    """Source slide of a crop: '000002_BC38_R04.png_crop_285.png' -> 'BC38.png'. Atlas images
    named <slide>_Rxx are regions of one slide and are grouped together."""
    return re.sub(r'_R\d+(?=\.png$)', '', re.sub(r'^\d+_', '', name).split('_crop_')[0])


def bd_bootstrap(runs, reps=2000, seed=0):
    """95% percentile intervals for the codec-vs-JPEG BD-rates. Test crops from one
    slide are not independent, so each resample draws whole slides with replacement
    and recomputes every mean PSNR and rate on that resample."""
    jpeg = pd.read_csv(RES / 'jpeg' / 'per_image_crop256.csv.gz')
    slides = sorted(jpeg.image.map(slide_of).unique())
    index = {s: i for i, s in enumerate(slides)}
    weights = np.random.default_rng(seed).multinomial(len(slides), np.full(len(slides), 1 / len(slides)), size=reps)

    def per_slide(df, byte_col, metric):
        g = df.assign(slide=df.image.map(slide_of).map(index)).groupby('slide')
        sums = g.agg(m=(metric, 'sum'), n=(metric, 'size'), bytes=(byte_col, 'sum'), pixels=('pixels', 'sum'))
        sums = sums.reindex(range(len(slides)), fill_value=0)
        w = weights.astype(float)
        return w @ sums.m.to_numpy() / (w @ sums.n.to_numpy()), 8 * (w @ sums.bytes.to_numpy()) / (w @ sums.pixels.to_numpy())

    out = []
    for levels in (1, 2):
        c = sweep(runs, levels)
        if len(c) < 4:
            continue
        codec_tables = [pd.read_csv(RES / 'codec' / f'{r}_crop256_per_image.csv.gz') for r in c.run]
        for definition, ccol, jcol in (('payload', 'payload_bytes', 'payload_bytes'), ('complete', 'stream_bytes', 'file_bytes')):
            for metric in ('psnr', 'ssim'):
                cp, cr = zip(*[per_slide(t, ccol, metric) for t in codec_tables])
                for setting, j in jpeg.groupby('setting'):
                    jp, jr = zip(*[per_slide(g, jcol, metric) for _, g in j.groupby('quality')])
                    values = []
                    for b in range(reps):
                        mr, mp = monotone([x[b] for x in jr], [x[b] for x in jp])
                        kr, kp = monotone([x[b] for x in cr], [x[b] for x in cp])
                        values.append(bd_rate(mr, mp, kr, kp)[0] if len(kr) >= 4 else np.nan)
                    values = np.array(values)
                    out.append(dict(curve=f'VQ codec, levels={levels}, lambda sweep', jpeg_setting=setting,
                                    rate_definition=definition, metric=metric, ci95_low=np.nanpercentile(values, 2.5),
                                    ci95_high=np.nanpercentile(values, 97.5), valid_resamples=int(np.isfinite(values).sum()),
                                    reps=reps, slides=len(slides)))
    return pd.DataFrame(out)


def restoration_bd(jpeg_rest):
    """BD-rate of JPEG + restoration CNN against JPEG alone (same files). All evaluated
    Q (5..50) are used so that the two curves overlap over a useful PSNR range; Q 5,
    40 and 50 lie outside the training set of the restoration models."""
    out = []
    for method, g in jpeg_rest.groupby('method'):
        if method == 'JPEG':
            continue
        j = jpeg_rest[jpeg_rest.method == 'JPEG']
        value, lo, hi = bd_rate(j.bpp.to_numpy(), j.psnr.to_numpy(), g.bpp.to_numpy(), g.psnr.to_numpy())
        out.append(dict(curve=f'JPEG 4:4:4 + {method}', jpeg_setting='baseline', rate_definition='complete',
                        metric='psnr', bd_rate_percent=value, psnr_low=lo, psnr_high=hi, codec_points=len(g)))
    return pd.DataFrame(out)



def other_codec_comparisons(runs, other):
    """WebP and JPEG 2000 (results/compression/other): whole file against the codec's complete stream."""
    rows = []
    for setting, o in other.groupby('setting'):
        orate = o.bpp_file.to_numpy()
        for levels in (1, 2):
            c = sweep(runs, levels)
            for metric in ('psnr', 'ssim'):
                cr, cp = monotone(c.bpp_stream.to_numpy(), c[metric].to_numpy())
                mr, mp = monotone(orate, o[metric].to_numpy())
                value, lo, hi = bd_rate(mr, mp, cr, cp) if len(cr) >= 4 and len(mr) >= 4 else (np.nan, np.nan, np.nan)
                rows.append(dict(curve=f'VQ codec, levels={levels}, lambda sweep', codec=setting,
                                 rate_definition='complete', metric=metric, bd_rate_percent=value,
                                 quality_low=lo, quality_high=hi, codec_points=len(cr), other_points=len(mr)))
        ref = runs[runs.run == 'L2_K256_st_lam1e-2'].iloc[0]
        need = rate_at(ref.psnr, orate, o.psnr.to_numpy())
        rows.append(dict(curve='reference codec L2_K256_st_lam1e-2', codec=setting, rate_definition='complete',
                         metric='psnr', other_bpp_same_psnr=need, codec_bpp=ref.bpp_stream,
                         rate_ratio=ref.bpp_stream / need, other_lowest_bpp=float(orate.min()),
                         other_psnr_at_lowest=float(o.psnr.to_numpy()[np.argmin(orate)])))
    return pd.DataFrame(rows)


def main():
    for protocol in ('crop256', 'official64'):
        df = load_codec(protocol)
        if len(df):
            name = 'codec_runs.csv' if protocol == 'crop256' else 'codec_runs_official64.csv'
            df.sort_values(['levels', 'K', 'quantizer', 'rate_relaxation', 'rate_weight', 'seed']).to_csv(
                RES / name, index=False)
            print(df[['run', 'psnr', 'ssim', 'bpp', 'bpp_estimated', 'codewords_used', 'decode_exact']]
                  .to_string(index=False))
            jpeg = pd.read_csv(RES / 'jpeg' / f'summary_{protocol}.csv')
            matched, bd = jpeg_comparisons(df, jpeg)
            if protocol == 'crop256':
                rest = ROOT / 'results' / 'restoration' / 'summary.csv'
                if rest.exists():
                    bd = pd.concat([bd, restoration_bd(pd.read_csv(rest))], ignore_index=True)
            suffix = '' if protocol == 'crop256' else '_official64'
            matched.to_csv(RES / f'jpeg_matched{suffix}.csv', index=False)
            if protocol == 'crop256':
                boot = bd_bootstrap(df)
                boot.to_csv(RES / 'bd_rate_bootstrap.csv', index=False)
                print(boot.to_string(index=False))
            bd.to_csv(RES / f'bd_rate{suffix}.csv', index=False)
            other = RES / 'other' / 'summary_crop256.csv'
            if protocol == 'crop256' and other.exists():
                oc = other_codec_comparisons(df, pd.read_csv(other))
                oc.to_csv(RES / 'bd_rate_other.csv', index=False)
                print(oc.to_string(index=False))
            print(bd.to_string(index=False))


if __name__ == '__main__':
    main()
