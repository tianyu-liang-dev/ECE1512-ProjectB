"""Evaluate a trained codec as a complete compression system on held-out images.

For every test image (256x256 centre crop) the script

  1. writes a real bitstream with codec.compress() and decodes it again with
     codec.decompress() (CPU, so encoder and decoder see identical arithmetic);
  2. checks that the decoded image equals the model's own hard-quantized
     reconstruction exactly (torch.equal) and that the CRC32 of the decoded
     indices matches the header (checked inside decompress());
  3. computes PSNR and SSIM of the decoded image, rounded to 8-bit levels as a
     real decoder would output it, against the original;
  4. records the payload size of every entropy coder on the same indices and
     decodes every one of them again to check that it is lossless:
     fixed-length packing, zlib, an adaptive left-context arithmetic coder
     whose counts start from the learned prior (no training-set tables), and
     the two causal-context arithmetic coders (left / up) whose starting
     tables were fitted on training images only. The ideal order-0 code
     length under the learned prior is the hard-path estimated_bpp;
  5. records, as diagnostics, the reconstruction from the soft codeword
     mixture, the soft rate and the mean largest soft-assignment probability,
     at the temperature the selected epoch was trained and validated with.
     For straight-through models the decoder never sees soft mixtures in
     training, so the soft-mixture PSNR is a diagnostic, not a training path;
     for soft-reconstruction models it is the training path.

Use --soft_only to recompute only the step-5 diagnostics of an evaluated run
(updates the per-image CSV and summary in place; bitstreams are not touched).

Context tables are fitted on the 12,616 training images (256x256 centre crops,
also for the 64x64 protocol) before any test image is read.
"""
import argparse
import json
import math
import sys
import time
import zlib
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from arithmetic import decode as arith_decode, encode as arith_encode  # noqa: E402
from codec import compress, decompress, payload_size, _packed_indices, _prior  # noqa: E402
from engine import load_checkpoint  # noqa: E402
from entropy_context import train_tables  # noqa: E402
from gpu_data import GPUSplit, center_crops_array, held_out_slides  # noqa: E402
from metrics import psnr_per_image, ssim_per_image  # noqa: E402
from quantize import soft_quantize  # noqa: E402

_MODEL = None
_TAU = None


def fit_tables(checkpoint, data_root, size, device):
    out = checkpoint.with_name(checkpoint.stem + '_arithmetic.pt')
    if out.exists() and (not checkpoint.exists() or out.stat().st_mtime > checkpoint.stat().st_mtime):
        return out
    model, state = load_checkpoint(checkpoint, soft_quantize, device)
    train = GPUSplit(data_root, 'train', device, storage='cpu',
                     exclude_slides=held_out_slides(state['train_config']))
    left, up = train_tables(model, train.batches(size, 64), device)
    state['state_dict']['coder_left'] = left
    state['state_dict']['coder_up'] = up
    state['coding_context'] = dict(training_images=len(train), crop=size,
                                   method='causal left/up codebook-index frequencies, add-one smoothing')
    torch.save(state, out)
    return out


def _init_worker(path, tau, threads):
    global _MODEL, _TAU
    torch.set_num_threads(threads)
    _MODEL, _ = load_checkpoint(path, soft_quantize, 'cpu')
    _TAU = tau


def to8(x):
    """Quantize a [0,1] image to 8-bit levels (what a decoder writes to disk)."""
    return (x.clamp(0, 1) * 255).round() / 255


@torch.no_grad()
def _process(item):
    name, array = item
    model = _MODEL
    x = torch.from_numpy(array).permute(2, 0, 1)[None].float() / 255
    h, w = x.shape[-2:]
    pixels = h * w
    result = model(x)
    stream = compress(model, x)
    decoded = decompress(model, stream)
    exact = bool(torch.equal(decoded, result['reconstruction']))
    max_diff = float((decoded - result['reconstruction']).abs().max())
    ids = result['indices'][0].numpy().astype(np.int64)
    k = model.config['codebook_size']
    bits = math.ceil(math.log2(k))
    packed = _packed_indices(ids, bits)
    prior = _prior(model)
    zl = zlib.compress(packed)
    coders = dict(arith_prior=('left', None), arith_left=('left', model.coder_left.cpu().numpy()),
                  arith_up=('up', model.coder_up.cpu().numpy()))
    sizes = dict(fixed=len(packed), zlib=len(zl))
    lossless = zlib.decompress(zl) == packed
    for key, (axis, table) in coders.items():
        payload = arith_encode(ids, k, prior, axis, table)
        sizes[key] = len(payload)
        back = arith_decode(payload, ids.shape[0], ids.shape[1], k, prior, axis, table)
        lossless = lossless and bool(np.array_equal(np.asarray(back).reshape(ids.shape), ids))
    header_len = int.from_bytes(stream[4:8], 'big')
    header = json.loads(stream[8:8 + header_len])
    paths = model.forward_paths(x, _TAU)
    row = dict(image=name, pixels=pixels, latent_symbols=int(ids.size),
               stream_bytes=len(stream), payload_bytes=payload_size(stream),
               container_bytes=len(stream) - payload_size(stream),
               coding_mode=['zlib', 'arithmetic-left', 'arithmetic-up'][header['c']],
               decode_exact=exact, decode_max_abs_diff=max_diff,
               all_coders_lossless=lossless,
               psnr=float(psnr_per_image(to8(decoded), x)[0]), ssim=float(ssim_per_image(to8(decoded), x)[0]),
               psnr_float=float(psnr_per_image(decoded, x)[0]),
               estimated_bpp=float(result['estimated_bpp']),
               soft_psnr=float(psnr_per_image(to8(paths['soft_reconstruction']), x)[0]),
               soft_bpp=float(paths['soft_bpp']),
               max_probability=float(paths['max_probability']),
               **{f'{k_}_bytes': v for k_, v in sizes.items()})
    return row, np.bincount(ids.reshape(-1), minlength=k)


def evaluate(checkpoint, images, names, workers, tau):
    rows, counts = [], None
    ctx = get_context('spawn')
    threads = max(1, 16 // workers)
    with ctx.Pool(workers, initializer=_init_worker, initargs=(str(checkpoint), tau, threads)) as pool:
        for row, c in pool.imap(_process, zip(names, images), chunksize=8):
            rows.append(row)
            counts = c if counts is None else counts + c
    return pd.DataFrame(rows), counts


def summarize(df, counts, k, extra):
    total_pixels = df['pixels'].sum()
    bpp = lambda col: 8 * df[col].sum() / total_pixels  # noqa: E731
    p = counts / counts.sum()
    nz = p[p > 0]
    summary = dict(
        images=len(df), pixels_per_image=int(df['pixels'].iloc[0]),
        psnr=df['psnr'].mean(), psnr_std=df['psnr'].std(), ssim=df['ssim'].mean(), ssim_std=df['ssim'].std(),
        bpp_payload=bpp('payload_bytes'), bpp_stream=bpp('stream_bytes'),
        bpp_estimated=df['estimated_bpp'].mean(),
        bpp_fixed=bpp('fixed_bytes'), bpp_zlib=bpp('zlib_bytes'), bpp_arith_prior=bpp('arith_prior_bytes'),
        bpp_arith_left=bpp('arith_left_bytes'), bpp_arith_up=bpp('arith_up_bytes'),
        container_bytes_mean=df['container_bytes'].mean(),
        coding_modes=df['coding_mode'].value_counts().to_dict(),
        decode_exact=int(df['decode_exact'].sum()), decode_max_abs_diff=float(df['decode_max_abs_diff'].max()),
        soft_psnr=df['soft_psnr'].mean(), soft_bpp=df['soft_bpp'].mean(),
        max_probability=df['max_probability'].mean(),
        all_coders_lossless=int(df['all_coders_lossless'].sum()),
        psnr_float=df['psnr_float'].mean(),
        codewords_used=int((counts > 0).sum()), codebook_size=k,
        index_entropy_bits=float(-(nz * np.log2(nz)).sum()),
        **extra)
    return summary


def selected_temperature(state):
    """Temperature of the selected epoch (geometric schedule of compression/train.py)."""
    cfg = state['train_config']
    t0, t1, epochs = cfg['temperature_start'], cfg['temperature_end'], int(cfg['epochs'])
    return t0 * (t1 / t0) ** ((state['epoch'] - 1) / max(epochs - 1, 1))


@torch.no_grad()
def soft_only(run, arith_ckpt, state, tau, out, data_root, size, device):
    """Recompute the soft-assignment diagnostics of an evaluated run at temperature tau."""
    model, _ = load_checkpoint(arith_ckpt, soft_quantize, device)
    test = GPUSplit(data_root, 'test', 'cpu', storage='cpu')
    names = [p.name for p in test.paths]
    array = test.images.permute(0, 2, 3, 1).numpy()
    tags = [('crop256', center_crops_array(array, size), names)]
    if (out / f'{run.name}_official64_summary.json').exists():
        wanted = json.loads(Path('results/compression/official_protocol_test_images.json').read_text())
        pos = {n: i for i, n in enumerate(names)}
        tags.append(('official64', center_crops_array(array[[pos[n] for n in wanted]], 64), wanted))
    for tag, images, tag_names in tags:
        rows = []
        for i in range(0, len(images), 32):
            x = torch.from_numpy(np.ascontiguousarray(images[i:i + 32])).permute(0, 3, 1, 2).float().to(device) / 255
            for j in range(len(x)):
                paths = model.forward_paths(x[j:j + 1], tau)
                rows.append(dict(image=tag_names[i + j],
                                 soft_psnr=float(psnr_per_image(to8(paths['soft_reconstruction']), x[j:j + 1])[0]),
                                 soft_bpp=float(paths['soft_bpp']), max_probability=float(paths['max_probability'])))
        new = pd.DataFrame(rows).set_index('image')
        per_image = out / f'{run.name}_{tag}_per_image.csv.gz'
        df = pd.read_csv(per_image).set_index('image')
        df[['soft_psnr', 'soft_bpp', 'max_probability']] = new.loc[df.index, ['soft_psnr', 'soft_bpp', 'max_probability']]
        df.reset_index().to_csv(per_image, index=False)
        path = out / f'{run.name}_{tag}_summary.json'
        summary = json.loads(path.read_text())
        summary.update(soft_psnr=df['soft_psnr'].mean(), soft_bpp=df['soft_bpp'].mean(),
                       max_probability=df['max_probability'].mean(), soft_temperature=tau)
        path.write_text(json.dumps(summary, indent=2, default=float))
        print(f'{run.name} [{tag}] soft diagnostics at tau={tau:.4g}: {summary["soft_psnr"]:.3f} dB, '
              f'{summary["soft_bpp"]:.4f} bpp, max p {summary["max_probability"]:.3f}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--data_root', default='data/data_1um_bicubic')
    parser.add_argument('--size', type=int, default=256)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--out', type=Path, default=Path('results/compression/codec'))
    parser.add_argument('--official64', action='store_true',
                        help='also evaluate the starter protocol: 256 listed test images, 64x64 centre crops')
    parser.add_argument('--soft_only', action='store_true',
                        help='only recompute the soft-assignment diagnostics of an evaluated run')
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    run = args.run_dir
    name = run.name
    started = time.perf_counter()
    arith_ckpt = fit_tables(run / 'best.pt', args.data_root, args.size, device)
    state = torch.load(arith_ckpt, map_location='cpu', weights_only=True)
    tau = selected_temperature(state)
    if args.soft_only:
        soft_only(run, arith_ckpt, state, tau, args.out, args.data_root, args.size, device)
        return
    k = state['model_config']['codebook_size']
    test = GPUSplit(args.data_root, 'test', 'cpu', storage='cpu')
    all_names = [p.name for p in test.paths]
    array = test.images.permute(0, 2, 3, 1).numpy()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [('crop256', center_crops_array(array, args.size), all_names)]
    if args.official64:
        wanted = json.loads(Path('results/compression/official_protocol_test_images.json').read_text())
        pos = {n: i for i, n in enumerate(all_names)}
        sel = [pos[n] for n in wanted]
        jobs.append(('official64', center_crops_array(array[sel], 64), wanted))
    for tag, images, names in jobs:
        df, counts = evaluate(arith_ckpt, images, names, args.workers, tau)
        extra = dict(run=name, protocol=tag, selected_epoch=state['epoch'],
                     model_config=state['model_config'],
                     rate_weight=state['train_config']['rate_weight'],
                     temperature_end=state['train_config']['temperature_end'], soft_temperature=tau,
                     checkpoint_bytes=arith_ckpt.stat().st_size,
                     validation=state['validation'])
        summary = summarize(df, counts, k, extra)
        df.to_csv(args.out / f'{name}_{tag}_per_image.csv.gz', index=False)
        np.save(args.out / f'{name}_{tag}_index_counts.npy', counts)
        (args.out / f'{name}_{tag}_summary.json').write_text(json.dumps(summary, indent=2, default=float))
        print(f"{name} [{tag}] {summary['psnr']:.3f} dB, SSIM {summary['ssim']:.4f}, "
              f"{summary['bpp_payload']:.4f} bpp payload (est {summary['bpp_estimated']:.4f}), "
              f"decode exact {summary['decode_exact']}/{summary['images']}, "
              f"modes {summary['coding_modes']}", flush=True)
    print(f'{name}: evaluation took {time.perf_counter() - started:.0f} s')


if __name__ == '__main__':
    main()
