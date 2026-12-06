"""JPEG rate-distortion baseline with explicit rate accounting.

For every test image (256x256 centre crop by default) and quality factor Q,
the image is encoded with Pillow/libjpeg and decoded again. Three byte counts
are stored for every encoded file:

  file_bytes    the complete .jpg file (SOI ... EOI)
  header_bytes  everything up to and including the start-of-scan (SOS)
                segment header: quantization tables, Huffman tables, frame
                header, SOS header. With fixed settings these are constant.
  payload_bytes entropy-coded scan data between the SOS header and the EOI
                marker, i.e. the part that corresponds to the latent payload
                counted for the learned codec.

Settings: 'baseline' is the protocol of the starter code (4:4:4 chroma,
standard Huffman tables, optimize=False); 'optimized' keeps 4:4:4 and lets
libjpeg build image-specific Huffman tables (optimize=True); 'subsampled420'
uses 4:2:0 chroma with optimize=True, the usual consumer setting.
"""
import argparse
import io
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gpu_data import load_split_uint8  # noqa: E402
from metrics import psnr_per_image, ssim_per_image  # noqa: E402

SETTINGS = {
    'baseline': dict(subsampling=0, optimize=False),
    'optimized': dict(subsampling=0, optimize=True),
    'subsampled420': dict(subsampling=2, optimize=True),
}
QUALITIES = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 95]


def scan_header_end(data):
    """Byte offset where entropy-coded data of the first scan begins."""
    pos = 2  # skip SOI
    while pos < len(data):
        if data[pos] != 0xFF:
            raise ValueError('lost marker sync')
        marker = data[pos + 1]
        length = struct.unpack('>H', data[pos + 2:pos + 4])[0]
        if marker == 0xDA:  # SOS: header length counts its own two length bytes
            return pos + 2 + length
        pos += 2 + length
    raise ValueError('no SOS marker')


def encode(array, quality, setting):
    image = Image.fromarray(array)
    buffer = io.BytesIO()
    image.save(buffer, format='JPEG', quality=int(quality), **SETTINGS[setting])
    data = buffer.getvalue()
    if data.count(b'\xff\xda') != 1 and setting == 'baseline':
        raise ValueError('expected a single baseline scan')
    header = scan_header_end(data)
    if data[-2:] != b'\xff\xd9':
        raise ValueError('missing EOI')
    with Image.open(io.BytesIO(data)) as decoded:
        recon = np.asarray(decoded.convert('RGB'))
    return recon, len(data), header, len(data) - header - 2


def center_crops(array, size):
    h, w = array.shape[1:3]
    top, left = (h - size) // 2, (w - size) // 2
    return np.ascontiguousarray(array[:, top:top + size, left:left + size])


def evaluate(images, names, qualities, settings, device, batch=128):
    rows = []
    target_all = torch.from_numpy(images).permute(0, 3, 1, 2)
    for setting in settings:
        for q in qualities:
            recons, sizes = [], []
            for arr in images:
                recon, file_b, header_b, payload_b = encode(arr, q, setting)
                recons.append(recon)
                sizes.append((file_b, header_b, payload_b))
            recon_all = torch.from_numpy(np.stack(recons)).permute(0, 3, 1, 2)
            ps, ss = [], []
            for s in range(0, len(images), batch):
                x = target_all[s:s + batch].to(device).float() / 255
                y = recon_all[s:s + batch].to(device).float() / 255
                ps.append(psnr_per_image(y, x).cpu())
                ss.append(ssim_per_image(y, x).cpu())
            ps, ss = torch.cat(ps).numpy(), torch.cat(ss).numpy()
            pixels = images.shape[1] * images.shape[2]
            for name, (f, h, p), pv, sv in zip(names, sizes, ps, ss):
                rows.append(dict(image=name, setting=setting, quality=q, pixels=pixels, file_bytes=f,
                                 header_bytes=h, payload_bytes=p, psnr=float(pv), ssim=float(sv)))
            print(f'{setting} Q{q}: {8 * np.mean([s[0] for s in sizes]) / pixels:.4f} bpp file, '
                  f'{8 * np.mean([s[2] for s in sizes]) / pixels:.4f} bpp payload, '
                  f'{ps.mean():.3f} dB, SSIM {ss.mean():.4f}', flush=True)
    return pd.DataFrame(rows)


def summarize(df):
    g = df.groupby(['setting', 'quality'])
    out = g.agg(images=('image', 'size'), pixels=('pixels', 'first'), file_bytes=('file_bytes', 'sum'),
                header_bytes_mean=('header_bytes', 'mean'), header_bytes_min=('header_bytes', 'min'),
                header_bytes_max=('header_bytes', 'max'), payload_bytes=('payload_bytes', 'sum'),
                psnr=('psnr', 'mean'), psnr_std=('psnr', 'std'), ssim=('ssim', 'mean'),
                ssim_std=('ssim', 'std')).reset_index()
    total_pixels = out['images'] * out['pixels']
    out['bpp_file'] = 8 * out['file_bytes'] / total_pixels
    out['bpp_payload'] = 8 * out['payload_bytes'] / total_pixels
    out['bpp_header'] = out['bpp_file'] - out['bpp_payload']
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', default='data/data_1um_bicubic')
    parser.add_argument('--split', default='test')
    parser.add_argument('--size', type=int, default=256)
    parser.add_argument('--out', type=Path, default=Path('results/compression/jpeg'))
    parser.add_argument('--settings', nargs='+', default=list(SETTINGS))
    parser.add_argument('--qualities', type=int, nargs='+', default=QUALITIES)
    parser.add_argument('--indices', type=Path, help='optional JSON list of image file names to use')
    parser.add_argument('--tag', default='crop256')
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    array, paths = load_split_uint8(args.data_root, args.split)
    names = [p.name for p in paths]
    if args.indices:
        wanted = json.loads(args.indices.read_text())
        pos = {n: i for i, n in enumerate(names)}
        sel = [pos[n] for n in wanted]
        array, names = np.asarray(array)[sel], wanted
    images = center_crops(np.asarray(array), args.size)
    df = evaluate(images, names, args.qualities, args.settings, device)
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / f'per_image_{args.tag}.csv.gz', index=False)
    summary = summarize(df)
    summary.to_csv(args.out / f'summary_{args.tag}.csv', index=False)
    print(summary[['setting', 'quality', 'bpp_file', 'bpp_payload', 'psnr', 'ssim']].to_string(index=False))


if __name__ == '__main__':
    main()
