"""Rate-distortion curves of two non-JPEG standard codecs available through Pillow.

  webp      libwebp lossy (4:2:0 YUV, method=6), quality 0..100
  jpeg2000  OpenJPEG, irreversible 9/7 wavelet with the irreversible color
            transform (mct=1; Pillow's default is no color transform), one
            quality layer at a target compression ratio (24 / target bpp)

Every test image (256x256 center crop) is encoded and decoded; the rate is the
size of the whole file. Neither format separates headers as cleanly as JPEG, so
only whole-file rates are reported, to be compared with the codec's complete
bitstream. Written to results/compression/other/.
"""
import argparse
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gpu_data import load_split_uint8  # noqa: E402
from jpeg_baseline import center_crops  # noqa: E402
from metrics import psnr_per_image, ssim_per_image  # noqa: E402

WEBP_QUALITIES = [0, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95]
J2K_TARGET_BPP = [0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0]


def encode(array, codec, param):
    buffer = io.BytesIO()
    image = Image.fromarray(array)
    if codec == 'webp':
        image.save(buffer, format='WEBP', quality=int(param), method=6)
    else:
        image.save(buffer, format='JPEG2000', irreversible=True, mct=1, quality_mode='rates',
                   quality_layers=[24.0 / param])
    data = buffer.getvalue()
    with Image.open(io.BytesIO(data)) as decoded:
        recon = np.asarray(decoded.convert('RGB'))
    return recon, len(data)


def evaluate(images, names, device, batch=128):
    rows = []
    target_all = torch.from_numpy(images).permute(0, 3, 1, 2)
    pixels = images.shape[1] * images.shape[2]
    for codec, params in (('webp', WEBP_QUALITIES), ('jpeg2000', J2K_TARGET_BPP)):
        for param in params:
            out = [encode(a, codec, param) for a in images]
            recon_all = torch.from_numpy(np.stack([o[0] for o in out])).permute(0, 3, 1, 2)
            ps, ss = [], []
            for s in range(0, len(images), batch):
                x = target_all[s:s + batch].to(device).float() / 255
                y = recon_all[s:s + batch].to(device).float() / 255
                ps.append(psnr_per_image(y, x).cpu())
                ss.append(ssim_per_image(y, x).cpu())
            ps, ss = torch.cat(ps).numpy(), torch.cat(ss).numpy()
            for name, (_, nbytes), pv, sv in zip(names, out, ps, ss):
                rows.append(dict(image=name, setting=codec, quality=param, pixels=pixels, file_bytes=nbytes,
                                 psnr=float(pv), ssim=float(sv)))
            print(f'{codec} {param}: {8 * np.mean([o[1] for o in out]) / pixels:.4f} bpp, '
                  f'{ps.mean():.3f} dB, SSIM {ss.mean():.4f}', flush=True)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', default='data/data_1um_bicubic')
    parser.add_argument('--out', type=Path, default=Path('results/compression/other'))
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    array, paths = load_split_uint8(args.data_root, 'test')
    names = [p.name for p in paths]
    images = center_crops(np.asarray(array), 256)
    df = evaluate(images, names, device)
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / 'per_image_crop256.csv.gz', index=False)
    g = df.groupby(['setting', 'quality'])
    summary = g.agg(images=('image', 'size'), pixels=('pixels', 'first'), file_bytes=('file_bytes', 'sum'),
                    psnr=('psnr', 'mean'), ssim=('ssim', 'mean')).reset_index()
    summary['bpp_file'] = 8 * summary.file_bytes / (summary.images * summary.pixels)
    summary.to_csv(args.out / 'summary_crop256.csv', index=False)
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
