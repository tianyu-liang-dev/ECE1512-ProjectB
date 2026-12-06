"""JPEG background figure: quantization step sizes actually written by libjpeg for several Q,
plus a test crop at Q=10 showing blocking and ringing. Writes figures/jpeg_quantization.png."""
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from plot_style import COLORS, PAGE, plt, save, setup  # noqa: E402

ZIGZAG = [0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6,
          7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31,
          39, 46, 53, 60, 61, 54, 47, 55, 62, 63]


def tables(q, image):
    b = io.BytesIO()
    image.save(b, format='JPEG', quality=q, subsampling=0, optimize=False)
    with Image.open(io.BytesIO(b.getvalue())) as im:
        qt = im.quantization  # dict: table id -> 64 values in natural (row-major) order
    return {k: list(v) for k, v in qt.items()}, b.getvalue()


def main():
    setup()
    test = sorted((ROOT / 'data' / 'data_1um_bicubic' / 'test').glob('*.png'))
    # Deterministic choice: the test image at the 75th percentile of mean gradient magnitude
    # (computed on the clean image only), so the example is neither flat background nor extreme.
    def energy(p):
        g = np.asarray(Image.open(p).convert('L'), dtype=np.float64)
        return np.abs(np.diff(g, axis=0)).mean() + np.abs(np.diff(g, axis=1)).mean()
    ranked = sorted(test, key=energy)
    name = ranked[int(0.75 * (len(ranked) - 1))]
    with Image.open(name) as im:
        im = im.convert('RGB')
        im = im.crop((8, 8, 264, 264))
    fig = plt.figure(figsize=(PAGE, 1.75))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.6, 1, 1, 1], wspace=0.08)
    ax = fig.add_subplot(gs[0])
    record = {}
    for q, color in [(10, COLORS['red']), (20, COLORS['jpeg']), (30, COLORS['yellow']), (50, COLORS['cnn']),
                     (90, COLORS['dnn'])]:
        qt, _ = tables(q, im)
        record[q] = qt
        ax.plot(range(64), [qt[0][k] for k in ZIGZAG], color=color, lw=1.0, label=f'Q = {q}')
    ax.set(xlabel='coefficient index (zig-zag order)', ylabel='luma step size', yscale='log')
    ax.legend(ncol=5, loc='lower center', bbox_to_anchor=(0.5, 1.0), handlelength=1.2, columnspacing=0.8)
    _, data10 = tables(10, im)
    rec10 = np.asarray(Image.open(io.BytesIO(data10)).convert('RGB'))
    clean = np.asarray(im)
    z = slice(96, 160)
    for i, (img, title) in enumerate([(clean, 'clean (zoom)'), (rec10, 'JPEG Q10 (zoom)'),
                                      (np.abs(rec10.astype(float) - clean).mean(-1), '|error|, 8x8 grid')]):
        a = fig.add_subplot(gs[i + 1])
        if img.ndim == 2:
            a.imshow(img[z, z], cmap='magma', interpolation='nearest')
            for t in range(0, 64, 8):
                a.axhline(t - 0.5, color='white', lw=0.3, alpha=0.6)
                a.axvline(t - 0.5, color='white', lw=0.3, alpha=0.6)
        else:
            a.imshow(img[z, z], interpolation='nearest')
        a.set_title(title, fontsize=7, pad=2)
        for sp in a.spines.values():
            sp.set_visible(False)
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
    save(fig, ROOT / 'figures' / 'jpeg_quantization.png')
    out = ROOT / 'results' / 'jpeg_quantization_tables.json'
    out.write_text(json.dumps(dict(image=name.name, crop='8:264', luma_and_chroma_tables=record), indent=1))
    print({q: (min(t[0]), max(t[0])) for q, t in record.items()})


if __name__ == '__main__':
    main()
