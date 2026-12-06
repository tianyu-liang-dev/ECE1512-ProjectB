"""Hold a whole image split in memory as uint8 and serve random or centre crops.

The training split (12,616 RGB images of 272x272) takes 2.8 GB as uint8, so
the codec experiments sample crops directly from memory instead of decoding
PNG files in a data loader. The training split stays in host memory and only
each batch is copied to the GPU; the smaller evaluation splits can live on the
GPU. Decoded arrays are cached as .npy files the first time a split is read.
"""
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

EXTENSIONS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}


def list_split(root, split):
    folder = Path(root) / split
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTENSIONS)
    if not paths:
        raise FileNotFoundError(f'No images in {folder}')
    return paths


def _read(path):
    with Image.open(path) as image:
        return np.asarray(image.convert('RGB'), dtype=np.uint8)


def load_split_uint8(root, split, cache_dir='runs/cache'):
    """Return (array [N,H,W,3] uint8, list of paths); all images must share one size."""
    paths = list_split(root, split)
    key = hashlib.sha1('\n'.join(p.name for p in paths).encode()).hexdigest()[:10]
    cache = Path(cache_dir) / f'{split}_{len(paths)}_{key}.npy'
    if cache.exists():
        return np.load(cache, mmap_mode='r'), paths
    with ThreadPoolExecutor(16) as pool:
        arrays = list(pool.map(_read, paths))
    if len({a.shape for a in arrays}) != 1:
        raise ValueError('All images in a split must have the same size')
    stacked = np.stack(arrays)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, stacked)
    return stacked, paths


def slide_of(name):
    """Source slide of a crop: '000002_BC38_R04.png_crop_285.png' -> 'BC38.png'. Atlas images
    named <slide>_Rxx are regions of one slide and are grouped together."""
    return re.sub(r'_R\d+(?=\.png$)', '', re.sub(r'^\d+_', '', name).split('_crop_')[0])


def held_out_slides(cfg):
    path = cfg.get('exclude_slides_file')
    return json.loads(Path(path).read_text())['slides'] if path else None


class GPUSplit:
    def __init__(self, root, split, device, cache_dir='runs/cache', limit=None, storage=None, exclude_slides=None):
        array, self.paths = load_split_uint8(root, split, cache_dir)
        if limit:
            array, self.paths = array[:limit], self.paths[:limit]
        if exclude_slides:
            keep = [i for i, q in enumerate(self.paths) if slide_of(q.name) not in set(exclude_slides)]
            array, self.paths = array[keep], [self.paths[i] for i in keep]
        storage = device if storage is None else storage
        self.images = torch.from_numpy(np.ascontiguousarray(array)).permute(0, 3, 1, 2).to(storage)
        self.device = device

    def __len__(self):
        return self.images.shape[0]

    def center_crops(self, size):
        h, w = self.images.shape[-2:]
        top, left = (h - size) // 2, (w - size) // 2
        return self.images[:, :, top:top + size, left:left + size]

    def batches(self, size, batch_size):
        """Deterministic centre crops in file order, as float tensors in [0, 1]."""
        crops = self.center_crops(size)
        for start in range(0, len(self), batch_size):
            yield crops[start:start + batch_size].to(self.device).float() / 255.0

    def random_epoch(self, size, batch_size, generator):
        """One pass in random order with a random crop and random flips per image."""
        n, _, h, w = self.images.shape
        order = torch.randperm(n, generator=generator)
        for start in range(0, n - batch_size + 1, batch_size):
            idx = order[start:start + batch_size]
            tops = torch.randint(0, h - size + 1, (batch_size,), generator=generator)
            lefts = torch.randint(0, w - size + 1, (batch_size,), generator=generator)
            flips = torch.rand(batch_size, 2, generator=generator) < 0.5
            crops = []
            for i, t, l, f in zip(idx.tolist(), tops.tolist(), lefts.tolist(), flips.tolist()):
                c = self.images[i, :, t:t + size, l:l + size]
                if f[0]:
                    c = c.flip(-1)
                if f[1]:
                    c = c.flip(-2)
                crops.append(c)
            yield torch.stack(crops).to(self.device, non_blocking=True).float() / 255.0


def center_crops_array(array, size):
    """Centre crops of an [N,H,W,3] array as a contiguous uint8 array."""
    h, w = array.shape[1:3]
    top, left = (h - size) // 2, (w - size) // 2
    return np.ascontiguousarray(array[:, top:top + size, left:left + size])
