"""Train one learned-compression (RDVQ-style VQ) configuration.

Usage (from the repository root):
    python compression/train.py --config configs/compression/<name>.json

The model, rate term and checkpoint format are those of the starter code
(model.py, engine.py). This script adds a GPU-resident data pipeline, a
configurable epoch budget, and per-epoch logging of both quantization paths
(soft training path and hard evaluation path) on the validation split.
The learning rate follows a cosine decay to lr_end_ratio * lr over the epochs
(the temperature is annealed geometrically over the same epochs).
Checkpoints are selected on the hard-path validation loss MSE + lambda * bpp_est.

Warm start: runs that share the architecture (width, latent_dim, levels, K) and
seed share one cached initialization (continuous autoencoder warm-up, k-means
codebook, prior initialization), stored under runs/compression/_warmstart/.
Runs in a lambda sweep therefore differ only in the factor being varied. A
warm-up whose training MSE does not decrease is rejected and redone with a new
seed (seed + 100 * attempt); the attempt used is recorded in warmup.json.
"""
import argparse
import hashlib
import os
import csv
import json
import math
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from data import seed_everything  # noqa: E402
from gpu_data import GPUSplit, held_out_slides  # noqa: E402
from model import CompressionModel  # noqa: E402
from quantize import soft_quantize  # noqa: E402
from metrics import psnr_per_image, ssim_per_image  # noqa: E402
from warm_start import warm_start  # noqa: E402

DEFAULTS = dict(
    out_dir='runs/compression/base', data_root='data/data_1um_bicubic', seed=1512,
    model=dict(width=64, latent_dim=16, levels=2, codebook_size=256, straight_through=True),
    crop_size=128, batch_size=32, eval_size=256, epochs=40, lr=2e-4, rate_weight=1e-3,
    warm_start=True, warm_start_epochs=3, warm_start_vectors=32768,
    temperature_start=None, temperature_end_ratio=0.2, train_limit=None, init_prior=True,
    warm_start_dir='runs/compression/_warmstart', min_val_psnr=20.0, lr_end_ratio=0.1,
)


@torch.no_grad()
def init_prior_from_data(model, loader, device, max_batches=100):
    """Entropy-model initialization: set the categorical prior to the smoothed
    frequencies of the hard indices that the warm-started encoder produces on
    training crops (analogue of RDVQ's separate entropy-model pre-training stage)."""
    k = model.config['codebook_size']
    counts = torch.ones(k, device=device)
    for i, x in enumerate(loader):
        if i >= max_batches:
            break
        z = model.encode(x.to(device))
        flat = z.permute(0, 2, 3, 1).reshape(-1, z.shape[1])
        counts += torch.bincount(model.hard_indices(flat), minlength=k)
    p = counts / counts.sum()
    model.prior_logits.copy_(p.log() - p.log().mean())
    return dict(batches=min(max_batches, i + 1), cross_entropy_bits=float(-(p * p.log2()).sum()))


class EpochIterable:
    """Lets the starter warm_start() iterate over fresh random epochs."""
    def __init__(self, split, size, batch_size, generator):
        self.split, self.size, self.batch_size, self.generator = split, size, batch_size, generator

    def __iter__(self):
        return self.split.random_epoch(self.size, self.batch_size, self.generator)


def warm_start_key(cfg):
    m = cfg['model']
    fields = dict(width=m['width'], latent_dim=m['latent_dim'], levels=m['levels'],
                  codebook_size=m['codebook_size'], seed=cfg['seed'], crop_size=cfg['crop_size'],
                  batch_size=cfg['batch_size'], epochs=cfg['warm_start_epochs'],
                  vectors=cfg['warm_start_vectors'], init_prior=cfg['init_prior'],
                  train_limit=cfg['train_limit'])
    if cfg.get('exclude_slides_file'):
        # key on the excluded slides themselves, so a redrawn list never reuses a stale warm start
        fields['excluded_slides'] = sorted(held_out_slides(cfg))
    text = json.dumps(fields, sort_keys=True)
    return hashlib.sha1(text.encode()).hexdigest()[:12], fields


def warm_start_ok(init):
    mse = init['training_mse']
    return all(math.isfinite(v) for v in mse) and mse[-1] < mse[0]


def shared_warm_start(cfg, train, device, attempts=3):
    """Return (state_dict, init_info, generator_state), computing and caching it once."""
    key, fields = warm_start_key(cfg)
    cache = Path(cfg['warm_start_dir']) / f'{key}.pt'
    cache.parent.mkdir(parents=True, exist_ok=True)
    lock = cache.with_suffix('.lock')
    while True:
        if cache.exists():
            blob = torch.load(cache, map_location=device, weights_only=False)
            return blob['state_dict'], blob['init'], blob['generator_state']
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            # a lock left behind by a crashed run (a warm-up takes minutes, not hours)
            if lock.exists() and time.time() - lock.stat().st_mtime > 3 * 3600:
                lock.unlink(missing_ok=True)
            time.sleep(10)
    try:
        rejected = []
        for attempt in range(attempts):
            seed = cfg['seed'] + 100 * attempt
            seed_everything(seed)
            generator = torch.Generator().manual_seed(seed)
            model = CompressionModel(soft_quantize, **cfg['model']).to(device)
            init = warm_start(model, EpochIterable(train, cfg['crop_size'], cfg['batch_size'], generator),
                              device, epochs=cfg['warm_start_epochs'], max_vectors=cfg['warm_start_vectors'])
            if warm_start_ok(init):
                break
            print(f'warm-up attempt {attempt} diverged (MSE {init["training_mse"]}); retrying', flush=True)
            rejected.append(dict(seed=seed, training_mse=init['training_mse']))
        else:
            raise RuntimeError(f'warm-up diverged in all {attempts} attempts: {rejected}')
        if cfg['init_prior']:
            init['prior_init'] = init_prior_from_data(
                model, EpochIterable(train, cfg['crop_size'], cfg['batch_size'], generator), device)
        init.update(key=key, key_fields=fields, warm_start_seed=seed, rejected_attempts=rejected)
        blob = dict(state_dict=model.state_dict(), init=init, generator_state=generator.get_state())
        torch.save(blob, cache.with_suffix('.tmp'))
        os.replace(cache.with_suffix('.tmp'), cache)
        return blob['state_dict'], init, blob['generator_state']
    finally:
        os.close(fd)
        os.remove(lock)


def validate(model, split, size, temperature, rate_weight, batch_size=16):
    """Hard-path metrics (what is deployed) and soft-path metrics (what is trained) on one split."""
    model.eval()
    sums = dict(mse=0., psnr=0., ssim=0., estimated_bpp=0., soft_mse=0., soft_psnr=0.,
                soft_bpp=0., max_probability=0.)
    used = torch.zeros(model.config['codebook_size'], dtype=torch.long, device=split.device)
    n = 0
    for x in split.batches(size, batch_size):
        paths = model.forward_paths(x, temperature)
        hard, soft = paths['hard_reconstruction'], paths['soft_reconstruction']
        b = len(x)
        mse = (hard - x).square().flatten(1).mean(1)
        smse = (soft - x).square().flatten(1).mean(1)
        sums['mse'] += mse.sum().item()
        sums['psnr'] += psnr_per_image(hard, x).sum().item()
        sums['ssim'] += ssim_per_image(hard, x).sum().item()
        sums['estimated_bpp'] += paths['hard_bpp'].item() * b
        sums['soft_mse'] += smse.sum().item()
        sums['soft_psnr'] += psnr_per_image(soft, x).sum().item()
        sums['soft_bpp'] += paths['soft_bpp'].item() * b
        sums['max_probability'] += paths['max_probability'].item() * b
        used += torch.bincount(paths['indices'].flatten(), minlength=len(used))
        n += b
    out = {k: v / n for k, v in sums.items()}
    p = used.double() / used.sum()
    nz = p[p > 0]
    out['codewords_used'] = int((used > 0).sum())
    out['index_entropy_bits'] = float(-(nz * nz.log2()).sum())
    out['loss'] = out['mse'] + rate_weight * out['estimated_bpp']
    return out


def run(cfg):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out_dir = Path(cfg['out_dir'])
    if (out_dir / 'best.pt').exists():
        raise FileExistsError(f'{out_dir} already holds a trained model')
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(cfg['seed'])
    generator = torch.Generator().manual_seed(cfg['seed'])
    held = held_out_slides(cfg)
    train = GPUSplit(cfg['data_root'], 'train', device, limit=cfg['train_limit'], storage='cpu', exclude_slides=held)
    val = GPUSplit(cfg['data_root'], 'val', device, exclude_slides=held)
    model = CompressionModel(soft_quantize, **cfg['model']).to(device)
    cfg = dict(cfg, train_images=len(train), val_images=len(val),
               parameters=sum(p.numel() for p in model.parameters()))
    started = time.perf_counter()
    init = None
    if cfg['warm_start']:
        state, init, generator_state = shared_warm_start(cfg, train, device)
        model.load_state_dict(state)
        generator.set_state(generator_state.cpu())
        (out_dir / 'warmup.json').write_text(json.dumps(init, indent=2))
    t_start = cfg['temperature_start'] or (init['temperature_start'] if init else 0.05)
    t_end = t_start * cfg['temperature_end_ratio']
    cfg.update(temperature_start=t_start, temperature_end=t_end)
    (out_dir / 'config.json').write_text(json.dumps(cfg, indent=2))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    lr_end = cfg['lr'] * cfg['lr_end_ratio']
    lam, epochs = float(cfg['rate_weight']), int(cfg['epochs'])
    best, history = math.inf, []
    for epoch in range(epochs):
        tau = t_start * (t_end / t_start) ** (epoch / max(epochs - 1, 1))
        lr = lr_end + 0.5 * (cfg['lr'] - lr_end) * (1 + math.cos(math.pi * epoch / max(epochs - 1, 1)))
        for group in optimizer.param_groups:
            group['lr'] = lr
        model.train()
        totals = dict(loss=0., mse=0., bpp=0.)
        count, t0 = 0, time.perf_counter()
        for x in train.random_epoch(cfg['crop_size'], cfg['batch_size'], generator):
            optimizer.zero_grad(set_to_none=True)
            result = model(x, temperature=tau)
            mse = (result['reconstruction'] - x).square().mean()
            loss = mse + lam * result['estimated_bpp']
            if not torch.isfinite(loss):
                raise FloatingPointError('non-finite loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            b = len(x)
            totals['loss'] += loss.item() * b
            totals['mse'] += mse.item() * b
            totals['bpp'] += result['estimated_bpp'].item() * b
            count += b
        val_metrics = validate(model, val, cfg['eval_size'], tau, lam)
        row = dict(epoch=epoch + 1, temperature=tau, lr=lr, train_loss=totals['loss'] / count,
                   train_mse=totals['mse'] / count, train_soft_bpp=totals['bpp'] / count,
                   seconds=time.perf_counter() - t0, **{f'val_{k}': v for k, v in val_metrics.items()})
        history.append(row)
        state = dict(state_dict=model.state_dict(), model_config=model.config, train_config=cfg,
                     epoch=epoch + 1, validation=val_metrics)
        if val_metrics['loss'] < best:
            best = val_metrics['loss']
            torch.save(state, out_dir / 'best.pt')
        torch.save(state, out_dir / 'last.pt')
        with (out_dir / 'history.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        print(f"epoch {epoch + 1}/{epochs} tau={tau:.4g} train={row['train_loss']:.5f} | val hard "
              f"{val_metrics['psnr']:.2f} dB {val_metrics['estimated_bpp']:.4f} bpp, soft "
              f"{val_metrics['soft_psnr']:.2f} dB {val_metrics['soft_bpp']:.4f} bpp, used "
              f"{val_metrics['codewords_used']} ({row['seconds']:.0f} s)", flush=True)
    best_row = min(history, key=lambda r: r['val_loss'])
    if best_row['val_psnr'] < cfg['min_val_psnr']:
        (out_dir / 'FAILED').write_text(f"selected epoch has val PSNR {best_row['val_psnr']:.2f} dB\n")
        raise RuntimeError(f"training failed: selected val PSNR {best_row['val_psnr']:.2f} dB")
    resources = dict(device=str(device), gpu=torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
                     training_seconds=time.perf_counter() - started, parameters=cfg['parameters'],
                     best_epoch=best_row['epoch'],
                     peak_gpu_mib=torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == 'cuda' else None)
    (out_dir / 'resources.json').write_text(json.dumps(resources, indent=2))
    print('done', resources, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out_dir')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--train_limit', type=int)
    args = parser.parse_args()
    cfg = json.loads(json.dumps(DEFAULTS))
    user = json.loads(args.config.read_text())
    model_cfg = dict(cfg['model'], **user.pop('model', {}))
    cfg.update(user)
    cfg['model'] = model_cfg
    for key in ('out_dir', 'epochs', 'train_limit'):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    run(cfg)


if __name__ == '__main__':
    main()
