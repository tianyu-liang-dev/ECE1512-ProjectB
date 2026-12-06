"""Training for the residual JPEG-restoration CNN (x_hat = y + f_theta(y)).

Usage (from the repository root):
    python restoration/train.py --config configs/restoration/main.json
Command-line flags override the JSON values.
"""
import argparse
import copy
import json
import re
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import JPEGRestorationDataset  # noqa: E402
from model import ResidualRestorationCNN, count_parameters  # noqa: E402
from metrics import psnr, batch_ssim  # noqa: E402

DEFAULTS = dict(train_dir='data/data_1um_bicubic/train', val_dir='data/data_1um_bicubic/val',
                test_dir='data/data_1um_bicubic/test', out_dir='runs/restoration/main',
                epochs=30, batch_size=16, patch_size=256, eval_patch_size=256, channels=32,
                depth=5, qualities=[10, 15, 20, 25, 30], lr=2e-4, weight_decay=1e-4,
                loss='l1', num_workers=8, seed=42)


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def criterion(pred, target, kind='l1'):
    """Spatial reconstruction loss: mean |x_hat - x| (default) or mean (x_hat - x)^2."""
    if kind == 'l1':
        return F.l1_loss(pred, target)
    if kind == 'mse':
        return F.mse_loss(pred, target)
    raise ValueError(f'unknown loss {kind}')


def train_one_batch(model, degraded, clean, loss_fn, optimizer, scaler, device):
    degraded = degraded.to(device, non_blocking=True)
    clean = clean.to(device, non_blocking=True)
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
        restored = model(degraded)
    # The loss is evaluated in float32 even when the convolutions run in fp16.
    loss = loss_fn(restored.float(), clean)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    return float(loss.detach().item())


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    totals = {'input_psnr': 0.0, 'restored_psnr': 0.0, 'input_ssim': 0.0, 'restored_ssim': 0.0}
    count = 0
    for degraded, clean, _ in loader:
        degraded, clean = degraded.to(device), clean.to(device)
        restored = model(degraded)
        n = clean.shape[0]
        totals['input_psnr'] += psnr(degraded, clean).sum().item()
        totals['restored_psnr'] += psnr(restored, clean).sum().item()
        totals['input_ssim'] += batch_ssim(degraded, clean).item() * n
        totals['restored_ssim'] += batch_ssim(restored, clean).item() * n
        count += n
    if not count:
        raise ValueError('Validation loader is empty.')
    return {key: value / count for key, value in totals.items()}


def _worker_init(worker_id):
    # Each worker gets its own deterministic Python/NumPy stream for crops, flips and Q.
    seed = torch.initial_seed() % 2 ** 32
    random.seed(seed)
    np.random.seed(seed)


def slide_of(name):
    """Source slide of a crop: '000002_BC38_R04.png_crop_285.png' -> 'BC38.png'. Atlas images
    named <slide>_Rxx are regions of one slide and are grouped together."""
    return re.sub(r'_R\d+(?=\.png$)', '', re.sub(r'^\d+_', '', name).split('_crop_')[0])


def make_loaders(cfg, device):
    train_set = JPEGRestorationDataset(cfg['train_dir'], cfg['patch_size'], cfg['qualities'], train=True)
    val_set = JPEGRestorationDataset(cfg['val_dir'], cfg['eval_patch_size'], cfg['qualities'], train=False)
    if cfg.get('exclude_slides_file'):
        # Robustness check: drop every crop from the listed source slides (scripts/slide_holdout.py).
        held = set(json.loads(Path(cfg['exclude_slides_file']).read_text())['slides'])
        for ds in (train_set, val_set):
            ds.paths = [p for p in ds.paths if slide_of(p.name) not in held]
        print(f'excluding {len(held)} slides: {len(train_set.paths)} train / {len(val_set.paths)} val crops', flush=True)
    generator = torch.Generator().manual_seed(cfg['seed'])
    common = dict(batch_size=cfg['batch_size'], num_workers=cfg['num_workers'],
                  pin_memory=(device.type == 'cuda'), worker_init_fn=_worker_init,
                  persistent_workers=cfg['num_workers'] > 0)
    return (DataLoader(train_set, shuffle=True, generator=generator, drop_last=True, **common),
            DataLoader(val_set, shuffle=False, **common))


def train_experiment(cfg, device=None):
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = copy.deepcopy(cfg)
    seed_everything(cfg['seed'])
    out_dir = Path(cfg['out_dir'])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'config.json').write_text(json.dumps(cfg, indent=2))
    train_loader, val_loader = make_loaders(cfg, device)
    model = ResidualRestorationCNN(cfg['channels'], cfg['depth']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg['epochs'])
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))
    loss_fn = lambda p, t: criterion(p, t, cfg['loss'])  # noqa: E731
    print(f"{out_dir.name}: {count_parameters(model):,} parameters, loss={cfg['loss']}, "
          f"Q={cfg['qualities']}, device={device}", flush=True)
    best_psnr, history, started = -float('inf'), [], time.perf_counter()
    for epoch in range(1, cfg['epochs'] + 1):
        model.train()
        total, count, t0 = 0.0, 0, time.perf_counter()
        lr = optimizer.param_groups[0]['lr']
        for degraded, clean, _ in train_loader:
            loss = train_one_batch(model, degraded, clean, loss_fn, optimizer, scaler, device)
            total += loss * clean.shape[0]
            count += clean.shape[0]
        scheduler.step()
        metrics = validate(model, val_loader, device)
        metrics.update(train_loss=total / count, epoch=epoch, lr=lr,
                       epoch_seconds=time.perf_counter() - t0)
        history.append(metrics)
        checkpoint = {'model': model.state_dict(), 'args': cfg, 'epoch': epoch, 'validation': metrics}
        torch.save(checkpoint, out_dir / 'last.pt')
        if metrics['restored_psnr'] > best_psnr:
            best_psnr = metrics['restored_psnr']
            torch.save(checkpoint, out_dir / 'best.pt')
        (out_dir / 'history.json').write_text(json.dumps(history, indent=2))
        print(f"epoch {epoch}/{cfg['epochs']} loss={metrics['train_loss']:.5f} "
              f"val PSNR {metrics['input_psnr']:.3f} -> {metrics['restored_psnr']:.3f} dB, "
              f"SSIM {metrics['input_ssim']:.4f} -> {metrics['restored_ssim']:.4f} "
              f"({metrics['epoch_seconds']:.0f} s)", flush=True)
    resources = dict(device=str(device), gpu=(torch.cuda.get_device_name(0) if device.type == 'cuda' else None),
                     training_seconds=time.perf_counter() - started, parameters=count_parameters(model),
                     best_epoch=max(history, key=lambda r: r['restored_psnr'])['epoch'])
    (out_dir / 'resources.json').write_text(json.dumps(resources, indent=2))
    return history


def main():
    parser = argparse.ArgumentParser(description='Train the residual JPEG-restoration CNN')
    parser.add_argument('--config', type=Path)
    for key, value in DEFAULTS.items():
        if isinstance(value, list):
            parser.add_argument(f'--{key}', type=int, nargs='+')
        else:
            parser.add_argument(f'--{key}', type=type(value))
    args = parser.parse_args()
    cfg = dict(DEFAULTS)
    if args.config:
        cfg.update(json.loads(args.config.read_text()))
    cfg.update({k: v for k, v in vars(args).items() if k != 'config' and v is not None})
    train_experiment(cfg)


if __name__ == '__main__':
    main()
