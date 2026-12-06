"""Copy trained Part 1 runs into checkpoints/ and select the reported model on validation PSNR only.

The primary model is fixed in advance: the starter architecture (32 channels,
5 layers) trained with the L1 loss on the rubric quality set {10,15,20,25,30},
seed 42. Seeds 43 and 44 measure run-to-run spread; the other runs are
ablations. Within each run the checkpoint is the epoch with the highest
validation PSNR. No test image is read here.
"""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'runs' / 'restoration'
CKPT = ROOT / 'checkpoints' / 'restoration'
OUT = ROOT / 'results' / 'restoration'


def main():
    import torch
    table = {}
    for run in sorted(RUNS.iterdir()):
        if not (run / 'resources.json').exists():
            continue
        dest = CKPT / run.name
        dest.mkdir(parents=True, exist_ok=True)
        for f in ('best.pt', 'history.json', 'config.json', 'resources.json'):
            shutil.copy2(run / f, dest / f)
        ck = torch.load(run / 'best.pt', map_location='cpu', weights_only=True)
        table[run.name] = dict(val_restored_psnr=ck['validation']['restored_psnr'],
                               val_input_psnr=ck['validation']['input_psnr'],
                               val_restored_ssim=ck['validation']['restored_ssim'],
                               epoch=ck['epoch'], qualities=ck['args']['qualities'],
                               channels=ck['args']['channels'], depth=ck['args']['depth'],
                               loss=ck['args']['loss'], seed=ck['args']['seed'])
    selected = 'main_s42'
    assert table[selected]['loss'] == 'l1' and table[selected]['channels'] == 32
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'selection.json').write_text(json.dumps(dict(
        rule='primary configuration fixed in advance (starter architecture, L1, rubric Q set, seed 42); checkpoint epoch chosen on validation PSNR',
        selected=selected, runs=table), indent=2))
    print('selected', selected)
    for k, v in table.items():
        print(k, round(v['val_restored_psnr'], 4), v['epoch'])


if __name__ == '__main__':
    main()
