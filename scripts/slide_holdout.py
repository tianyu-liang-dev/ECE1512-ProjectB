"""Choose source slides for the slide-held-out robustness check.

The supplied train/val/test folders are split at crop level: every test slide
also contributes crops to the training split. Atlas images named <slide>_Rxx
are regions of one slide, so slides are identified with the suffix removed
(94 test images from 62 slides). For the robustness check, 13 of the 62 test
slides (about a fifth) are drawn at random (seed 1512); retraining then excludes
every training and validation crop that comes from these slides, all regions
included, and test crops from these slides are compared between the original
and retrained models.
Output: results/slide_holdout.json
"""
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'data_1um_bicubic'


def slide_of(name):
    """Source slide of a crop: '000002_BC38_R04.png_crop_285.png' -> 'BC38.png'. Atlas images
    named <slide>_Rxx are regions of one slide and are grouped together."""
    return re.sub(r'_R\d+(?=\.png$)', '', re.sub(r'^\d+_', '', Path(name).name).split('_crop_')[0])


def main(n=13, seed=1512):
    slides = {s: sorted({slide_of(p.name) for p in (DATA / s).iterdir()}) for s in ('train', 'val', 'test')}
    held = sorted(random.Random(seed).sample(slides['test'], n))
    counts = {s: sum(slide_of(p.name) in held for p in (DATA / s).iterdir()) for s in ('train', 'val', 'test')}
    out = dict(seed=seed, slides=held, crops_from_held_out_slides=counts,
               slides_per_split={s: len(v) for s, v in slides.items()},
               test_slides_also_in_train=len(set(slides['test']) & set(slides['train'])))
    (ROOT / 'results' / 'slide_holdout.json').write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
