"""Write the list of the 256 test images used by the starter notebook's evaluation.

The starter notebook shuffles the sorted test list with random.Random(seed + 2)
(seed 1512) and keeps positions 128..383; this script replicates that so the
"official" 64x64 protocol can be evaluated on exactly the same images.
Output: results/compression/official_protocol_test_images.json
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'compression'))
from gpu_data import list_split  # noqa: E402


def main(seed=1512):
    paths = list(list_split(str(ROOT / 'data' / 'data_1um_bicubic'), 'test'))
    random.Random(seed + 2).shuffle(paths)
    names = [p.name for p in paths[128:384]]
    out = ROOT / 'results' / 'compression' / 'official_protocol_test_images.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(names, indent=0))
    print(len(names), 'images ->', out.relative_to(ROOT))


if __name__ == '__main__':
    main()
