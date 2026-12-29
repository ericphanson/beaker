"""Average the weights of two checkpoints of the same training, to get a model between them.

    python blend.py ONE.pt OTHER.pt --share 0.3 --out BLEND.pt      70% of ONE and 30% of OTHER
"""

import argparse
from pathlib import Path

import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("one", type=Path)
parser.add_argument("other", type=Path)
parser.add_argument("--share", type=float, required=True, help="of the second checkpoint")
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
one, other = (torch.load(p, map_location="cpu", weights_only=True) for p in (args.one, args.other))
one["model"] = {
    key: torch.lerp(value, other["model"][key], args.share) if value.is_floating_point() else value
    for key, value in one["model"].items()
}
torch.save(one, args.out)
