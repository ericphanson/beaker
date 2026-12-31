"""Write a trained head as an ONNX file, and compare it with the original.

    python export.py FEATURES HEAD.pt OUT.onnx [--birds 1] [--limit 0.6]

The inputs are the four maps of the detector, and for each bird the final feature of its query and its box. The outputs
are, for each bird and joint, the logits of its place on the grid, and a score, which is the logit of being visible minus
the limit. A joint is visible if its score is above 0. The engine for browsers accepts convolutions of one bird at a time
only.
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import onnxslim
import torch
import torch.nn.functional as F
from features import GRID, MAPS, ROOM
from head import Head
from torch import nn

SIZES = {"653": (64, 80), "784": (256, 80), "7aa": (256, 40), "7d0": (256, 20)}


class Joints(nn.Module):
    """The head with the sampling of the maps and the principal components in front of it."""

    def __init__(self, basis: dict, head: Head, limit: float):
        super().__init__()
        self.head, self.limit = head, limit
        self.parts = nn.ModuleList()
        for name in MAPS:
            rows = torch.from_numpy(basis[f"{name} rows"])
            part = nn.Conv2d(rows.shape[1], rows.shape[0], 1)
            part.weight.data = rows[:, :, None, None]
            part.bias.data = -rows @ torch.from_numpy(basis[f"{name} mean"])
            self.parts.append(part)
        at = ((torch.arange(GRID) + 0.5) / GRID - 0.5) * ROOM
        y, x = torch.meshgrid(at, at, indexing="ij")
        self.register_buffer("places", torch.stack([x, y], -1).flatten(0, 1)[None])

    def forward(self, *inputs):
        *maps, queries, boxes = inputs
        places = (boxes[:, None, :2] + self.places * boxes[:, None, 2:]) * 2 - 1
        places = places.reshape(1, -1, GRID, 2)
        cells = []
        for part, values in zip(self.parts, maps):
            # The birds are below each other, so that all are sampled at once.
            found = part(F.grid_sample(values, places, align_corners=False))
            found = found.reshape(found.shape[1], -1, GRID, GRID).transpose(0, 1)
            cells.append(found)
        cells = torch.cat(cells, 1).clamp(-4, 127 / 32)
        place, seen = self.head(cells, queries, boxes)
        return place, seen - self.limit


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("features", type=Path)
    parser.add_argument("head", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--birds", type=int, default=1)
    parser.add_argument("--limit", type=float, default=0.0)
    args = parser.parse_args()
    saved = torch.load(args.head)
    known = saved["args"]
    head = Head(sum(MAPS.values()), known["width"], known["dilations"])
    head.load_state_dict(saved["head"])
    basis = dict(np.load(args.features / "basis.npz"))
    joints = Joints(basis, head, args.limit).eval()
    torch.manual_seed(0)
    boxes = torch.rand(args.birds, 4) * 0.4 + 0.3
    maps = [torch.randn(1, count, side, side) for count, side in SIZES.values()]
    given = (*maps, torch.randn(args.birds, 256), boxes)
    names = [*(f"map {name}" for name in MAPS), "queries", "boxes"]
    torch.onnx.export(
        joints,
        given,
        args.out,
        input_names=names,
        output_names=["places", "seen"],
        opset_version=17,
        dynamo=False,
    )
    onnxslim.slim(str(args.out), str(args.out))
    session = onnxruntime.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    found = session.run(None, {n: v.numpy() for n, v in zip(names, given)})
    with torch.inference_mode():
        for name, a, b in zip(["places", "seen"], found, joints(*given)):
            print(f"{name}: differs by {np.abs(a - b.numpy()).max():.1e}")
    model = onnx.load(args.out)
    print("operators:", " ".join(sorted({node.op_type for node in model.graph.node})))
    weights = sum(int(np.prod(each.dims)) for each in model.graph.initializer)
    print(f"{weights} weights, {args.out.stat().st_size / 1000:.0f} kB with 32 bits")


if __name__ == "__main__":
    main()
