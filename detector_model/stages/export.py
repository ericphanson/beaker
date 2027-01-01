"""Write a trained head as an ONNX file, and compare it with the original.

    python export.py CELLS HEAD.pt OUT.onnx

The inputs are the four maps of the detector for a whole photo. The output `surfaces` has the logits of sky, water, ground and
rest in 40 x 40 cells.
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import onnxslim
import torch
import torch.nn.functional as F
from cells import GRID, MAPS
from head import Head
from torch import nn

SIZES = {"653": (64, 80), "784": (256, 80), "7aa": (256, 40), "7d0": (256, 20)}


class Surfaces(nn.Module):
    """The head with the principal components in front of it."""

    def __init__(self, basis: dict, head: Head):
        super().__init__()
        self.head, self.parts = head, nn.ModuleList()
        for name in MAPS:
            rows = torch.from_numpy(basis[f"{name} rows"])
            part = nn.Conv2d(rows.shape[1], rows.shape[0], 1)
            part.weight.data = rows[:, :, None, None]
            part.bias.data = -rows @ torch.from_numpy(basis[f"{name} mean"])
            self.parts.append(part)

    def forward(self, *maps):
        found = [
            part(F.avg_pool2d(values, 2) if values.shape[-1] > GRID else values)
            for part, values in zip(self.parts, maps)
        ]
        found = [values.clamp(-4, 127 / 32) for values in found]
        return self.head(torch.cat(found[:-1], 1), found[-1])


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("cells", type=Path)
    parser.add_argument("head", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    saved = torch.load(args.head)
    known, counts = saved["args"], list(MAPS.values())
    head = Head(sum(counts[:-1]), counts[-1], known["width"], known["dilations"])
    head.load_state_dict(saved["head"])
    surfaces = Surfaces(dict(np.load(args.cells / "basis.npz")), head).eval()
    torch.manual_seed(0)
    given = tuple(torch.randn(1, count, side, side) for count, side in SIZES.values())
    names = [f"map {name}" for name in MAPS]
    torch.onnx.export(
        surfaces,
        given,
        args.out,
        input_names=names,
        output_names=["surfaces"],
        opset_version=17,
        dynamo=False,
    )
    onnxslim.slim(str(args.out), str(args.out))
    session = onnxruntime.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    (found,) = session.run(None, {n: v.numpy() for n, v in zip(names, given)})
    with torch.inference_mode():
        print(f"differs by {np.abs(found - surfaces(*given).numpy()).max():.1e}")
    model = onnx.load(args.out)
    print("operators:", " ".join(sorted({node.op_type for node in model.graph.node})))
    weights = sum(int(np.prod(each.dims)) for each in model.graph.initializer)
    print(f"{weights} weights, {args.out.stat().st_size / 1000:.0f} kB with 32 bits")


if __name__ == "__main__":
    main()
