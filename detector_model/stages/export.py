"""Write a trained head and the score as an ONNX file, and compare it with the original.

    python export.py CELLS HEAD.pt score.json OUT.onnx

The inputs are the four maps of the detector for a whole photo. The output `surfaces` has the logits of sky, water, ground and
rest in 40 x 40 cells, and `stage` the logit of being a good stage. With --half, the weights are stored with 16 bits, and a
program that opens the file unpacks them to 32 bits.
"""

import argparse
import json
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
    """The head and the score, with the principal components in front of them."""

    def __init__(self, basis: dict, head: Head, score: np.ndarray):
        super().__init__()
        self.stage = nn.Linear(len(score) - 1, 1)
        self.stage.weight.data = torch.from_numpy(score[None, :-1].astype("f4"))
        self.stage.bias.data = torch.from_numpy(score[-1:].astype("f4"))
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
        means = torch.cat([values.mean((2, 3)) for values in found], 1)
        return self.head(torch.cat(found[:-1], 1), found[-1]), self.stage(means)


def halved(model: onnx.ModelProto) -> onnx.ModelProto:
    """The same graph with weights of 16 bits, each of which goes through a Cast to 32 bits."""
    casts = []
    for each in model.graph.initializer:
        if each.data_type != onnx.TensorProto.FLOAT or np.prod(each.dims) < 16:
            continue
        name, values = each.name, onnx.numpy_helper.to_array(each)
        small = onnx.numpy_helper.from_array(values.astype("f2"), f"{name}_half")
        each.CopyFrom(small)
        casts.append(onnx.helper.make_node("Cast", [small.name], [name], to=1))
    nodes = casts + list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    onnx.checker.check_model(model)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("cells", type=Path)
    parser.add_argument("head", type=Path)
    parser.add_argument("score", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--half", action="store_true")
    args = parser.parse_args()
    saved = torch.load(args.head)
    known, counts = saved["args"], list(MAPS.values())
    head = Head(sum(counts[:-1]), counts[-1], known["width"], known["dilations"])
    head.load_state_dict(saved["head"])
    score = np.array(json.loads(args.score.read_text())["weights"])
    surfaces = Surfaces(dict(np.load(args.cells / "basis.npz")), head, score).eval()
    torch.manual_seed(0)
    given = tuple(torch.randn(1, count, side, side) for count, side in SIZES.values())
    names = [f"map {name}" for name in MAPS]
    torch.onnx.export(
        surfaces,
        given,
        args.out,
        input_names=names,
        output_names=["surfaces", "stage"],
        opset_version=17,
        dynamo=False,
    )
    onnxslim.slim(str(args.out), str(args.out))
    if args.half:
        onnx.save(halved(onnx.load(args.out)), args.out)
    session = onnxruntime.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    found = session.run(None, {n: v.numpy() for n, v in zip(names, given)})
    with torch.inference_mode():
        for name, a, b in zip(["surfaces", "stage"], found, surfaces(*given)):
            print(f"{name}: differs by {np.abs(a - b.numpy()).max():.1e}")
    model = onnx.load(args.out)
    print("operators:", " ".join(sorted({node.op_type for node in model.graph.node})))
    weights = sum(int(np.prod(each.dims)) for each in model.graph.initializer)
    print(f"{weights} weights, {args.out.stat().st_size / 1000:.0f} kB")


if __name__ == "__main__":
    main()
