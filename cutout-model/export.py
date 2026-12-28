"""Export a checkpoint of train.py to ONNX, store its weights in 8 bits, and compare the files with PyTorch.

    python export.py RUN/last.pt --out DIR --name bird-cutout-v1

The inputs are `image`, [1, 3, size, size] with values from 0 to 1, and `box`, [1, 4]: x0, y0, x1 and y1 of the bird as
fractions of the image. The output is the opacity, [1, 1, size, size].
"""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxslim
import torch
from torch import nn

from model import Cutout, opacity

SHRINK = Path(__file__).resolve().parent.parent / "tools" / "shrink.py"


class Whole(nn.Module):
    def __init__(self, model: Cutout):
        super().__init__()
        self.model = model

    def forward(self, image, box):
        return opacity(self.model(image, box))


def export(model: Cutout, path: Path):
    size = model.about["size"]
    inputs = torch.rand(1, 3, size, size), torch.tensor([[0.2, 0.2, 0.8, 0.8]])
    torch.onnx.export(
        Whole(model.eval()), inputs, str(path), input_names=["image", "box"],
        output_names=["opacity"], opset_version=17, dynamo=False,
    )  # fmt: skip
    # Without this, the graph computes shapes that are always the same
    made = onnxslim.slim(onnx.load(path))
    about = {"beaker.mean": "0,0,0", "beaker.sd": "1,1,1"}
    for key, value in about.items():
        made.metadata_props.add(key=key, value=value)
    onnx.checker.check_model(made)
    onnx.save(made, path)
    return sorted({n.op_type for n in made.graph.node})


def answers(path: Path, inputs) -> np.ndarray:
    import onnxruntime

    session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    return session.run(None, dict(zip(("image", "box"), inputs)))[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    kept = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = Cutout(**kept["about"], pretrained=False)
    model.load_state_dict(kept["model"])
    full, small = args.out / f"{args.name}-32-bit.onnx", args.out / f"{args.name}.onnx"
    print(" ".join(export(model, full)))
    subprocess.run([sys.executable, SHRINK, full, "--out", small], check=True)
    rng = np.random.default_rng(0)
    size = kept["about"]["size"]
    noise = rng.random((1, 3, size, size), np.float32), np.array([[0.1, 0.2, 0.9, 0.7]], np.float32)
    with torch.no_grad():
        truth = Whole(model.eval())(*map(torch.from_numpy, noise)).numpy()
    for path in (full, small):
        off = np.abs(answers(path, noise) - truth)
        print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB, off by {off.max():.2g} at most, {off.mean():.2g} on average")


if __name__ == "__main__":
    main()
