"""Export a checkpoint of train.py to ONNX with 32-bit weights, and compare the file with PyTorch.

    python export.py RUN/last.pt --out quality-32-bit.onnx [--photos DATA/val2.npy]

The input is `input`, [1, 3, 224, 224] with values from 0 to 1, and the output is `output`, [1, 1], the score.
../../../tools/fewer_bits/quantize.py rounds the weights, and ../../../tools/finish.py makes the file for beaker.
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import onnxslim
import torch
from model import Small, pixels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--photos",
        type=Path,
        help="val2.npy of prepare.py, for a comparison with PyTorch",
    )
    args = parser.parse_args()
    kept = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = Small(**kept["about"], pretrained=False)
    model.load_state_dict(kept["model"])
    model.eval()
    torch.onnx.export(
        model, torch.rand(1, 3, 224, 224), str(args.out), input_names=["input"], output_names=["output"],
        opset_version=17, dynamo=False,
    )  # fmt: skip
    made = onnxslim.slim(onnx.load(args.out))
    onnx.save(made, args.out)
    if args.photos:
        some = np.load(args.photos, mmap_mode="r")[:100, 0]
        with torch.no_grad():
            truth = model(pixels(np.array(some))).flatten().numpy()
        session = onnxruntime.InferenceSession(
            args.out, providers=["CPUExecutionProvider"]
        )
        found = [
            session.run(None, {"input": pixels(p[None]).numpy()})[0].item()
            for p in some
        ]
        off = np.abs(np.array(found) - truth)
        print(f"Off by {off.max():.3f} points at most, {off.mean():.3f} on average")


if __name__ == "__main__":
    main()
