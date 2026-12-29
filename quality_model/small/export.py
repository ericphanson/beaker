"""Export a checkpoint of train.py to ONNX, store its weights in 8 bits, and compare the file with PyTorch.

    python export.py RUN/last.pt --out quality-model-v2.onnx [--photos DATA/val2.npy]

The input is `input`, [1, 3, 224, 224] with values from 0 to 1, and the output is `output`, [1, 1], the score. The same file
works in browsers. `beaker.check` has the scores of the two photos in beaker/src/engines, which beaker compares with those
in the browser before it uses a GPU.
"""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import onnxslim
import torch

from model import Small, pixels

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.append(str(TOOLS))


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
    whole = args.out.with_name(f"{args.out.stem}-32-bit.onnx")
    torch.onnx.export(
        model, torch.rand(1, 3, 224, 224), str(whole), input_names=["input"], output_names=["output"],
        opset_version=17, dynamo=False,
    )  # fmt: skip
    made = onnxslim.slim(onnx.load(whole))
    onnx.save(made, whole)
    subprocess.run(
        [sys.executable, TOOLS / "shrink.py", whole, "--out", args.out], check=True
    )

    def scores(path: Path, photos: np.ndarray) -> np.ndarray:
        session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
        return np.array(
            [
                session.run(None, {"input": pixels(p[None]).numpy()})[0].item()
                for p in photos
            ]
        )

    from web_models import CHECK_PHOTOS, packed
    from PIL import Image

    size = (224, 224)
    check = [
        Image.open(p).convert("RGB").resize(size, Image.Resampling.BILINEAR)
        for p in CHECK_PHOTOS
    ]
    answers = scores(args.out, np.stack([np.asarray(c) for c in check]))
    small = onnx.load(args.out)
    del small.metadata_props[:]
    onnx.helper.set_model_props(
        small, {"beaker.check": packed([[np.float32([a])] for a in answers])}
    )
    onnx.checker.check_model(small)
    onnx.save(small, args.out)
    print(
        sorted({n.op_type for n in small.graph.node}),
        "scores of the check photos",
        answers.round(2),
    )
    if args.photos:
        some = np.load(args.photos, mmap_mode="r")[:100, 0]
        with torch.no_grad():
            truth = model(pixels(np.array(some))).flatten().numpy()
        for path in (whole, args.out):
            off = np.abs(scores(path, some) - truth)
            print(
                f"{path.name}: {path.stat().st_size / 1e6:.2f} MB, off by {off.max():.3f} points at most, {off.mean():.3f} on average"
            )


if __name__ == "__main__":
    main()
