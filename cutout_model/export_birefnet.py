# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "einops", "kornia", "numpy", "onnx==1.24.0", "onnxruntime", "onnxscript", "pillow", "timm",
#   "torch==2.16.0", "torchvision", "transformers",
# ]
#
# [tool.uv.sources]
# torch = { index = "cpu" }
# torchvision = { index = "cpu" }
#
# [[tool.uv.index]]
# name = "cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Turn BiRefNet_lite (MIT, github.com/ZhengPeng7/BiRefNet) into the model file that beaker uses.

    uv run cutout_model/export_birefnet.py --size 768 --out birefnet-lite-768.onnx

The file takes `[1, 3, size, size]` pixels, normalised as its metadata says, and gives the opacity
of the subject from 0 to 1. Weights are stored as 16-bit floats, which halves the download. They
become 32-bit floats again when the model is loaded, as a CPU is no faster with 16 bits.
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import torch
from onnx import TensorProto, helper, numpy_helper
from PIL import Image
from transformers import AutoModelForImageSegmentation

REPO, REVISION = "ZhengPeng7/BiRefNet_lite", "2ae66b9b0d60c56f52edeb37328a1fa5e425bfcc"
MEAN, SD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
METADATA = {
    "beaker.mean": ",".join(map(str, MEAN)),
    "beaker.sd": ",".join(map(str, SD)),
    "license": "MIT, Copyright (c) 2024 ZhengPeng",
    "source": f"https://huggingface.co/{REPO}/tree/{REVISION}",
}


class Opacity(torch.nn.Module):
    """BiRefNet gives raw scores, coarse to fine; beaker wants the last one as an opacity."""

    def __init__(self):
        super().__init__()
        self.net = AutoModelForImageSegmentation.from_pretrained(
            REPO, revision=REVISION, trust_remote_code=True
        ).float()

    def forward(self, image):
        return self.net(image)[-1].sigmoid()


def example(size: int) -> torch.Tensor:
    photo = Image.open(Path(__file__).parents[1] / "example.jpg").convert("RGB")
    pixels = (
        np.asarray(photo.resize((size, size), Image.Resampling.BILINEAR), np.float32)
        / 255
    )
    pixels = (pixels - np.float32(MEAN)) / np.float32(SD)
    return torch.from_numpy(pixels.transpose(2, 0, 1)[None])


def halve(model: onnx.ModelProto):
    """Store large weights as 16-bit floats, with a cast that ONNX Runtime removes while loading."""
    casts = []
    for weight in model.graph.initializer:
        if weight.data_type == TensorProto.FLOAT and np.prod(weight.dims) >= 1024:
            values, name = numpy_helper.to_array(weight).astype(np.float16), weight.name
            weight.CopyFrom(numpy_helper.from_array(values, name + "_half"))
            casts.append(
                helper.make_node("Cast", [name + "_half"], [name], to=TensorProto.FLOAT)
            )
    nodes = casts + list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--size", type=int, default=768, help="side of the input, a multiple of 32"
    )
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    net = Opacity().eval()
    image = example(args.size)
    with torch.no_grad():
        expected = net(image).numpy()
        # DeformConv, new in opset 19, needs a third of the memory of the usual replacement.
        program = torch.onnx.export(
            net,
            (image,),
            dynamo=True,
            opset_version=20,
            input_names=["image"],
            output_names=["opacity"],
        )
    program.optimize()
    model = program.model_proto
    halve(model)
    helper.set_model_props(model, METADATA)
    # Names of layers and source lines of the exporter: 1 MB that nothing reads.
    for item in [*model.graph.node, *model.graph.value_info, model.graph]:
        del item.metadata_props[:]
    onnx.checker.check_model(model)
    onnx.save(model, args.out)

    session = onnxruntime.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    (found,) = session.run(None, {"image": image.numpy()})
    difference = np.abs(found - expected)
    print(
        f"{args.out}: on example.jpg, {(found > 0.5).mean():.1%} of the pixels are subject"
    )
    print(
        f"difference to PyTorch: mean {difference.mean():.5f}, largest {difference.max():.3f}"
    )


if __name__ == "__main__":
    main()
