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
"""Export BiRefNet_lite (MIT, github.com/ZhengPeng7/BiRefNet), a model that we compared with ours, to an ONNX file for beaker.

    uv run evaluation/cutout/export_birefnet.py --size 768 --out birefnet-lite-768.onnx

The input of the model is an image with the shape `[1, 3, size, size]`, normalized as described in the metadata. The output
is the opacity of the subject, from 0 to 1. The weights are stored as 16-bit floats, which halves the file size. They are
converted back to 32 bits when the model is loaded, because 16-bit calculations are not faster on a CPU.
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
    """Returns the opacity. BiRefNet returns logits at several resolutions, and we only need the last and finest one."""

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
    """Stores large weights as 16-bit floats, followed by a cast that ONNX Runtime only executes once, when it loads the
    model."""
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
        "--size",
        type=int,
        default=768,
        help="input size in pixels, which has to be a multiple of 32",
    )
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    net = Opacity().eval()
    image = example(args.size)
    with torch.no_grad():
        expected = net(image).numpy()
        # Opset 19 has a DeformConv operator, which only needs a third of the memory of the usual workaround.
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
    # Remove the layer names and source locations from the exporter. They take up 1 MB and are not used.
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
