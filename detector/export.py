"""Turn a checkpoint of train.py into the ONNX files beaker runs.

    python export.py --checkpoint final.pth --out DIR --name bird-detector-v2 --side 576 \\
        --thresholds 0.42 0.35 0.30 0.30

Writes NAME.onnx (32-bit), NAME-half.onnx (weights stored in 16 bits, calculations in 32: half the
download, the same answers) and NAME-int8.onnx. Score all three with evaluate.py before
choosing: 8-bit weights cost accuracy.
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import torch
from data import CLASSES
from model import load
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic

OUTPUTS = ["boxes", "logits", "directions"]


def describe(model: onnx.ModelProto, args: argparse.Namespace) -> None:
    """What beaker needs to know to use the file."""
    facts = {
        "beaker.name": args.name,
        "beaker.classes": ",".join(CLASSES),
        "beaker.thresholds": ",".join(f"{t:g}" for t in args.thresholds),
        "beaker.angle_space": "squashed",
        "beaker.input_size": str(args.side),
        "beaker.license": "For non-commercial research and education only, as are the photos of "
        "CUB-200-2011 and iNaturalist it learned from. Network: RF-DETR, Apache-2.0.",
    }
    for key, value in facts.items():
        model.metadata_props.add(key=key, value=value)


def halve(model: onnx.ModelProto) -> onnx.ModelProto:
    """Stores large weights in 16 bits. ONNX Runtime turns them back once, when it loads the file."""
    model = onnx.ModelProto.FromString(model.SerializeToString())
    casts = []
    for tensor in model.graph.initializer:
        if tensor.data_type != TensorProto.FLOAT or np.prod(tensor.dims) < 1024:
            continue
        values = numpy_helper.to_array(tensor)
        name = tensor.name
        tensor.CopyFrom(
            numpy_helper.from_array(values.astype(np.float16), name + ".half")
        )
        casts.append(
            helper.make_node("Cast", [name + ".half"], [name], to=TensorProto.FLOAT)
        )
    nodes = [*casts, *model.graph.node]
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    return model


def answers(path: Path, photo: np.ndarray) -> list[np.ndarray]:
    session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    return session.run(None, {session.get_inputs()[0].name: photo})


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--side", type=int, default=576, help="input size in pixels")
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs=len(CLASSES),
        required=True,
        help="best confidence for " + ", ".join(CLASSES),
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    network = load(args.checkpoint).eval()
    network.export()
    photo = torch.randn(1, 3, args.side, args.side)
    with torch.inference_mode():
        truth = [x.numpy() for x in network(photo)]

    full = args.out / f"{args.name}.onnx"
    torch.onnx.export(
        network,
        (photo,),
        full,
        input_names=["photo"],
        output_names=OUTPUTS,
        opset_version=17,
        dynamo=False,
    )
    model = onnx.load(full)
    describe(model, args)
    onnx.save(model, full)
    onnx.save(halve(model), args.out / f"{args.name}-half.onnx")
    quantize_dynamic(
        full,
        args.out / f"{args.name}-int8.onnx",
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=["MatMul"],
    )
    found = answers(full, photo.numpy())
    for name, a, b in zip(OUTPUTS, truth, found, strict=True):
        print(f"{name}: largest gap to the checkpoint {abs(a - b).max():.1e}")


if __name__ == "__main__":
    main()
