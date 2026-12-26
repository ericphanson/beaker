"""Turn the two networks and the fitted numbers into the ONNX file beaker runs.

    python export.py --data DIR --picture final.pth --place place.pth --answer answer.pt \\
        --out DIR --name bird-species-v1

Writes NAME.onnx (32-bit), NAME-half.onnx and NAME-int8.onnx, which store the weights in 16 and 8
bits and calculate in 32. check.py scores them. Everything beaker needs is in the metadata;
README.md describes the keys.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import pandas as pd
import torch
from data import MEAN, RUN_MARGIN, STD
from model import Answer, Beaker, load_picture, load_place
from onnx import TensorProto, helper, numpy_helper
from pack import GREY


def shrink(model: onnx.ModelProto, bits: int) -> onnx.ModelProto:
    """Stores large weights in fewer bits, and calculates in 32. ONNX Runtime turns them back once,
    when it loads the file. With 8 bits a matrix has one scale for each row or column, whichever
    is closer to the truth; everything that is no matrix gets 16 bits."""
    model = onnx.ModelProto.FromString(model.SerializeToString())
    tensors, nodes = [], []
    for tensor in model.graph.initializer:
        if tensor.data_type != TensorProto.FLOAT or np.prod(tensor.dims) < 1024:
            tensors.append(tensor)
            continue
        name, values = tensor.name, numpy_helper.to_array(tensor)
        if bits == 16 or values.ndim != 2:
            small = numpy_helper.from_array(values.astype(np.float16), name + ".small")
            tensors.append(small)
            nodes.append(
                helper.make_node("Cast", [small.name], [name], to=TensorProto.FLOAT)
            )
            continue
        tries = []
        for axis in (0, 1):
            scale = np.maximum(abs(values).max(axis, keepdims=True) / 127, 1e-12)
            whole = np.round(values / scale).astype(np.int8)
            tries.append((np.square(whole * scale - values).sum(), whole, scale))
        _, whole, scale = min(tries, key=lambda t: t[0])
        tensors += [
            numpy_helper.from_array(whole, name + ".small"),
            numpy_helper.from_array(scale.astype(np.float32), name + ".scale"),
        ]
        wide = name + ".wide"
        nodes += [
            helper.make_node("Cast", [name + ".small"], [wide], to=TensorProto.FLOAT),
            helper.make_node("Mul", [wide, name + ".scale"], [name]),
        ]
    nodes += model.graph.node
    del model.graph.initializer[:], model.graph.node[:]
    model.graph.initializer.extend(tensors)
    model.graph.node.extend(nodes)
    return model


def numbers(values) -> str:
    return ",".join(f"{v:.6g}" for v in values)


def facts(args: argparse.Namespace, side: int, saved: dict) -> dict[str, str]:
    """What beaker needs to know to use the file."""
    species = pd.read_parquet(args.data / "species.parquet").sort_values("label")
    if not (species.scientific.str.split(" ").str[0] == species.genus).all():
        sys.exit(
            "a species is not named after its genus, so the label list must say so"
        )
    groups = pd.read_parquet(args.data / "groups.parquet")
    found = {
        "name": args.name,
        "version": args.version,
        "license": "Apache-2.0",
        "attribution": "Trained by beaker on photos from iNaturalist under CC0, CC BY and CC BY-NC. "
        "Starts from Meta's DINOv2 (Apache-2.0)."
        if "dinov2" in saved["picture"]
        else "Trained by beaker on photos from iNaturalist under CC0, CC BY and CC BY-NC.",
        "input_size": str(side),
        "crop_margin": f"{RUN_MARGIN:g}",
        "pad_rgb": ",".join(map(str, GREY)),
        "mean": numbers(MEAN),
        "std": numbers(STD),
        "temperature": numbers(saved["fitted"]["temperature"]),
        "place_weight": numbers(saved["fitted"]["place_weight"]),
        "place_floor": f"{saved['fitted']['floor']:.3g}",
        "species": "\n".join(
            "\t".join(row)
            for row in zip(
                species.scientific, species.english, species.family, strict=True
            )
        ),
    }
    for rank in ("genus", "family"):
        own = groups[groups["rank"] == rank]
        found[rank] = "\n".join(
            "\t".join(r) for r in zip(own.name, own.english, strict=True)
        )
    for (name, target), cuts in saved["thresholds"].items():
        key = f"thresholds_{target * 100:.0f}" + (
            "_place" if name == "with place" else ""
        )
        found[key] = numbers(cuts)
    return {f"beaker.{key}": value for key, value in found.items()}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--picture", type=Path, required=True)
    parser.add_argument("--place", type=Path, required=True)
    parser.add_argument("--answer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name", default="bird-species-v1")
    parser.add_argument("--version", default="1")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    picture, side = load_picture(args.picture)
    saved = torch.load(args.answer, map_location="cpu", weights_only=False)
    saved["picture"] = torch.load(args.picture, map_location="cpu", weights_only=False)[
        "model"
    ]
    answer = Answer()
    answer.load_state_dict(saved["answer"])
    network = Beaker(picture, load_place(args.place), answer).eval()

    photo = torch.randn(2, 3, side, side)
    place = torch.tensor([[51.5, -0.1, 100.0], [torch.nan] * 3])
    with torch.inference_mode():
        truth = network(photo, place).numpy()
    full = args.out / f"{args.name}.onnx"
    torch.onnx.export(
        network,
        (photo, place),
        full,
        input_names=["photo", "place"],
        output_names=["species"],
        dynamic_axes={
            "photo": {0: "birds"},
            "place": {0: "birds"},
            "species": {0: "birds"},
        },
        opset_version=17,
        dynamo=False,
    )
    model = onnx.load(full)
    for key, value in facts(args, side, saved).items():
        model.metadata_props.add(key=key, value=value)
    onnx.save(model, full)
    for bits, name in ((16, "half"), (8, "int8")):
        onnx.save(shrink(model, bits), args.out / f"{args.name}-{name}.onnx")
    for path in sorted(args.out.glob(f"{args.name}*.onnx")):
        session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
        found = session.run(None, {"photo": photo.numpy(), "place": place.numpy()})[0]
        print(
            f"{path.name}: {path.stat().st_size / 1e6:.1f} MB, largest gap to the checkpoint "
            f"{abs(found - truth).max():.1e}"
        )


if __name__ == "__main__":
    main()
