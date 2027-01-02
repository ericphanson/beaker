"""Export the image network, the location network and the parameters from evaluate.py to a single ONNX file for beaker.

    python export.py --data DIR --picture final.pth --place place.pth --answer answer.pt \\
        --out bird-species-32-bit.onnx

../../../tools/fewer_bits/quantize.py rounds the weights, and ../../../tools/finish.py makes the file for beaker. Use check.py to test the
exported files. Everything that beaker needs to run the model is stored in the metadata, which is described in README.md.
"""

import argparse
import sys
from pathlib import Path

import onnx
import onnxruntime
import pandas as pd
import torch
from data import MEAN, RUN_MARGIN, STD
from model import Answer, Beaker, load_picture, load_place
from pack import GREY


def numbers(values) -> str:
    return ",".join(f"{v:.6g}" for v in values)


# The name of each network that we have trained, and where its weights are from.
NETWORKS = {
    "vit_small_patch14_reg4_dinov2": ("DINOv2", "Meta's DINOv2"),
    "mobilenetv4": ("MobileNetV4", "MobileNetV4 as trained by timm on ImageNet-12k"),
    "tiny_vit": ("TinyViT", "Microsoft's TinyViT"),
    "teacher": ("DINOv2", "Meta's DINOv2"),
}


def facts(args: argparse.Namespace, side: int, saved: dict) -> dict[str, str]:
    """Adds the metadata that beaker needs to run the model."""
    network, source = next(
        value for key, value in NETWORKS.items() if saved["picture"].startswith(key)
    )
    copied = " to imitate beaker's larger species model" if saved["imitates"] else ""
    species = pd.read_parquet(args.data / "species.parquet").sort_values("label")
    if not (species.scientific.str.split(" ").str[0] == species.genus).all():
        sys.exit(
            "a species is not named after its genus, so the label list must say so"
        )
    groups = pd.read_parquet(args.data / "groups.parquet")
    found = {
        "name": args.name,
        "version": args.version,
        "license": "For non-commercial research and education only, as are most of the iNaturalist "
        f"photos it learned from (CC BY-NC). Network: {network}, Apache-2.0.",
        "attribution": f"Trained by beaker{copied} on photos from iNaturalist under CC0, CC BY and "
        f"CC BY-NC. Starts from {source} (Apache-2.0).",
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
    parser.add_argument("--name", default="bird-species-model")
    parser.add_argument("--version", default="1.0.0")
    args = parser.parse_args()

    picture, side = load_picture(args.picture)
    saved = torch.load(args.answer, map_location="cpu", weights_only=False)
    weights = torch.load(args.picture, map_location="cpu", weights_only=False)
    saved |= {"picture": weights["model"], "imitates": "width" in weights}
    answer = Answer()
    answer.load_state_dict(saved["answer"])
    network = Beaker(picture, load_place(args.place), answer).eval()

    photo = torch.randn(2, 3, side, side)
    place = torch.tensor([[51.5, -0.1, 100.0], [torch.nan] * 3])
    with torch.inference_mode():
        truth = network(photo, place).numpy()
    torch.onnx.export(
        network,
        (photo, place),
        args.out,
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
    model = onnx.load(args.out)
    for key, value in facts(args, side, saved).items():
        model.metadata_props.add(key=key, value=value)
    onnx.save(model, args.out)
    session = onnxruntime.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    found = session.run(None, {"photo": photo.numpy(), "place": place.numpy()})[0]
    print(f"largest gap to the checkpoint: {abs(found - truth).max():.1e}")


if __name__ == "__main__":
    main()
