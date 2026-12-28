"""Export the small detector to an ONNX file that beaker reads like the present one.

    python export.py --checkpoint final.pth --dfine D-FINE --side 640 --out DIR --name NAME --thresholds BIRD HEAD EYE BEAK

Writes NAME-SIDE.full (32-bit weights) and NAME-SIDE.onnx (8 bits or fewer, by ../../tools/shrink.py), with the inputs, outputs and
metadata of the present detector.
"""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import torch
from network import build

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import CLASSES
from model import MEAN, STD

SHRINK = Path(__file__).resolve().parents[2] / "tools" / "shrink.py"
OUTPUTS = ["boxes", "logits", "directions", "pose", "habitat"]
SCENES = {
    "pose": "flying,in_water,on_ground,in_vegetation,on_structure,in_hand",
    "pose_hidden": "in_hand",
    "habitat": "open_water,wetland,shore,forest,open_land,rock_or_snow,town_or_garden,sky,captive,no_scene",
    "habitat_hidden": "sky,captive,no_scene",
}


class Exported(torch.nn.Module):
    """Takes photos as beaker prepares them for the present detector, which D-FINE's weights don't expect."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, photo):
        out = self.model(photo * self.std + self.mean)
        poses, habitat = out["pred_pose"].softmax(-1), out["pred_habitat"].softmax(-1)
        return (
            out["pred_boxes"],
            out["pred_logits"][..., : len(CLASSES)],
            out["pred_direction"],
            poses,
            habitat,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="without it, the weights are random, to measure the speed",
    )
    parser.add_argument("--dfine", type=Path, required=True)
    parser.add_argument("--side", type=int, default=640)
    parser.add_argument("--most", default="9.9", help="megabytes of the small file")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs=4,
        required=True,
        help="for " + ", ".join(CLASSES),
    )
    parser.add_argument(
        "--scene-thresholds",
        type=float,
        nargs=3,
        default=[0.589, 0.61, 0.464],
        help="pose, flying, habitat",
    )
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)

    model = build(args.dfine.resolve(), side=args.side)
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location="cpu")["ema"]
        fixed = {
            k
            for k in model.state_dict()
            if k.endswith(("decoder.anchors", "decoder.valid_mask"))
        }
        result = model.load_state_dict(state, strict=False)
        assert set(result.missing_keys) <= fixed and not result.unexpected_keys, result
    model.net.deploy()
    # Places at the edge of the photo have infinite anchors, which not every shader handles. 1e4 has the same effect.
    model.net.decoder.anchors = model.net.decoder.anchors.clamp(max=1e4)
    network = Exported(model).eval()
    photo = torch.randn(1, 3, args.side, args.side)
    with torch.inference_mode():
        truth = [x.numpy() for x in network(photo)]
    full, small = (
        args.out / f"{args.name}-{args.side}.{end}" for end in ("full", "onnx")
    )
    torch.onnx.export(
        network,
        (photo,),
        full,
        input_names=["photo"],
        output_names=OUTPUTS,
        opset_version=17,
        dynamo=False,
    )
    saved = onnx.load(full)
    facts = {
        "name": args.name,
        "classes": ",".join(CLASSES),
        "thresholds": ",".join(f"{t:g}" for t in args.thresholds),
        "angle_space": "squashed",
        "input_size": str(args.side),
        "license": "For non-commercial research and education only, as are the photos of CUB-200-2011 and iNaturalist it "
        "learned from. Network: D-FINE, Apache-2.0.",
        **SCENES,
    }
    facts |= dict(
        zip(
            ("pose_threshold", "pose_flying_threshold", "habitat_threshold"),
            map(str, args.scene_thresholds),
            strict=True,
        )
    )
    for key, value in facts.items():
        saved.metadata_props.add(key=f"beaker.{key}", value=value)
    onnx.save(saved, full)
    subprocess.run(
        [sys.executable, SHRINK, full, "--out", small, "--most", args.most]
        + ["--keep", "anchors"],
        check=True,
    )
    for path in (full, small):
        session = onnxruntime.InferenceSession(
            str(path), providers=["CPUExecutionProvider"]
        )
        found = session.run(OUTPUTS, {"photo": photo.numpy()})
        gaps = [
            f"{name} {np.abs(a - b).max():.1e}"
            for name, a, b in zip(OUTPUTS, truth, found, strict=True)
        ]
        print(path.name, "largest gap to the checkpoint on noise:", ", ".join(gaps))


if __name__ == "__main__":
    main()
