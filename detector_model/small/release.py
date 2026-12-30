#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["numpy==2.5.2", "onnx==1.24.0", "onnxruntime==1.32.0", "pillow==12.2.0"]
# ///
"""Make the file that beaker downloads from the one of export.py. Only the metadata changes.

    detector_model/small/release.py small-640.onnx --scene-thresholds POSE FLYING HABITAT --out bird-orientation-detector-v3.0.0.onnx

It gets the thresholds for poses and habitats, and the outputs for the two photos in `beaker/src/engines`. In a browser, beaker
compares them with its own before it uses a GPU.
"""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import helper

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from web_models import CHECK_PHOTOS, EXAMPLES, answers, is_same, packed, session

THRESHOLDS = ("pose_threshold", "pose_flying_threshold", "habitat_threshold")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model", type=Path)
    parser.add_argument("--scene-thresholds", nargs=3, type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    model, runs = onnx.load(args.model), session(args.model)
    metadata = {p.key: p.value for p in model.metadata_props}
    side = int(metadata["beaker.input_size"])
    for name, value in zip(THRESHOLDS, args.scene_thresholds, strict=True):
        metadata[f"beaker.{name}"] = f"{value:g}"
    stored = answers(runs, side, CHECK_PHOTOS)
    # The browser decodes and resizes the photos with other code, so the last bit of a pixel may differ.
    noisy = answers(runs, side, CHECK_PHOTOS, noise=1)
    assert all(map(is_same, noisy, stored)), "the outputs for a photo are not stable"
    metadata["beaker.check"] = packed(stored)
    del model.metadata_props[:]
    helper.set_model_props(model, metadata)
    onnx.save(model, args.out)

    photos = [*CHECK_PHOTOS, *EXAMPLES]
    before, after = (answers(s, side, photos) for s in (runs, session(args.out)))
    for a, b in zip(before, after, strict=True):
        assert all(map(np.array_equal, a, b)), "the outputs differ"
    content = args.out.read_bytes()
    print(f"{args.out.name}: {len(content):_} bytes, the same outputs as before")
    print(f"  MD5 {hashlib.md5(content).hexdigest()}")
    print(f"  SHA-256 {hashlib.sha256(content).hexdigest()}")


if __name__ == "__main__":
    main()
