"""Describe photos for `beaker animate --background PHOTO --stage FILE`, with the exported head.

    python predict.py DETECTOR.onnx SURFACES.onnx OUT PHOTO [PHOTO ...] [--birds BIRDS.jsonl]

Writes OUT/NAME.json for each photo. Heights and widths are fractions of the upright photo. BIRDS.jsonl is the output of
`beaker detect --json`. Without it, the photo's own birds are unknown, and their cells are taken for something else. The file
has the score, too: beaker should offer a photo as a stage from 0.5 on.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime
import torch

sys.path.append(str(Path(__file__).resolve().parents[1] / "joints"))
from bands import boxes_of
from cells import MAPS
from features import Detector, seen_through, whole
from score import TOO_LARGE, largest
from stages import larger, rounded, stage_of


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("detector", type=Path)
    parser.add_argument("surfaces", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("photos", type=Path, nargs="+")
    parser.add_argument("--birds", type=Path)
    args = parser.parse_args()
    lines = args.birds.open() if args.birds else []
    records = {Path(each["photo"]).name: each for each in map(json.loads, lines)}
    detector = Detector(args.detector, 1)
    surfaces = onnxruntime.InferenceSession(
        args.surfaces, providers=["CPUExecutionProvider"]
    )
    args.out.mkdir(parents=True, exist_ok=True)
    for path in args.photos:
        # OpenCV turns photos upright, as beaker does.
        photo = cv2.imread(str(path))[..., ::-1]
        height, width = photo.shape[:2]
        maps = detector(seen_through(photo, whole(width, height), None))
        logits, stage = surfaces.run(None, {f"map {name}": maps[name] for name in MAPS})
        record = records.get(path.name, {"width": width, "height": height, "birds": []})
        boxes = boxes_of(record)
        found = stage_of(larger(torch.from_numpy(logits))[0], boxes)
        score = 1 / (1 + np.exp(-stage.item())) * (largest(boxes) < TOO_LARGE)
        habitat = (record.get("habitat") or {}).get("name")
        described = {
            "photo": str(path.resolve()),
            "ratio": round(width / height, 4),
            **{key: rounded(value) for key, value in found.items()},
            "habitats": [habitat] if habitat else [],
            "score": round(score, 4),
        }
        (args.out / f"{path.stem}.json").write_text(json.dumps(described) + "\n")
        print(f"{path.name}: {score:.2f}", found["water"], found["ground"])


if __name__ == "__main__":
    main()
