# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.2", "onnxruntime-gpu==1.32.0", "opencv-python-headless==4.13.0.92", "pandas==3.0.3", "pyarrow==25.0.0"]
# ///
"""Runs detectors on folders of photos, for compare_detectors.py.

    uv run detect.py OUT PHOTOS... --model NAME=DETECTOR.onnx [--model ...]

Each folder in PHOTOS has one kind of photos: `photos` and `flocks` for dev, `val2` for the second validation set, or `test2` and `pack`
for the test. For each detector, the script writes NAME.parquet with the boxes and NAME-habitat.parquet to OUT."""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime
import pandas as pd

MEAN, SPREAD = np.float32([0.485, 0.456, 0.406]), np.float32([0.229, 0.224, 0.225])
SIDE, KINDS, LEAST, OVERLAP = 640, 4, 0.05, 0.7
OUTPUTS = ["boxes", "logits", "directions", "pose", "habitat"]
COLUMNS = ["folder", "id", "kind", "x0", "y0", "x1", "y1", "score", "angle", "pose", "pose_chance", "width", "height"]  # fmt: skip


def overlaps(boxes: np.ndarray) -> np.ndarray:
    low = np.maximum(boxes[:, None, :2], boxes[None, :, :2])
    high = np.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
    both = (high - low).clip(0).prod(-1)
    area = (boxes[:, 2:] - boxes[:, :2]).clip(0).prod(-1)
    return both / np.maximum(area[:, None] + area[None] - both, 1e-12)


def distinct(boxes: np.ndarray, scores: np.ndarray) -> list[int]:
    """The best box of each group of boxes that overlap."""
    kept, both = [], overlaps(boxes)
    for k in np.argsort(-scores):
        if all(both[k, j] <= OVERLAP for j in kept):
            kept.append(k)
    return kept


def found(outputs, width: int, height: int) -> list[tuple]:
    boxes, logits, directions, poses = (output[0] for output in outputs)
    scores = 1 / (1 + np.exp(-logits.astype(np.float64)))
    center, size = boxes[:, :2], boxes[:, 2:]
    boxes = np.concatenate([center - size / 2, center + size / 2], 1).clip(0, 1)
    angles = np.arctan2(directions[:, 1] * height, directions[:, 0] * width)
    rows = []
    for kind in range(KINDS):
        good = np.flatnonzero(scores[:, kind] >= LEAST)
        for k in good[distinct(boxes[good], scores[good, kind])]:
            pose = int(poses[k].argmax())
            rows.append((kind, *boxes[k], scores[k, kind], angles[k], pose, poses[k][pose], width, height))  # fmt: skip
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("out", type=Path)
    parser.add_argument("photos", type=Path, nargs="+")
    parser.add_argument(
        "--model", action="append", required=True, metavar="NAME=FILE.onnx"
    )
    args = parser.parse_args()
    models = dict(model.split("=", 1) for model in args.model)
    onnxruntime.preload_dlls()
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    runs = {
        name: onnxruntime.InferenceSession(file, providers=providers)
        for name, file in models.items()
    }
    birds, habitats = {name: [] for name in runs}, {name: [] for name in runs}
    start = time.time()
    paths = [path for folder in args.photos for path in sorted(folder.glob("*.jpg"))]
    for count, path in enumerate(paths, 1):
        photo = cv2.imread(
            str(path), cv2.IMREAD_COLOR_RGB | cv2.IMREAD_IGNORE_ORIENTATION
        )
        if photo is None:
            continue
        height, width = photo.shape[:2]
        how = cv2.INTER_AREA if max(height, width) > SIDE else cv2.INTER_LINEAR
        photo = cv2.resize(photo, (SIDE, SIDE), interpolation=how)
        photo = ((photo.astype(np.float32) / 255 - MEAN) / SPREAD).transpose(2, 0, 1)
        key = path.parent.name, path.stem
        for name, run in runs.items():
            *outputs, habitat = run.run(OUTPUTS, {run.get_inputs()[0].name: photo[None]})  # fmt: skip
            birds[name] += [key + row for row in found(outputs, width, height)]
            best = int(habitat[0].argmax())
            habitats[name].append((*key, best, float(habitat[0][best])))
        if count % 500 == 0:
            print(f"{count} of {len(paths)} photos, {time.time() - start:.0f} s")
    args.out.mkdir(parents=True, exist_ok=True)
    for name in runs:
        pd.DataFrame(birds[name], columns=COLUMNS).to_parquet(
            args.out / f"{name}.parquet"
        )
        pd.DataFrame(
            habitats[name], columns=["folder", "id", "habitat", "chance"]
        ).to_parquet(args.out / f"{name}-habitat.parquet")


if __name__ == "__main__":
    main()
