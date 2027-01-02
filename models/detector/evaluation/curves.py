# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "pyarrow", "scipy"]
# ///
"""Compute the precision and recall of the detector at every confidence threshold.

    uv run models/detector/evaluation/curves.py --data DIR

DIR is the directory of fetch.py and score.py. This needs the raw output of the network, which score.py stores with

    uv run models/detector/evaluation/score.py run --data DIR --part PART --program BUILT looks

It writes `curves.csv` with the number of correct boxes, false positives and missed objects at each threshold, for
`dev` and `test1`, the only part of the test set that has been used. `tools/plots.py` makes a plot of them. If you want
to choose a threshold, use `dev`.

Boxes and labels are matched as in score.py. The boxes come straight from the network, and only duplicates are removed.
Beaker also assigns the heads, eyes and beaks to birds and drops the ones that don't fit, so its results are slightly
different.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import score

HERE = Path(__file__).resolve().parent
DUPLICATE = (0.5, 0.5, 0.1, 0.1)  # IoU for each class, as in detector.rs
THRESHOLDS = np.arange(5, 100) / 100  # score.py only stores boxes from 0.05


def network_output(path: Path) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    """For each photo and class, the boxes found in the whole photo and their confidences, without duplicates."""
    found = {}
    for line in path.read_text().splitlines():
        report = json.loads(line)
        whole = {"x": 0, "y": 0, "width": report["width"], "height": report["height"]}
        look = next(one for one in report["looks"] if one["region"] == whole)
        classes = []
        for name, limit in zip(score.KINDS, DUPLICATE, strict=True):
            some = [box for kind, box in look["boxes"] if kind == name]
            some.sort(key=lambda box: -box["confidence"])
            boxes = score.boxes_of([score.corners(box) for box in some])
            overlap, keep = score.iou(boxes, boxes), []
            for i in range(len(boxes)):
                if not (overlap[i, keep] > limit).any():
                    keep.append(i)
            confidence = np.array([box["confidence"] for box in some], float)
            classes.append((boxes[keep], confidence[keep]))
        found[Path(report["photo"]).stem] = classes
    return found


def count_birds(truth: score.Truth, boxes, confidence) -> np.ndarray:
    """Correct, wrong and missed birds in a photo in which every bird is labeled."""
    rows = score.compare(truth, score.Answer(boxes, [], confidence))
    said = [row for row in rows["said"] if row["counts"]]
    right = sum(row["right"] for row in said)
    missed = sum(row["missed"] for row in rows["birds"])
    return np.array([right, len(said) - right, missed])


def count_parts(truth: score.Truth, kind: int, boxes) -> np.ndarray:
    """Correct, wrong and missed heads, eyes or beaks. A box outside of the labeled birds is not counted, because
    there may be a bird without labels."""
    inside = score.share_inside(boxes, truth.birds)
    said = [
        (kind, int(inside[j].argmax()), boxes[j])
        for j in range(len(boxes))
        if inside[j].max(initial=0) >= 0.5
    ]
    rows = {name: [] for name in ("parts", "given", "found", "headed")}
    same = {i: i for i in range(len(truth.birds))}
    score.parts(rows, truth, score.Answer(truth.birds, said), same)
    right = sum(row["right"] for row in rows["given"])
    missed = sum(row["kind"] == kind and not row["found"] for row in rows["parts"])
    return np.array([right, len(rows["given"]) - right, missed])


def count(kind: int, truth: score.Truth, boxes, confidence) -> np.ndarray:
    """Correct, wrong and missed objects in a photo for each threshold. The boxes are sorted by confidence."""
    per_number = {}
    for n in {int((confidence >= threshold).sum()) for threshold in THRESHOLDS}:
        per_number[n] = (
            count_birds(truth, boxes[:n], confidence[:n])
            if kind == 0
            else count_parts(truth, kind, boxes[:n])
        )
    return np.array([per_number[int((confidence >= t).sum())] for t in THRESHOLDS])


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE / "curves.csv")
    args = parser.parse_args()
    labels = pd.read_parquet(HERE / "labels.parquet")
    judged = pd.read_csv(HERE / "judged.csv", dtype=str, keep_default_na=False)
    rows = []
    for part in ("dev", "test1"):
        truths = score.truths(score.photos_of(part), labels, judged)
        found = network_output(args.data / "runs" / "looks" / part / "both.jsonl")
        for kind, name in enumerate(score.KINDS):
            photos = [
                (truth, *found[photo][kind])
                for photo, truth in truths.items()
                if (truth.birds_complete if kind == 0 else truth.parts_complete)
            ]
            with_birds = [p for p in photos if p[0].photo["count"] != 0]
            # In photos without birds, there are no labeled birds that a part could be in.
            subsets = {"with birds": with_birds} | (
                {"all": photos} if kind == 0 else {}
            )
            for subset, some in subsets.items():
                counts = sum(count(kind, *photo) for photo in some)
                for threshold, (right, wrong, missed) in zip(
                    THRESHOLDS, counts, strict=True
                ):
                    precision = right / max(right + wrong, 1)
                    recall = right / (right + missed)
                    row = part, name, subset, len(some), f"{threshold:.2f}"
                    share = (f"{100 * x:.1f}" for x in (precision, recall))
                    rows.append((*row, right, wrong, missed, *share))
                print(f"{part}, {name}: {len(some)} photos ({subset})")
    columns = [
        "split",
        "class",
        "photos",
        "number",
        "threshold",
        "correct",
        "wrong",
        "missed",
        "precision",
        "recall",
    ]
    pd.DataFrame(rows, columns=columns).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
