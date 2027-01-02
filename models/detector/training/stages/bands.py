"""From a map of a photo (sky, water, ground, rest) to the bands in which a scene places birds.

    python bands.py BY_HAND PHOTOS --birds BIRDS.jsonl --out stages.json

BY_HAND has a JSON file for each photo with its outlines and the horizon, entered by hand, and BIRDS.jsonl is the output of
`beaker detect --json`. The names in stages.json are those of `Stage` in `beaker-animation/src/scene/stage.rs`.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

KINDS = ["sky", "water", "ground", "rest"]
SKY, WATER, GROUND, REST = range(4)
# A row belongs to a band if this much of its width is the surface, and to the sky from this much on.
FULL, MOSTLY_SKY = 0.95, 0.75
# Bands with less than this fraction of the height have no room for birds.
LEAST = 0.06
# Where the horizon is, as a fraction of the way from the far edge up to the sky, and above the far edge if there is no sky.
BETWEEN, ABOVE = 0.4, 0.2
# The parts of the width that can be chosen.
WIDTHS = [1.0, 0.8, 0.6]


def painted(outlines: list[dict], rows: int, columns: int) -> np.ndarray:
    """The map of outlines in percent, of which later ones cover earlier ones. Things in front are never a surface."""
    kinds = np.full((rows, columns), REST, "u1")
    for each in outlines:
        kind = "rest" if each.get("front") else each["kind"]
        points = np.array(each["outline"]) / 100 * [columns, rows]
        value = KINDS.index(kind) if kind in KINDS else REST
        cv2.fillPoly(kinds, [np.round(points).astype("i4")], value)
    return kinds


def covered(boxes: list, rows: int, columns: int) -> np.ndarray:
    """The cells behind birds of the photo. Nobody can see what is there."""
    hidden = np.zeros((rows, columns), bool)
    for x0, y0, x1, y1 in boxes:
        top, bottom = int(y0 * rows), int(np.ceil(y1 * rows))
        hidden[top:bottom, int(x0 * columns) : int(np.ceil(x1 * columns))] = True
    return hidden


def share(kinds: np.ndarray, hidden: np.ndarray, kind: int) -> np.ndarray:
    """The fraction of each row that is of this kind, without the hidden cells. Rows that are mostly hidden have none."""
    known = (~hidden).sum(1)
    found = ((kinds == kind) & ~hidden).sum(1)
    return np.where(known > 0.3 * kinds.shape[1], found / np.maximum(known, 1), 0)


def longest(good: np.ndarray) -> list[float] | None:
    """The longest run of good rows, as fractions of the height."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], good, [False]])))
    runs = edges.reshape(-1, 2)
    if not len(runs):
        return None
    top, bottom = max(runs, key=lambda run: run[1] - run[0]) / len(good)
    return [float(top), float(bottom)] if bottom - top >= LEAST else None


def longer(band: list[float] | None, good: np.ndarray) -> list[float] | None:
    """The band with the good rows right below it."""
    if band is None:
        return None
    end = round(band[1] * len(good))
    bad = np.flatnonzero(~good[end:])
    return [band[0], float(end + bad[0]) / len(good) if len(bad) else 1.0]


def bands(
    kinds: np.ndarray,
    boxes: list,
    horizon: float = -1.0,
    likely: np.ndarray | None = None,
) -> dict:
    """Where the sky ends, the far and the near edge of the water and of the ground, and the part of the width in which
    this holds. It is the part with the largest bands, and all of the width if nothing else is better. Ground above the
    horizon is the slope of a hill, on which nothing would seem to stand. `likely` is a map with more ground, about which
    the model is less sure: a band of ground continues there toward the camera."""
    rows, columns = kinds.shape
    kinds = kinds.copy()
    above = kinds[: max(0, round(horizon * rows))]
    above[above != SKY] = REST
    hidden, best = covered(boxes, rows, columns), None
    for width in WIDTHS:
        count = round(width * columns)
        for left in range(0, columns - count + 1, max(1, columns // 20)):
            part = kinds[:, left : left + count], hidden[:, left : left + count]
            found = [longest(share(*part, kind) >= FULL) for kind in (WATER, GROUND)]
            if likely is not None:
                more = share(likely[:, left : left + count], part[1], GROUND) >= FULL
                found[1] = longer(found[1], more)
            area = width * sum(band[1] - band[0] for band in found if band)
            if best is None or area > 1.05 * best[0]:
                sky = share(*part, SKY) >= MOSTLY_SKY
                # Birds that hide a few rows of the sky don't end it.
                end = np.flatnonzero(~sky & ~(part[1].mean(1) > 0.7))
                sky = float(end[0] / rows) if len(end) else 1.0
                across = [left / columns, (left + count) / columns]
                best = (
                    area,
                    {
                        "sky": sky,
                        "water": found[0],
                        "ground": found[1],
                        "across": across,
                    },
                )
    return best[1]


def horizon_of(kinds: np.ndarray, boxes: list) -> float | None:
    """The rough height of the camera's eyes. If there is sky, it is between the end of the sky and the far edge of the
    surface, and else somewhat above the far edge. A lake with hills behind it begins at the water."""
    hidden = covered(boxes, *kinds.shape)
    rows, sky = len(kinds), share(kinds, hidden, SKY) >= 0.5
    water = np.flatnonzero(share(kinds, hidden, WATER) >= 0.5)
    ground = np.flatnonzero(share(kinds, hidden, GROUND) >= 0.5)
    if not len(water) and not len(ground):
        return None
    has_sky = sky[: max(1, rows // 10)].mean() > 0.5
    first = [each[0] for each in (water, ground) if len(each)]
    far = (water[0] if has_sky and len(water) else min(first)) / rows
    if not has_sky:
        return far - ABOVE
    end = np.flatnonzero(~sky)[0] / rows if not sky.all() else 1.0
    return far - BETWEEN * max(0.0, far - end)


def boxes_of(record: dict) -> list[list[float]]:
    size = np.array([record["width"], record["height"]] * 2)
    corners = ("x1", "y1", "x2", "y2")
    return [
        [round(float(v), 4) for v in np.array([b["bbox"][c] for c in corners]) / size]
        for b in record["birds"]
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("by_hand", type=Path)
    parser.add_argument("photos", type=Path)
    parser.add_argument("--birds", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    records = [json.loads(line) for line in args.birds.open()]
    records = {Path(record["photo"]).stem: record for record in records}
    stages = []
    for path in sorted(args.by_hand.glob("*.json")):
        known, record = json.loads(path.read_text()), records[path.stem]
        width, height = known["size"]
        boxes, horizon = boxes_of(record), known["horizon"]
        habitat = (record.get("habitat") or {}).get("name")
        middle = (horizon["left"] + horizon["right"]) / 200
        is_sky = all(region["kind"] == "sky" for region in known["regions"])
        kinds = painted(known["regions"], 400, 400)
        found = bands(kinds, boxes, -1 if is_sky else middle)
        stages.append(
            {
                "name": path.stem,
                "about": known["about"],
                "photo": str((args.photos / f"{path.stem}.jpg").resolve()),
                "ratio": round(width / height, 4),
                **{
                    key: value and np.round(value, 3).tolist()
                    for key, value in found.items()
                },
                "horizon": None if is_sky else round(middle, 3),
                "habitats": [habitat] if habitat else [],
                "birds": boxes,
            }
        )
        print(*[f"{key}={stages[-1][key]}" for key in ("about", *found, "horizon")])
    args.out.write_text(json.dumps(stages, indent=1) + "\n")


if __name__ == "__main__":
    main()
