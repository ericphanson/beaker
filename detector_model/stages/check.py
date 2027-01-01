"""How often a bird is put in a wrong place, if a scene follows the bands of a photo.

    python check.py STAGES.json BY_HAND --birds BIRDS.jsonl
    python check.py STAGES.json STUFF --pixels

STAGES.json has the bands from a model, in the form that bands.py writes, and BY_HAND the outlines and the horizon by a person or an
agent. In each band, birds are put on random places that are not taken by the photo's own birds. A swimmer or walker is in
a wrong place if more than 15% of the width on which it swims or stands is another surface, or if something in front covers more
than 10% of it. With --pixels, STUFF is the folder with the pixel labels of COCO-Stuff, which don't say what is in front.
"""

import argparse
import json
import zlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from bands import KINDS, bands, boxes_of, covered, painted
from surfaces import TABLE, UNKNOWN

# The width of a bird at the bottom of the photo, as a fraction of the longer side, its smallest width, and its height. Of a walker,
# the middle half touches the ground.
WIDTH, SMALLEST = 0.15, 0.03
HEIGHT = {"water": 0.6, "ground": 1.0}
FOOT = {"water": 1.0, "ground": 0.5}
BIRDS = 100


def fronts(outlines: list[dict], rows: int, columns: int) -> np.ndarray:
    """The cells of what is in front of a surface, and is not covered by a later outline."""
    found = np.zeros((rows, columns), "u1")
    for each in outlines:
        points = np.array(each["outline"]) / 100 * [columns, rows]
        cv2.fillPoly(found, [np.round(points).astype("i4")], int(each["front"]))
    return found.astype(bool)


def places(stage: dict, ratio: float, seed: int) -> list[tuple]:
    """(kind, left, right, feet, top) of birds as a scene would put them, as fractions of the width and height."""
    rng, found = np.random.default_rng(seed), []
    own = covered(stage["birds"], 200, 200)
    horizon = -1.0 if stage["horizon"] is None else stage["horizon"]
    left, right = stage["across"]
    longer = 1.0 if ratio >= 1 else 1 / ratio
    for kind in ("water", "ground"):
        if not stage[kind]:
            continue
        count = 0
        for _ in range(BIRDS * 20):
            feet = rng.uniform(*stage[kind])
            size = max(0.05, (feet - horizon) / (1 - horizon))
            width = max(SMALLEST, WIDTH * longer * size)
            if width > right - left:
                continue
            x = rng.uniform(left, right - width)
            top = max(0, feet - HEIGHT[kind] * width * ratio)
            taken = own[
                int(top * 200) : int(feet * 200) + 1,
                int(x * 200) : int((x + width) * 200) + 1,
            ]
            if taken.mean() > 0.1:
                continue
            found.append((kind, x, x + width, feet, top))
            count += 1
            if count == BIRDS:
                break
    return found


def is_wrong(place: tuple, kinds: np.ndarray, front: np.ndarray) -> bool:
    kind, left, right, feet, top = place
    rows, columns = kinds.shape
    gap = (right - left) * (1 - FOOT[kind]) / 2
    row = min(rows - 1, int(feet * rows))
    a, b = int((left + gap) * columns), int(np.ceil((right - gap) * columns))
    foot = kinds[row, a:b]
    if ((foot != KINDS.index(kind)) & (foot != UNKNOWN)).mean() > 0.15:
        return True
    x0, x1 = int(left * columns), int(np.ceil(right * columns))
    return front[int(top * rows) : row + 1, x0:x1].mean() > 0.1


def wrong_on_pixels(stage: dict, pixels: np.ndarray) -> float | None:
    kinds, front = TABLE[pixels], np.zeros(pixels.shape, bool)
    found = places(stage, stage["ratio"], zlib.crc32(stage["name"].encode()))
    bad = [is_wrong(place, kinds, front) for place in found]
    return float(np.mean(bad)) if bad else None


def wrong(stage: dict, known: dict) -> float | None:
    """The fraction of birds in a wrong place, or None if the stage has no band."""
    side = 400
    kinds = painted(known["regions"], side, side)
    front = fronts(known["regions"], side, side)
    ratio = known["size"][0] / known["size"][1]
    found = places(stage, ratio, zlib.crc32(stage["name"].encode()))
    bad = [is_wrong(place, kinds, front) for place in found]
    return float(np.mean(bad)) if bad else None


def guess(stage: dict, habitat: str | None) -> dict:
    """What can be done without a model: the lower half is water or ground, depending on the detector's habitat."""
    kind = "water" if habitat in ("open_water", "shore", "wetland") else "ground"
    return stage | {
        "sky": 0.5,
        "water": None,
        "ground": None,
        "across": [0.0, 1.0],
        "horizon": 0.5,
        kind: [0.5, 1.0],
    }


def by_birds(stage: dict, record: dict) -> dict:
    """What can be done without a model, too: water is where the photo's own birds swim, and ground where they stand."""
    found = stage | {"water": None, "ground": None, "across": [0.0, 1.0]}
    for kind, pose in (("water", "in_water"), ("ground", "on_ground")):
        feet = [
            bird["bbox"]["y2"] / record["height"]
            for bird in record["birds"]
            if (bird.get("pose") or {}).get("name") == pose
        ]
        if feet:
            found[kind] = [max(0, min(feet) - 0.03), min(1, max(feet) + 0.03)]
    return found


def table(
    stages: dict[str, dict], known: dict[str, dict], records: dict
) -> pd.DataFrame:
    """For each photo the fraction of birds in a wrong place with the bands of the model, of the labels and without a model."""
    rows = {}
    for name, truth in known.items():
        record = records[name]
        blank = {
            "name": name,
            "birds": boxes_of(record),
            "sky": 0.0,
            "horizon": (truth["horizon"]["left"] + truth["horizon"]["right"]) / 200,
        }
        kinds = painted(truth["regions"], 400, 400)
        rows[name] = {
            "about": truth["about"][:32],
            "guess": wrong(
                guess(blank, (record.get("habitat") or {}).get("name")), truth
            ),
            "own birds": wrong(by_birds(blank, record), truth),
            "labels": wrong(
                blank | bands(kinds, blank["birds"], blank["horizon"]), truth
            ),
        }
        if name in stages:
            rows[name]["model"] = wrong(stages[name], truth)
    return pd.DataFrame(rows).T


def summary(found: pd.DataFrame) -> pd.DataFrame:
    values = found.drop(columns="about").astype(float)
    return pd.DataFrame(
        {
            "answers": values.notna().sum(),
            "wrong": values.mean().round(3),
            "over 10%": (values > 0.1).sum(),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("stages", type=Path)
    parser.add_argument("by_hand", type=Path)
    parser.add_argument("--birds", type=Path)
    parser.add_argument("--pixels", action="store_true")
    args = parser.parse_args()
    stages = {each["name"]: each for each in json.loads(args.stages.read_text())}
    if args.pixels:
        found = [
            wrong_on_pixels(
                stage,
                cv2.imread(str(args.by_hand / f"{name}.png"), cv2.IMREAD_GRAYSCALE),
            )
            for name, stage in stages.items()
        ]
        found = pd.Series(found, dtype=float).dropna()
        print(
            f"{len(found)} of {len(stages)} photos with a band, {found.mean():.1%} of the birds wrong, "
            f"{(found > 0.1).mean():.1%} of the photos with more than 10%"
        )
        return
    records = [json.loads(line) for line in args.birds.open()]
    records = {Path(record["photo"]).stem: record for record in records}
    known = {
        path.stem: json.loads(path.read_text())
        for path in sorted(args.by_hand.glob("*.json"))
    }
    found = table(stages, known, records)
    print(found.to_string(float_format="{:.2f}".format))
    print(summary(found).to_string())


if __name__ == "__main__":
    main()
