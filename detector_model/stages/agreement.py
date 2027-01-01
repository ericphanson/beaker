"""How far two labelings of the same photos are apart.

    python agreement.py FIRST.jsonl SECOND.jsonl LIST.csv --birds BIRDS.jsonl

Birds are put in the bands that follow from one labeling, and judged by the outlines of the other, in the same way in which a head is
judged by the first. Intervals are 95% of 2,000 draws of the photos.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from bands import bands, boxes_of, painted
from check import wrong
from criteria import DRAWS, truth_of
from outlines import read
from score import TOO_LARGE, largest


def stage_by_hand(name: str, truth: dict, boxes: list) -> dict:
    horizon = None if truth["horizon"] is None else truth["horizon"] / 100
    kinds = painted(truth["regions"], 400, 400)
    found = bands(kinds, boxes, -1 if horizon is None else horizon)
    return found | {"name": name, "birds": boxes, "horizon": horizon}


def interval(values: pd.Series) -> str:
    rng, values = np.random.default_rng(0), values.dropna().to_numpy(float)
    draws = rng.choice(values, (DRAWS, len(values))).mean(1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return f"{values.mean():.1%} ({low:.1%} to {high:.1%}) of {len(values)} photos"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("list", type=Path)
    parser.add_argument("--birds", type=Path, required=True)
    args = parser.parse_args()
    first, second = read(args.first), read(args.second)
    names = pd.read_csv(args.list, dtype=str).set_index("photo").name
    records = [json.loads(line) for line in args.birds.open()]
    records = {Path(record["photo"]).stem: record for record in records}
    rows = []
    for photo in sorted(first.keys() & second.keys()):
        name, both = names[photo], (first[photo], second[photo])
        record = records[name]
        boxes, truths = boxes_of(record), [truth_of(row, record) for row in both]
        row = {"first": both[0]["stage"], "second": both[1]["stage"]}
        row["small"] = largest(boxes) < TOO_LARGE
        if "no" not in row.values():
            maps = [painted(truth["regions"], 400, 400) for truth in truths]
            row["same"] = (maps[0] == maps[1]).mean()
            stages = [stage_by_hand(name, truth, boxes) for truth in truths]
            row["second by first"] = wrong(stages[1], truths[0])
            row["first by second"] = wrong(stages[0], truths[1])
        rows.append(row)
    table = pd.DataFrame(rows)
    print(pd.crosstab(table["first"], table["second"]).to_string())
    print("same answer:", interval(table["first"] == table["second"]))
    opposite = {"good", "no"}
    far = [{a, b} == opposite for a, b in zip(table["first"], table["second"])]
    print("good in one and none in the other:", interval(pd.Series(far)))
    print("same kind of surface, by area:", interval(table["same"]))
    for name in ("second by first", "first by second"):
        part = table[name].astype(float)
        print(f"birds in a wrong place, {name}:", interval(part))
        print("  photos with over 10%:", interval((part > 0.1)[part.notna()]))


if __name__ == "__main__":
    main()
