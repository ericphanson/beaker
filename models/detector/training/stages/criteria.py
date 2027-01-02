"""Check the criteria of docs/training/stages.md on photos that were labeled by others.

    python criteria.py STAGES.json LIST.csv LABELS.jsonl --birds BIRDS.jsonl

STAGES.json is the output of stages.py with a score. LIST.csv has the columns `photo` (as in the labels) and `name` (as in the stages).
Intervals are 95% of 2,000 draws of the photos.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from bands import bands, boxes_of, painted
from check import by_birds, guess, wrong
from outlines import outlines, read
from score import TOO_LARGE, largest, ranked

# From this score on, a photo is offered as a stage.
OFFERED = 0.5
GOOD = {"good": 1.0, "limited": 0.5, "no": 0.0}
DRAWS = 2000


def truth_of(row: dict, record: dict) -> dict:
    size = [record["width"], record["height"]]
    return {"size": size, "regions": outlines(row), "horizon": row.get("horizon")}


def has_surface(row: dict) -> bool:
    return any(name in ("water", "ground") for name, _ in row.get("regions", []))


def rows_of(stages: dict, listed: pd.DataFrame, labels: dict, records: dict):
    """One row per photo, with the fraction of birds in a wrong place for each way to find the bands."""
    found = []
    for photo, name in zip(listed.photo, listed.name):
        if photo not in labels:
            continue
        row, record, stage = labels[photo], records[name], stages[name]
        truth, boxes = truth_of(row, record), boxes_of(record)
        if "bad" in row:
            continue
        horizon = truth["horizon"]
        horizon = None if horizon is None else horizon / 100
        blank = {"name": name, "birds": boxes, "sky": 0.0, "horizon": horizon}
        by_hand = bands(
            painted(truth["regions"], 400, 400),
            boxes,
            -1 if horizon is None else horizon,
        )
        habitat = (record.get("habitat") or {}).get("name")
        found.append(
            {
                "photo": photo,
                "good": GOOD[row["stage"]],
                "score": stage["score"],
                "small": largest(boxes) < TOO_LARGE,
                "has band": bool(by_hand["water"] or by_hand["ground"]),
                "model": wrong(stage, truth),
                "guess": wrong(guess(blank, habitat), truth),
                "own birds": wrong(by_birds(blank, record), truth),
                "sky": stage["sky"],
                "sky by hand": by_hand["sky"],
                "horizon": stage["horizon"],
                "horizon by hand": horizon,
            }
        )
    table = pd.DataFrame(found)
    numbers = ["model", "guess", "own birds", "horizon", "horizon by hand"]
    return table.astype({column: float for column in numbers})


def numbers_of(table: pd.DataFrame) -> dict[str, float]:
    small = table[table.small]
    offered = small[small.score >= OFFERED]
    placed = offered[offered.model.notna()]
    wanted = table[(table.good == 1) & table["has band"] & table.small]
    both = wanted[wanted.model.notna() & wanted["own birds"].notna()]
    good = small[small.good == 1]
    return {
        "birds in a wrong place": placed.model.mean(),
        "photos with over 10% wrong": (placed.model > 0.1).mean(),
        "photos with over half wrong": (placed.model > 0.5).mean(),
        "of good stages, offered with a band": (
            wanted.model.notna() & (wanted.score >= OFFERED)
        ).mean(),
        "better than the lower half": (wanted["guess"] - wanted.model).mean(),
        "better than the rows of its birds": (both["own birds"] - both.model).mean(),
        "of maps with over 10% wrong, low score": (
            small.score[small.model > 0.1] < OFFERED
        ).mean(),
        "ranked right": ranked(small.score.to_numpy(), small.good.to_numpy()),
        "of the offered, good": (offered.good == 1).mean(),
        "of the offered, none": (offered.good == 0).mean(),
        "of the good ones, offered": (good.score >= OFFERED).mean(),
    }


# The least or the most that each number may be. They were written down before the test photos were labeled.
CRITERIA = {
    "birds in a wrong place": ("most", 0.10),
    "photos with over 10% wrong": ("most", 0.25),
    "photos with over half wrong": ("most", 0.10),
    "of good stages, offered with a band": ("least", 0.70),
    "better than the lower half": ("least", 0.20),
    "ranked right": ("least", 0.90),
    "of the offered, none": ("most", 0.10),
    "of the good ones, offered": ("least", 0.80),
}


def judged(name: str, value: float, low: float, high: float) -> str:
    """Whether the criterion is met, and whether the whole interval is on the same side of the limit."""
    way, limit = CRITERIA[name]
    if way == "most":
        value, low, high, limit = -value, -high, -low, -limit
    if value >= limit:
        return "clearly met" if low >= limit else "met within the uncertainty"
    return "clearly missed" if high < limit else "missed within the uncertainty"


def verdict(results: dict[str, str]) -> str:
    """What the result means. This rule was written down before the comparison with the test labels."""
    others = dict(results)
    if "missed" in others.pop("birds in a wrong place"):
        return "don't use the map: own photos as stages stay manual"
    missed = [result for result in others.values() if "missed" in result]
    if not missed or missed == ["missed within the uncertainty"]:
        return "use the map"
    return "use the map as a suggestion that people confirm"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("stages", type=Path)
    parser.add_argument("list", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--birds", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="CSV file for the rows of all photos")
    args = parser.parse_args()
    stages = {each["name"]: each for each in json.loads(args.stages.read_text())}
    records = [json.loads(line) for line in args.birds.open()]
    records = {Path(record["photo"]).stem: record for record in records}
    table = rows_of(
        stages, pd.read_csv(args.list, dtype=str), read(args.labels), records
    )
    if args.out:
        table.round(4).to_csv(args.out, index=False)
    rng, found = np.random.default_rng(0), numbers_of(table)
    draws = pd.DataFrame(
        numbers_of(table.iloc[rng.integers(0, len(table), len(table))])
        for _ in range(DRAWS)
    )
    small = table[table.small]
    print(
        f"{len(table)} photos, {len(small)} without a large bird, "
        f"{(small.score >= OFFERED).sum()} offered, "
        f"{(small.model.notna() & (small.score >= OFFERED)).sum()} of them with a band"
    )
    results = {}
    for name, value in found.items():
        low, high = draws[name].quantile([0.025, 0.975])
        line = f"{name:39} {value:6.1%}  ({low:.1%} to {high:.1%})"
        if name in CRITERIA:
            way, limit = CRITERIA[name]
            results[name] = judged(name, value, low, high)
            line += f"  at {way} {limit:.0%}: {results[name]}"
        print(line)
    print(f"Verdict: {verdict(results)}")
    sky = (table.sky - table["sky by hand"]).abs()[table.good == 1]
    print(f"end of the sky within 5% of the height: {(sky <= 0.05).mean():.0%}")
    there = table[table.horizon.notna() & table["horizon by hand"].notna()]
    near = (1 - 0.7) / (1 - there.horizon.clip(upper=0.6))
    near_by_hand = (1 - 0.7) / (1 - there["horizon by hand"].clip(upper=0.6))
    # How much larger or smaller a bird at 70% of the height gets with the other horizon
    size = ((1 - near) / (1 - near_by_hand)).apply(np.log).abs()
    print(
        f"size of a bird at 70% of the height: within 25% in {(size <= np.log(1.25)).mean():.0%}"
    )


if __name__ == "__main__":
    main()
