"""The mean recall of several detectors at eight rates of false boxes, from 0.05 to 0.3 per photo.

    python compare.py --data DIR FIRST SECOND ...        reads dev-FIRST.parquet and so on, which dev.py writes

A single rate is a noisy measure, because the threshold depends on a few photos with many false boxes. Here, no more than
five of them count in a photo. Prints the differences to FIRST with 95% intervals, from drawing photographers and places
again; the thresholds are chosen again in each draw.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(HERE.parent),
    str(HERE.parents[1] / "evaluation" / "detector" / "small"),
]
import teachers  # noqa: E402

RATES = np.geomspace(0.05, 0.3, 8)
MOST, DRAWS = 5, 600


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("names", nargs="+", metavar="NAME")
    args = parser.parse_args()
    photos = teachers.photos(args.data)
    files = pd.read_parquet(teachers.HERE.parent / "files.parquet")
    group = dict(zip(files.id, files.source + files.group.astype(str), strict=True))
    order = {p["id"]: k for k, p in enumerate(photos)}
    owner = pd.factorize(pd.Series([group.get(p["id"], p["id"]) for p in photos]))[0]
    whole = np.array([p["whole"] for p in photos], float)
    tables = []
    for name in args.names:
        found = pd.read_parquet(args.data / f"dev-{name}.parquet")
        seen, wrong = teachers.results(photos, found[found.kind == 0])
        wrong = wrong.sort_values("score", ascending=False)
        wrong = wrong[wrong.groupby("id").cumcount() < MOST]
        flocks = seen.set == "flocks"
        own = ~seen.set.str.startswith("pack ") & ~flocks
        masks = {
            "all": seen.score >= 0,
            "evaluation photos": own,
            "of these, 10% or larger": own & (seen["size"] >= 0.1),
            "flocks": flocks,
        }
        tables.append(
            (
                seen.id.map(order).to_numpy(),
                seen.score.to_numpy(),
                wrong.id.map(order).to_numpy(),
                np.append(wrong.score.to_numpy(), 0.0),
                {k: mask.to_numpy() for k, mask in masks.items()},
            )
        )
    rng, draws = np.random.default_rng(0), []
    for draw in range(DRAWS + 1):
        times = np.ones(owner.max() + 1)
        if draw:
            times = np.bincount(
                rng.integers(0, len(times), len(times)), None, len(times)
            )
        weight, lines = times[owner], []
        for photo, score, bad, falls, masks in tables:
            many = np.searchsorted(np.cumsum(weight[bad]), RATES * (weight @ whole))
            limits = np.sort(falls[np.minimum(many, len(falls) - 1)])
            hit = np.searchsorted(limits, score, side="left") / len(RATES)
            lines.append(
                [
                    100 * np.average(hit[m], weights=weight[photo[m]])
                    for m in masks.values()
                ]
            )
        draws.append(lines)
    draws = np.array(draws)
    apart = draws - draws[:, :1]
    low, high = np.percentile(apart[1:], [2.5, 97.5], axis=0)
    for k, what in enumerate(tables[0][4]):
        print(what)
        for i, name in enumerate(args.names):
            print(
                f"  {name:16s} {draws[0, i, k]:.1f}  {apart[0, i, k]:+.1f}"
                f" [{low[i, k]:+.1f}, {high[i, k]:+.1f}]"
            )


if __name__ == "__main__":
    main()
