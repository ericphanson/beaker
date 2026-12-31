"""Several sources of joints against the same labels, by joint and by kind of bird.

    python compare.py DIR LABELS.jsonl NAME=JOINTS.jsonl[,JOINTS.jsonl...] ... [--birds all|common]

Several files for one name are several seeds, and the table has their means. If a source doesn't have a bird, its joints
count as not found. With `common`, only the birds that all sources and the labels have are counted. The interval is for the difference between the first two sources, from 2,000 draws of
the birds.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from labels import errors, read, table

COLUMNS = ["median", "<5%", "<10%", "found", "false"]


def hit(rows: pd.DataFrame) -> pd.Series:
    """For each joint that the labels have, whether it was found within 10% of the bird's length."""
    return (rows.said & (rows.gap < 10)).astype(float).where(rows.visible)


def interval(one: pd.Series, other: pd.Series, birds: pd.Series) -> np.ndarray:
    """95% of the differences of the means if the birds are drawn again."""
    sums = pd.DataFrame({"a": one - other, "n": one.notna(), "bird": birds.to_numpy()})
    sums = sums.groupby("bird").sum().to_numpy(float)
    rng = np.random.default_rng(0)
    drawn = sums[rng.integers(0, len(sums), (2000, len(sums)))].sum(1)
    return np.percentile(100 * drawn[:, 0] / drawn[:, 1].clip(1), [2.5, 97.5]).round(1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dir", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("sources", nargs="+")
    parser.add_argument("--birds", choices=["all", "common"], default="all")
    args = parser.parse_args()
    birds = pd.read_parquet(args.dir / "birds.parquet")
    truth = read([args.labels])
    sources = {}
    for source in args.sources:
        name, files = source.split("=")
        sources[name] = [read([Path(file)]) for file in files.split(",")]
    names = set(truth)
    if args.birds == "common":
        names = names.intersection(
            *(found for each in sources.values() for found in each)
        )
    birds = birds[birds.name.isin(names)]
    for name, each in sources.items():
        missing = [len(names.difference(found)) for found in each]
        print(f"{name}: birds without joints: {', '.join(map(str, missing))}")
    rows = {
        name: [errors(found, truth, birds) for found in each]
        for name, each in sources.items()
    }
    for title in ["all", *sorted(birds.kind.unique())]:
        parts = {}
        for name, seeds in rows.items():
            few = [r if title == "all" else r[r.kind == title] for r in seeds]
            each = [table(r) for r in few]
            parts[name] = sum(t[COLUMNS] for t in each) / len(each)
        counts = table(next(iter(rows.values()))[0]).joints if title == "all" else None
        print(
            f"\n{title}: {len(birds) if title == 'all' else (birds.kind == title).sum()} birds"
        )
        found = pd.concat(parts, axis=1).round(1)
        if counts is not None:
            found["", "labels"] = counts
        print(found.to_string())
    if len(sources) > 1:
        first, second = list(rows)[:2]
        print(f"\nWithin 10% of all labeled joints, {first} minus {second}:")
        a, b = (rows[name][0].set_index(["bird", "joint"]) for name in (first, second))
        for joint in ["all", *a.index.unique("joint")]:
            x, y = (
                r if joint == "all" else r.xs(joint, level="joint", drop_level=False)
                for r in (a, b)
            )
            one, other = hit(x).reset_index(drop=True), hit(y).reset_index(drop=True)
            low, high = interval(
                one, other, x.index.get_level_values("bird").to_series()
            )
            print(
                f"{joint:10} {100 * one.mean():5.1f} {100 * other.mean():5.1f}   {low} to {high}"
            )


if __name__ == "__main__":
    main()
