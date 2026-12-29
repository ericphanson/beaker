"""Where one detector finds fewer birds than another, both with as many false boxes as the first has at a score of 0.5.

    python lost.py --data DIR FIRST SECOND        reads dev-FIRST.parquet and dev-SECOND.parquet of dev.py

By source, kind of photo, size of the bird and number of birds: how many each finds, and what part of the whole difference
that is. For the birds that only the first finds: how far the second is from finding them. For false boxes: where they are.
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

KIND = {
    "donana": "camera traps",
    "iberbirds": "far away",
    "flocks": "flocks",
    "cub": "naturalists",
    "birdsnap": "naturalists",
    "inat17": "naturalists",
    "inat-flocks": "naturalists",
    "coco-bird": "everyday",
    "openimages": "everyday",
    "voc07": "everyday",
    "voc12": "everyday",
}


def odds(score):
    score = np.clip(score, 1e-4, 1 - 1e-4)
    return np.log(score / (1 - score))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("names", nargs=2, metavar="NAME")
    args = parser.parse_args()
    photos = teachers.photos(args.data)
    birds, wrong, limit, many = [], [], [], None
    for name in args.names:
        found = pd.read_parquet(args.data / f"dev-{name}.parquet")
        seen, bad = teachers.results(photos, found[found.kind == 0])
        if many is None:
            many = int((bad.score >= 0.5).sum())
        limit.append(np.sort(bad.score)[::-1][many])
        birds.append(seen)
        wrong.append(bad[bad.score > limit[-1]])
        hit = 100 * (seen.score > limit[-1]).mean()
        print(f"{name}: {hit:.1f}% of {len(seen)} birds, scores over {limit[-1]:.3f}")
    table = birds[0][["id", "set", "size", "flock"]].copy()
    table["first"] = birds[0].score > limit[0]
    table["second"] = birds[1].score > limit[1]
    # How far the best box of the second detector is below its limit, in log odds.
    table["short"] = odds(limit[1]) - odds(birds[1].score)
    table["kind"] = table.set.str.removeprefix("pack ").map(KIND)
    table["share"] = pd.cut(table["size"], [0, 0.05, 0.1, 0.2, 0.4, 2])
    table["birds"] = pd.cut(
        table.flock, [0, 1, 4, 10, 10_000], labels=["1", "2-4", "5-10", "over 10"]
    )
    for by in ("kind", "set", "share", "birds"):
        groups = table.groupby(by, observed=True)
        lines = groups[["first", "second"]].mean() * 100
        lines["points"] = lines.second - lines["first"]
        of_all = groups.second.sum() - groups["first"].sum()
        lines["of the whole"] = 100 * of_all / len(table)
        lines.insert(0, "n", groups.size())
        print(lines.round(1).to_string(), "\n")
    lost = table[table["first"] & ~table.second]
    print(f"only the first finds {len(lost)}, only the second",
          (table.second & ~table["first"]).sum())  # fmt: skip
    for far in (1, 2, 20):
        print(f"  lost with a box less than {far} below the limit: {100 * (lost.short < far).mean():.0f}%")  # fmt: skip
    for name, bad in zip(args.names, wrong, strict=True):
        most = bad.groupby("id").size().nlargest(5)
        print(f"{name}: {len(bad)} false boxes in {bad.id.nunique()} photos;",
              f"{most.sum()} of them in {', '.join(most.index)}")  # fmt: skip
        print("  by source:", bad.groupby("set").size().to_dict())


if __name__ == "__main__":
    main()
