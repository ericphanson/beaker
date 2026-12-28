"""Prints the tables of MODELS.md from the results of models.py.

    python models_table.py --data DATA [--by size|source] NAME...

The first two names have to be `isnet` and `today`. Every model is compared with them on the photos that all have.
"""

import argparse
from pathlib import Path

import polars as pl

import score

SIZE = [
    "largest bird under 10%",
    "largest bird 10 to 30%",
    "largest bird 30 to 60%",
    "largest bird 60% or more",
]
SOURCE = [
    "Open Images",
    "COCONut",
    "VOC",
    "hidden (COD10K)",
    "OVIS",
    "EntitySeg and BIG",
]
PALE = 0.05  # as in models.py
KINDS = {
    "lost": pl.col("lost") > score.SPOILED,
    "stray": pl.col("stray").fill_null(0) > score.SPOILED,
    "gone": pl.col("gone") > 0,
}


def points(found) -> str:
    return "{:+.1f} ({:+.1f} to {:+.1f})".format(*(100 * value for value in found))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--by", choices=["size", "source"])
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    read = {
        kind: {name: score.load(args.data, ["dev"], name, kind) for name in args.names}
        for kind in ("facts", "edges")
    }
    for tables in read.values():
        both = set.intersection(*(set(frame["id"]) for frame in tables.values()))
        for name, frame in tables.items():
            tables[name] = frame.filter(pl.col("id").is_in(list(both))).sort("id")
    facts, edges = read["facts"], read["edges"]
    first = facts[args.names[0]]
    failed = {name: score.spoiled(frame).astype(float) for name, frame in facts.items()}
    if args.by:
        groups = dict(size=SIZE, source=SOURCE)[args.by]
        rows = [["photos"]]
        masks = [
            first.select(score.SUBGROUPS[g]).to_series().to_numpy() for g in groups
        ]
        rows[0] += [int(mask.sum()) for mask in masks]
        for name in args.names:
            rows.append(
                [name, *(f"{100 * failed[name][mask].mean():.1f}" for mask in masks)]
            )
        print(score.table(["", *groups], rows))
        return
    draw = score.Groups(first["group"].to_numpy())
    # The edges only count on photos whose cutout is good with both ISNet and this model
    rows = []
    good = {
        name: set(facts[name].filter(failed[name] == 0)["id"]) for name in args.names
    }
    for name in args.names:
        frame = facts[name]
        row = [name, score.percent(draw.mean(failed[name]))]
        for other in args.names[:2]:
            change = draw.mean(failed[name] - failed[other], is_change=True)
            row.append("" if name == other else points(change))
        row += [
            f"{100 * value:.1f}" for value in frame.select(**KINDS).to_numpy().mean(0)
        ]
        both = pl.col("id").is_in(list(good[name] & good[args.names[0]]))
        for table, column in ((facts, "outline"), (edges, "edge")):
            pair = [table[each].filter(both)[column] for each in (name, args.names[0])]
            pair = [values.cast(pl.Float64).fill_nan(None).mean() for values in pair]
            row.append("{:.1f} ({:.1f})".format(*(100 * value for value in pair)))
        row.append(f"{100 * (frame['haze'] > score.HAZY).mean():.1f}")
        known = "pale" in frame.columns
        row.append(f"{100 * (frame['pale'] > PALE).mean():.1f}" if known else "")
        rows.append(row)
    head = [
        "model",
        "failures",
        "against ISNet",
        "against today's",
        *KINDS,
        "outline (ISNet)",
        "soft edge (ISNet)",
        "hazy",
        "pale",
    ]
    print(
        f"{len(first)} photos in {draw.count} groups; {len(edges[args.names[0]])} photos for the soft edge\n"
    )
    print(score.table(head, rows))


if __name__ == "__main__":
    main()
