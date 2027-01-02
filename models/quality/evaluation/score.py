# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "polars>=1.30", "scipy>=1.16"]
# ///
"""Compare the scores of two quality models. The plan is in models/smaller-files/PLAN-smaller-models.md.

    beaker quality --recursive --json PHOTOS > present.jsonl
    beaker quality --recursive --json --model-path NEW.onnx PHOTOS > new.jsonl
    uv run models/quality/evaluation/score.py photos present.jsonl new.jsonl       # Q1: the photos of detector/
    uv run models/quality/evaluation/score.py series present.jsonl new.jsonl       # Q2: the series of series/
    uv run models/quality/evaluation/score.py people present.jsonl new.jsonl --people people.csv      # Q3: SPAQ

left-out.csv has the photographers who also took training photos. Their photos and series don't count. Intervals are 95%
intervals from 2,000 resamples of photographers, or of neighboring photos for SPAQ. --save writes the scores of both models
to a CSV file.
"""

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[3]


def rank_correlation(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def interval(table: pl.DataFrame, measure: Callable, resamples: int = 2000) -> str:
    groups = [
        g["row"].to_numpy()
        for _, g in table.with_row_index("row").group_by("group", maintain_order=True)
    ]
    rng = np.random.default_rng(0)
    columns = {
        name: table[name].to_numpy() for name in table.columns if name != "group"
    }
    values = []
    for _ in range(resamples):
        rows = np.concatenate(
            [groups[k] for k in rng.integers(0, len(groups), len(groups))]
        )
        values.append(measure({name: column[rows] for name, column in columns.items()}))
    low, high = np.quantile(values, [0.025, 0.975])
    return f"{measure(columns):.4f} [{low:.4f}, {high:.4f}]"


def read(path: Path, name: str) -> pl.DataFrame:
    records = [json.loads(line) for line in path.open()]
    scores = [
        (Path(r["photo"]).stem, r["quality"])
        for r in records
        if r.get("quality") is not None
    ]
    return pl.DataFrame(scores, schema=["photo", name], orient="row")


def pairs(table: pl.DataFrame, least: float) -> pl.DataFrame:
    """Pairs of shots in a series whose present scores differ by at least `least` points."""
    rows = []
    for _, shots in table.group_by("set", maintain_order=True):
        a, b = shots["present"].to_numpy(), shots["new"].to_numpy()
        for i in range(len(a)):
            for j in range(i + 1, len(a)):
                if abs(a[i] - a[j]) >= least:
                    same = (a[i] - a[j]) * (b[i] - b[j]) > 0
                    rows.append((shots["group"][0], shots["source"][0], float(same)))
    return pl.DataFrame(rows, schema=["group", "source", "same"], orient="row")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("question", choices=["photos", "series", "people"])
    parser.add_argument("present", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("--people", type=Path)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    table = read(args.present, "present").join(
        read(args.new, "new"), on="photo", validate="1:1"
    )
    if args.question == "photos":
        files = pl.read_parquet(
            ROOT / "models/detector/evaluation/files.parquet"
        ).filter(pl.col("split") == "dev")
        table = table.join(files.select("source", "group", photo="id"), on="photo")
    elif args.question == "series":
        files = pl.read_parquet(ROOT / "evaluation/series/files.parquet").filter(
            pl.col("part") == "dev"
        )
        table = table.join(
            files.select("source", "set", photo="id", group="who"), on="photo"
        )
    else:
        files = pl.read_csv(args.people, schema_overrides={"photo": pl.String})
        table = table.join(files.rename({"score": "people"}), on="photo")
        table = table.with_columns(
            source=pl.lit("spaq"), group=pl.col("photo").cast(pl.Int64) // 10
        )
    out = pl.read_csv(Path(__file__).with_name("left-out.csv")).filter(
        pl.col("question") == args.question
    )
    if len(out):
        table = table.filter(~pl.col("group").is_in(out["group"].to_list()))
    table = table.sort("photo")
    print(len(table), "photos of", len(files), "in", table["group"].n_unique(), "groups; present scores:",
          f"mean {table['present'].mean():.1f}, standard deviation {table['present'].std():.2f}")  # fmt: skip
    same = lambda t: rank_correlation(t["present"], t["new"])  # noqa: E731
    off = lambda t: float(np.abs(t["present"] - t["new"]).mean())  # noqa: E731
    print("rank correlation with the present score", interval(table, same))
    print("mean difference", interval(table, off))
    print(
        f"new minus present, on average {(table['new'] - table['present']).mean():+.2f}"
    )
    if args.question == "photos":
        for (source,), some in table.group_by("source", maintain_order=True):
            print(
                f"  {source}: {len(some)} photos, rank correlation {interval(some, same)}, mean difference {interval(some, off)}"
            )
    if args.question == "series":
        right = lambda t: float(t["same"].mean())  # noqa: E731
        for least in (0.5, 1, 2):
            both = pairs(table, least)
            print(
                f"{len(both)} pairs that differ by {least} points or more, same order",
                interval(both, right),
            )
        both = pairs(table, 1)
        for (source,), some in both.group_by("source", maintain_order=True):
            print(f"  {source}: {len(some)} pairs, same order {interval(some, right)}")
    if args.question == "people":
        now = lambda t: rank_correlation(t["present"], t["people"])  # noqa: E731
        then = lambda t: rank_correlation(t["new"], t["people"])  # noqa: E731
        print("rank correlation with people: present", interval(table, now))
        print("                              new    ", interval(table, then))
        print(
            "                              change ",
            interval(table, lambda t: then(t) - now(t)),
        )
    if args.save:
        table.select("photo", pl.col("present", "new").round(3)).write_csv(args.save)


if __name__ == "__main__":
    main()
