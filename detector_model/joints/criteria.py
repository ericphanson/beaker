"""Check the criteria for the head, which docs/training/joints.md explains, against two labelings of the same birds.

    python criteria.py DIR HEAD.jsonl RIG.jsonl FIRST.jsonl SECOND.jsonl

Each number is the mean over both labelings. The intervals are 95% of 2,000 draws of the birds. A bird for which the
detector finds nothing counts as if none of its joints were found, and so does one without a rig.
"""

import argparse
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from labels import KIND, errors, read

SHARED = ["tail_base", "tail", "leg", "foot"]  # the joints that the rig has, too
KINDS = ["flying", "long legs", "other"]
DRAWS = 2000

Numbers = Callable[[pd.DataFrame, np.ndarray], float]


def percent(part: pd.Series, of: pd.Series, weights: np.ndarray) -> float:
    count = of @ weights
    return 100 * (part & of) @ weights / count if count else np.nan


def near(rows, weights) -> float:
    """Of the visible joints that were found, those within 10%."""
    return percent(rows.gap < 10, rows.visible & rows.said, weights)


def median(rows, weights) -> float:
    there = (rows.visible & rows.said).to_numpy() & (weights > 0)
    gaps, weights = rows.gap.to_numpy()[there], weights[there]
    order = np.argsort(gaps)
    half = np.searchsorted(weights[order].cumsum(), weights.sum() / 2)
    return float(gaps[order][half]) if len(gaps) else np.nan


def found(rows, weights) -> float:
    return percent(rows.said, rows.visible, weights)


def false(rows, weights) -> float:
    return percent(rows.said, ~rows.visible, weights)


def right(rows, weights) -> float:
    """Of all visible joints, those that were found and are within 10%."""
    return percent(rows.said & (rows.gap < 10), rows.visible, weights)


def spoiled(rows, weights) -> float:
    """Of the birds that the detector finds, those with a visible joint that was found and is off by more than 20%."""
    far = rows.visible & rows.said & (rows.gap > 20)
    birds = pd.DataFrame({"far": far, "weight": weights, "found": rows.detected})
    birds = birds.groupby(rows.bird).agg("max")
    return percent(birds.far, birds.found, birds.weight.to_numpy())


class Test:
    """The errors against both labelings, and the same draws of birds for all intervals."""

    def __init__(self, birds: pd.DataFrame, truths: list[dict]):
        self.birds, self.truths = birds, truths
        rng = np.random.default_rng(0)
        self.draws = rng.multinomial(len(birds), [1 / len(birds)] * len(birds), DRAWS)

    def rows(self, source: dict) -> list[pd.DataFrame]:
        numbers = {name: k for k, name in enumerate(self.birds.name)}
        tables = [errors(source, truth, self.birds) for truth in self.truths]
        return [
            table.assign(
                number=table.bird.map(numbers), detected=table.bird.isin(set(source))
            )
            for table in tables
        ]

    def mean(self, number: Numbers, tables: list[pd.DataFrame]) -> np.ndarray:
        """The number for the birds as they are, and then for each draw."""
        weights = np.vstack([np.ones(len(self.birds)), self.draws])
        each = [
            [number(rows, w[rows.number.to_numpy()]) for w in weights]
            for rows in tables
        ]
        # A draw may have no hidden bill, for example.
        return pd.DataFrame(each).mean().to_numpy()


def text(values: np.ndarray) -> str:
    low, high = np.nanpercentile(values[1:], [2.5, 97.5])
    return f"{values[0]:5.1f} ({low:.1f} to {high:.1f})"


def few(tables: list[pd.DataFrame], column: str, *values: str) -> list[pd.DataFrame]:
    return [rows[rows[column].isin(values)] for rows in tables]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("dir", "head", "rig", "first", "second"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    head, rig = read([args.head]), read([args.rig])
    truths = [read([args.first]), read([args.second])]
    birds = pd.read_parquet(args.dir / "birds.parquet")
    birds = birds[birds.name.isin(set(truths[0]) | set(truths[1]))]
    test = Test(birds, truths)
    print(
        f"{len(birds)} birds, usable in both labelings: {len(set(truths[0]) & set(truths[1]))}"
    )
    print("not found by the detector:", *sorted(set(birds.name) - set(head)))
    print("without a rig:", *sorted(set(birds.name) - set(rig)))
    tables = test.rows(head)

    def check(what: str, values: np.ndarray, passes: bool) -> None:
        print(f"{'passed' if passes else 'FAILED'}  {what}: {text(values)}")

    print("\nCriteria")
    values = test.mean(near, tables)
    check("1. within 10%, at least 88", values, values[0] >= 88)
    values = test.mean(median, tables)
    check("1. median, at most 3.5", values, values[0] <= 3.5)
    values = test.mean(found, tables)
    check("2. found, at least 82", values, values[0] >= 82)
    values = test.mean(false, tables)
    check("2. hidden but reported, at most 13", values, values[0] <= 13)
    for kind in KINDS:
        values = test.mean(near, few(tables, "kind", kind))
        check(f"3. {kind}, within 10%, at least 84", values, values[0] >= 84)

    def against_rig(names: set[str]) -> list[np.ndarray]:
        some = Test(birds[birds.name.isin(names)], truths)
        both = [few(some.rows(each), "joint", *SHARED) for each in (head, rig)]
        one, other = (some.mean(right, each) for each in both)
        return [one, other, one - other]

    one, other, more = against_rig(set(head) & set(rig))
    low = np.percentile(more[1:], 2.5)
    check("4. head minus rig, at least 20 and 10", more, more[0] >= 20 and low > 10)
    print(f"        common birds: head {text(one)}, rig {text(other)}")
    one, other, more = against_rig(set(birds.name))
    print(f"        all birds: head {text(one)}, rig {text(other)}, {text(more)}")
    values = test.mean(spoiled, tables)
    check("5. birds with a joint off by over 20%, at most 20", values, values[0] <= 20)

    numbers = {"median": median, "<10%": near, "found": found, "false": false}
    parts = [("joint", each) for each in dict.fromkeys(KIND)]
    parts += [("kind", kind) for kind in KINDS]
    lines = {}
    for column, value in parts:
        some = few(tables, column, value)
        lines[value] = {
            "labels": round(np.mean([rows.visible.sum() for rows in some])),
            **{name: text(test.mean(each, some)) for name, each in numbers.items()},
        }
    print("\n" + pd.DataFrame(lines).T.to_string())


if __name__ == "__main__":
    main()
