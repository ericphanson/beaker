# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "opencv-python-headless", "polars", "scipy"]
# ///
"""The third round: when beaker calls a head "sharp" or "blurred", and when it says nothing. See PLAN.md, "Third round".

    uv run words.py run EVAL --beaker FILE                # the program's answers about the labeled validation photos
    uv run words.py choose EVAL                           # what they say about each limit, for the plan
    uv run words.py run EVAL --beaker FILE --part test3   # its answers about the test photos, which nobody looks at
    uv run words.py sheets EVAL                           # two sets of sheets for the judge
    uv run words.py report EVAL ANSWERS --open            # once: what the test says about the frozen limits
    uv run words.py check EVAL --beaker FILE              # that the program says the words of this script

EVAL is the folder that holds sharpness/ and cull/, as for ../cull/rules.py. ANSWERS is a folder with first.csv and
second.csv, the answers about the two sets.
"""

import argparse
import collections
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import polars as pl

import answers
import label
import score
from score import NAN, Report, Share, Weighted, both, box_of, pick, regions

HERE = Path(__file__).resolve().parent
CULL = HERE.parent / "cull/labels"
RUN = "words"
OPENED = "dev", "test1", "test2"
SAID = score.VERDICTS  # "sharp" is 0, "soft" 1 and "blurred" 2
WORDS = ("sharp", "blurred")

# A word is given by the detail of a head: the root of its size, divided by the width of its edges. What was chosen on
# the validation photos, committed before the test.
SHARP, BLURRED = 20, 3
# The words of beaker 0.7, which go by the blur score
BEFORE = (
    regions.blur_score(1.2 / np.hypot(1.2, 2)),
    regions.blur_score(1.9 / np.hypot(1.9, 2)),
)


# ── Photos, labels and the program's answers ─────────────────


def stored(top: Path, part: str) -> Path:
    return top / "sharpness/runs" / RUN / part / "detect.jsonl"


def read(path: Path) -> dict[str, dict]:
    return {row["photo"]: row for row in answers.read_lines(path)}


def groups() -> dict[str, dict]:
    files = pl.read_parquet(HERE / "files.parquet")
    return {f"sharpness/{row['path']}": row for row in files.to_dicts()}


def best_head(row: dict) -> dict | None:
    """The bird on the sheets of ../cull: the one whose head has the narrowest edges"""
    heads = [b for b in row.get("birds") or [] if score.about(b).get("part") == "head"]
    return min(heads, key=lambda b: score.about(b)["width"], default=None)


def of_sharpness(part: str) -> list[dict]:
    """The single heads that the judges of the first two rounds saw, without those that were added because they are rare"""
    rows = score.asked(score.read_labels(part), "one")
    files = groups()
    return [
        {
            "photo": f"sharpness/{row['photo']}",
            "like": box_of(row["box"]),
            "group": files[f"sharpness/{row['photo']}"]["group"],
            "source": files[f"sharpness/{row['photo']}"]["source"],
            "weight": float(row.get("weight") or 1),
            "said": [row[f"sharpness_{i}"] for i in (1, 2)],
            "labels": "words",
        }
        for row in rows
        if not row["extra"]
    ]


def of_cull(top: Path, part: str) -> list[dict]:
    """The photos that the judges of ../cull saw. They were asked whether to keep a photo, by a stricter standard, and
    also for the word."""
    runs = [top / "sharpness/runs/merged" / p for p in (*OPENED, "test3")]
    runs = {f"sharpness/{path.name}": path for path in runs}
    runs |= {
        f"cull/photos/{p}": top / "cull/runs/merged" / p
        for p in ("shoots-dev", "shoots-test")
    }
    old, rows = {}, []
    with (CULL / f"labels-{part}.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["control"] or row["repeat"] != "0" or float(row["weight"]) == 0:
                continue
            place = next(p for p in runs if row["photo"].startswith(p + "/"))
            if place not in old:
                old[place] = read(runs[place] / "detect.jsonl")
            short = row["photo"].split("/", 1)[1]
            head = best_head(old[place][short])
            if head is None:
                continue
            source, _, who = row["group"].partition(" ")
            rows.append(
                {"photo": row["photo"], "like": answers.corners(head["bbox"])}
                | {"group": who, "source": source, "weight": float(row["weight"])}
                | {
                    "said": [row[f"sharpness_{i}"] for i in (1, 2)],
                    "labels": "keep or delete",
                }
            )
    return rows


def table_of(rows: list[dict], said: dict[str, dict]) -> dict:
    """A row for each head that is large enough for a word and that the judges could judge"""
    table = []
    for row in rows:
        bird = answers.main_bird(said[row["photo"]], row["like"])
        head = score.about(bird)
        if head.get("part") != "head" or head["pixels"] < regions.SMALLEST:
            continue
        first, second = (SAID.get(word, NAN) for word in row["said"])
        if np.isnan(first + second):
            continue
        table.append(
            {k: row[k] for k in ("photo", "group", "source", "weight", "labels")}
            | {k: head[k] for k in ("size", "width", "blur")}
            | {"detail": head["size"] ** 0.5 / head["width"]}
            | {"first": first, "second": second, "agreed": first == second}
        )
    return score.rows_of(table)


def validation(top: Path) -> dict:
    rows = [row for part in OPENED for row in of_sharpness(part)] + of_cull(top, "dev")
    return table_of(rows, read(stored(top, "validation")))


def words(table: dict, sharp=None, blurred=None) -> np.ndarray:
    """0 for "sharp", 2 for "blurred", and 1 where beaker says nothing"""
    sharp, blurred = sharp or SHARP, blurred or BLURRED
    return np.where(
        table["detail"] >= sharp, 0, np.where(table["detail"] <= blurred, 2, 1)
    )


def words_before(table: dict) -> np.ndarray:
    return np.where(
        table["blur"] <= BEFORE[0], 0, np.where(table["blur"] < BEFORE[1], 1, 2)
    )


# ── The choice of the limits ─────────────────────────────────


def curve(table: dict, word: int, measure: str = "detail"):
    """The chance that both judges say the word if they agree, by a measure: logistic regression, by Newton's method"""
    some = pick(table, table["agreed"])
    scale = np.log if measure == "detail" else lambda blur: blur / 100
    x = np.stack([np.ones(len(some[measure])), scale(some[measure])], 1)
    y, weight, line = some["first"] == word, some["weight"], np.zeros(2)
    for _ in range(50):
        chance = 1 / (1 + np.exp(-x @ line))
        slope = x.T @ (weight * (y - chance)) - 1e-3 * line
        bend = (x * (weight * chance * (1 - chance))[:, None]).T @ x + 1e-3 * np.eye(2)
        line = line + np.linalg.solve(bend, slope)
    return lambda values: 1 / (1 + np.exp(-(line[0] + line[1] * scale(values))))


def beyond(table: dict, word: int, limit: float, measure: str = "detail") -> np.ndarray:
    """The heads that get the word if this is its limit"""
    is_high = (word == 0) == (measure == "detail")
    return table[measure] >= limit if is_high else table[measure] <= limit


def expected(table: dict, word: int, limit: float, measure: str = "detail") -> float:
    """How often the word is right by the curve, over all heads beyond the limit on which the judges agree"""
    some = pick(table, table["agreed"] & beyond(table, word, limit, measure))
    if not len(some["group"]):
        return NAN
    return float(
        np.average(curve(table, word, measure)(some[measure]), weights=some["weight"])
    )


GRIDS = {
    ("detail", 0): np.arange(10, 31, 1.0),
    ("detail", 2): np.arange(7, 1.9, -0.5),
    ("blur", 0): np.arange(43, 8, -1.0),
    ("blur", 2): np.arange(63, 100, 1.0),
}
RIGHT = 0.95


def loosest(table: dict, word: int, measure: str = "detail") -> float:
    """The first limit from which on the word is right as often as it has to be"""
    good = (
        limit
        for limit in GRIDS[measure, word]
        if expected(table, word, limit, measure) >= RIGHT
    )
    return next(good, NAN)


def right(table: dict, name: str, word: int) -> dict:
    """The columns for the shares below, of the heads that a rule gives a word"""
    is_word = table[name] == word
    told = table | {"right": table["first"] == word, "said": is_word}
    told["opposite"] = table["first"] == 2 - word
    told["either"] = (table["first"] == word) | (table["second"] == word)
    return told


def shares(
    report: Report, question: str, table: dict, names, subgroup="all", limits=None
):
    """For each word, how often it is right and how often it is said"""
    for word, title in ((0, "sharp"), (2, "blurred")):
        for name in names:
            told = right(table, name, word)
            has = told["said"]
            both_say = pick(told, has & told["agreed"])
            limit = (limits or {}).get("right")
            report.add(
                question,
                f"{title}: both judges say so, where they agree",
                both_say,
                {name: Weighted("right")},
                limit,
                subgroup,
            )
            limit = (limits or {}).get("opposite")
            report.add(
                question,
                f"{title}: both judges say the opposite",
                both_say,
                {name: Weighted("opposite")},
                limit,
                subgroup,
            )
            report.add(
                question,
                f"{title}: at least one judge says so",
                pick(told, has),
                {name: Weighted("either")},
                None,
                subgroup,
            )
            report.add(
                question,
                f"{title}: said",
                told,
                {name: Weighted("said")},
                None,
                subgroup,
            )
            true = pick(told, told["agreed"] & told["right"])
            report.add(
                question,
                f"{title}: said, where both judges say so",
                true,
                {name: Weighted("said")},
                None,
                subgroup,
            )


GROUPS = {
    "all": lambda t: np.full(len(t["group"]), True),
    "heads under 100 px": lambda t: t["size"] < 100,
    "heads of 100 to 200 px": lambda t: (t["size"] >= 100) & (t["size"] < 200),
    "heads of 200 to 400 px": lambda t: (t["size"] >= 200) & (t["size"] < 400),
    "heads from 400 px": lambda t: t["size"] >= 400,
    "inat": lambda t: t["source"] == "inat",
    "commons": lambda t: t["source"] == "commons",
}


def choose(options):
    table = validation(options.eval)
    for name in ("words", "keep or delete"):
        some = pick(table, table["labels"] == name)
        agreed = some["first"][some["agreed"]]
        print(f"\n## Labels: {name}\n")
        print(
            f"{len(some['group'])} heads, both judges: "
            + ", ".join(
                f"{word} {int((agreed == k).sum())}" for word, k in SAID.items()
            )
        )
        print(
            "\n| word | measure | limit | heads with it | said | right, counted | right, by the curve | said, where both judges say so |"
        )
        print("|---|---|---|---|---|---|---|---|")
        for (measure, word), grid in GRIDS.items():
            for limit in grid:
                has, weight = beyond(some, word, limit, measure), some["weight"]
                asked, true = (
                    has & some["agreed"],
                    some["agreed"] & (some["first"] == word),
                )
                if asked.sum() < score.SMALLEST:
                    continue
                cells = (
                    has.sum(),
                    f"{weight[has].sum() / weight.sum():.0%}",
                    f"{weight[asked & true].sum() / weight[asked].sum():.1%}",
                    f"{expected(some, word, limit, measure):.1%}",
                    f"{weight[asked & true].sum() / weight[true].sum():.0%}",
                )
                title = ("sharp", "soft", "blurred")[word]
                print(
                    f"| {title} | {measure} | {limit:g} | "
                    + " | ".join(map(str, cells))
                    + " |"
                )
        for measure in ("detail", "blur"):
            for word, title in ((0, "sharp"), (2, "blurred")):
                print(
                    f"\n{title} by {measure}, right in {RIGHT:.0%} by the curve: from {loosest(some, word, measure):g}"
                )
    report = Report()
    table |= {"new": words(table), "0.7": words_before(table)}
    for name in ("words", "keep or delete"):
        for group, among in GROUPS.items():
            shares(
                report,
                name,
                pick(table, among(table) & (table["labels"] == name)),
                ("new", "0.7"),
                group,
            )
    report.print()
    report.save(HERE / "results/words-validation.csv")


def main():
    arguments = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    steps = {"choose": choose}
    arguments.add_argument("step", choices=list(steps))
    arguments.add_argument("eval", type=Path)
    options = arguments.parse_args()
    steps[options.step](options)


if __name__ == "__main__":
    sys.exit(main())
