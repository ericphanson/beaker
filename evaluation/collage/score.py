# /// script
# requires-python = ">=3.12"
# dependencies = ["httpx", "numpy>=2", "pillow", "polars"]
# ///
"""Compares the judges' answers with the birds that beaker leaves out of a collage.

    uv run score.py labels JUDGE1 JUDGE2 TEST   join the answers of both judges: labels/dev.csv, and those about test birds in TEST
    uv run score.py agree LABELS...             how often the judges agree with each other
    uv run score.py dev                         compare rules on the validation birds
    uv run score.py program dev|test            today's rules, the chosen ones, and none

`dev` applies the rules to beaker's numbers in birds.csv. `program` takes the verdicts of beaker itself: `ring` in birds.csv, made
with today's rules, and `ring` in after.csv, made with the chosen ones.
"""

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import polars as pl

from material import CANVAS, COMPANY, collages

HERE = Path(__file__).resolve().parent
LABELS = HERE / "labels"
VERDICTS = ["leave out", "unsure", "keep"]
REASONS = ["cut off", "hidden", "blurred", "too small", "bad cutout", "no bird"]
TIMES = 10_000
# How much of the canvas birds cover in the layout `ring`: `Style::covered` of beaker-collage
COVERED = 0.18


@dataclass(frozen=True)
class Rules:
    """The limits of beaker-collage. With 0 or infinity, a rule never applies."""

    small: float = 0.4
    blur: float = 0.4
    whole: float = 0.8
    head: bool = True
    edge: float = 0.05
    elsewhere: float = 0.35
    # Whether the size of a small bird counts for `blur`, instead of that at which most others look sharp.
    own: bool = False

    def flaws(self, birds: pl.DataFrame) -> dict[str, np.ndarray]:
        """`birds` need the columns of `in_collages`."""
        numbers = lambda name: np.array(birds[name].to_list(), dtype=float)
        sides = lambda name: np.array(birds[name].str.split(" ").to_list())
        solid, at_edge = sides("solid").astype(float), sides("at_edge") == "true"
        is_soft = numbers("crisp") < self.blur * numbers("unit")
        return {
            "too small": numbers("size") < self.small,
            "blurred": (numbers("clear") < self.blur) & (is_soft | (not self.own)),
            "torn": numbers("whole") < self.whole,
            "no head": numbers("headless").astype(bool) & self.head,
            "cut off": (solid > np.where(at_edge, self.edge, self.elsewhere)).any(axis=1),
        }

    def left_out(self, birds: pl.DataFrame) -> np.ndarray:
        return np.any(list(self.flaws(birds).values()), axis=0)


TODAY = Rules()
CHOSEN = Rules(small=0.25, blur=0.5, whole=0.85, edge=0.15, elsewhere=np.inf, own=True)
NONE = Rules(small=0, blur=0, whole=0, head=False, edge=np.inf, elsewhere=np.inf)


def join(judges: list[Path], test: Path) -> None:
    key = pl.read_csv(HERE / "key.csv")
    for k, path in enumerate(judges, 1):
        answers = pl.read_csv(path)
        assert sorted(answers["number"]) == sorted(key["number"]), path
        assert set(answers["verdict"]) <= set(VERDICTS), path
        assert set(answers["reason"].drop_nulls()) <= set(REASONS), path
        assert ((answers["verdict"] == "keep") == answers["reason"].is_null()).all(), path
        key = key.join(
            answers.rename({"verdict": f"judge_{k}", "reason": f"reason_{k}"}),
            on="number",
        )
    # Of birds that come up twice, the lower number counts. The other one only shows how consistent a judge is.
    key = key.sort("number").with_columns(again=pl.col("number").rank("ordinal").over("id") > 1)
    second = key.filter("again").select("id", again_1="judge_1", again_2="judge_2")
    labels = key.filter(~pl.col("again")).join(second, on="id", how="left")
    said = lambda verdict: (pl.col("judge_1") == verdict).cast(int) + (pl.col("judge_2") == verdict).cast(int)
    labels = labels.with_columns(
        label=pl.when(said("keep") > 0, said("leave out") == 0)
        .then(pl.lit("wanted"))
        .when(said("leave out") > 0, said("keep") == 0)
        .then(pl.lit("unwanted"))
        .otherwise(pl.lit("disputed"))
    )
    labels = labels.select(
        "id",
        "judge_1",
        "reason_1",
        "judge_2",
        "reason_2",
        "again_1",
        "again_2",
        "label",
    )
    parts = pl.read_csv(HERE / "birds.csv", infer_schema_length=None).select("id", "part")
    LABELS.mkdir(exist_ok=True)
    for part, path in {"dev": LABELS / "dev.csv", "test": test}.items():
        mine = labels.join(parts.filter(pl.col("part") == part), on="id").drop("part").sort("id")
        mine.write_csv(path)
        print(part, mine.height)


def kappa(one: list[int], two: list[int], linear: bool = False) -> float:
    count = max(*one, *two) + 1
    seen = np.zeros((count, count))
    np.add.at(seen, (one, two), 1 / len(one))
    apart = np.abs(np.subtract.outer(np.arange(count), np.arange(count)))
    cost = apart if linear else apart > 0
    chance = np.outer(seen.sum(axis=1), seen.sum(axis=0))
    return 1 - (cost * seen).sum() / (cost * chance).sum()


def agree(paths: list[Path]) -> None:
    labels = pl.concat([pl.read_csv(path, infer_schema_length=None) for path in paths])
    ranks = lambda frame, name: [VERDICTS.index(verdict) for verdict in frame[name]]
    print(labels.group_by("judge_1", "judge_2").len().pivot("judge_2", index="judge_1", values="len", sort_columns=True))
    pairs = {
        "both judges": ("judge_1", "judge_2"),
        "judge 1 again": ("judge_1", "again_1"),
        "judge 2 again": ("judge_2", "again_2"),
    }
    for name, (one, two) in pairs.items():
        both = labels.drop_nulls([one, two])
        one, two = ranks(both, one), ranks(both, two)
        same = np.mean(np.array(one) == np.array(two))
        print(f"{name}: {len(one)} birds, same {same:.1%}, kappa {kappa(one, two):.2f}, linear {kappa(one, two, True):.2f}")
        out = [[int(rank == 0) for rank in side] for side in (one, two)]
        print(f"    leave out or not: same {np.mean(np.array(out[0]) == np.array(out[1])):.1%}, kappa {kappa(*out):.2f}")
    print(labels["label"].value_counts(sort=True).rows())
    for name in ("disputed", "unwanted"):
        mine = labels.filter(pl.col("label") == name)
        reasons = pl.concat([mine["reason_1"], mine["reason_2"]]).drop_nulls()
        print(name, "reasons:", reasons.value_counts(sort=True).rows())
    both = labels.drop_nulls(["reason_1", "reason_2"])
    print(f"same reason, if both gave one: {(both['reason_1'] == both['reason_2']).mean():.1%} of {both.height}")


class Sample:
    """Birds with their labels, and 10,000 samples of them, drawn within each group of the drawing."""

    def __init__(self, birds: pl.DataFrame):
        self.birds = birds
        self.weight = birds["weight"].to_numpy()
        self.wanted = (birds["label"] == "wanted").to_numpy()
        self.unwanted = (birds["label"] == "unwanted").to_numpy()
        random = np.random.default_rng(1)
        counts = np.zeros((TIMES, birds.height))
        cells = birds.select(cell=pl.struct("kind", "stratum").rank("dense"))["cell"].to_numpy()
        for cell in np.unique(cells):
            mine = np.flatnonzero(cells == cell)
            counts[:, mine] = random.multinomial(len(mine), np.full(len(mine), 1 / len(mine)), TIMES)
        # The first row is the sample itself.
        self.counts = np.vstack([np.ones(birds.height), counts]) * self.weight

    def rate(self, part: np.ndarray, whole: np.ndarray) -> np.ndarray:
        with np.errstate(invalid="ignore"):
            return 100 * (self.counts @ (part & whole)) / (self.counts @ whole)

    def corrections(self, out: np.ndarray) -> np.ndarray:
        wrong = self.wanted & out | self.unwanted & ~out
        return self.rate(wrong, np.ones_like(out))

    def row(self, out: np.ndarray, today: np.ndarray | None = None) -> list[str]:
        cells = [
            span(self.rate(out, np.ones_like(out))),
            span(self.rate(out, self.wanted)),
            span(self.rate(~out, self.unwanted)),
            span(self.corrections(out)),
        ]
        if today is not None:
            cells.append(span(self.corrections(out) - self.corrections(today), "+"))
        return cells


def span(values: np.ndarray, sign: str = "") -> str:
    low, high = np.nanquantile(values[1:], [0.025, 0.975])
    return f"{values[0]:{sign}.1f} ({low:{sign}.1f} to {high:{sign}.1f})"


def table(head: list[str], rows: list[list[str]]) -> None:
    for row in [head, ["---"] * len(head), *rows]:
        print("| " + " | ".join(row) + " |")
    print()


PARTS = {"dev": "Validation set", "test": "Test set"}
RULES = {"today": TODAY, "chosen": CHOSEN, "none": NONE}
HEAD = ["Rules", "Left out", "Lost", "Let in", "Corrections", "Difference"]


def groups(part: str, birds: pl.DataFrame) -> dict[str, Sample]:
    labels = pl.read_csv(LABELS / f"{part}.csv", infer_schema_length=None)
    birds = birds.filter(pl.col("part") == part).join(labels, on="id", validate="1:1").sort("id")
    kinds = {
        "ordinary photos": ["inat"],
        "other photos": ["other"],
        "all photos": ["inat", "other"],
    }
    return {name: Sample(birds.filter(pl.col("kind").is_in(kind))) for name, kind in kinds.items()}


def by_rule(sample: Sample, flaws: dict[str, np.ndarray]) -> None:
    rows = []
    count = lambda birds: str(int(birds.sum()))
    out = np.any(list(flaws.values()), axis=0)
    for name, has in flaws.items():
        others = np.any([other for key, other in flaws.items() if key != name], axis=0)
        rows.append(
            [name, count(has), count(has & sample.wanted), count(has & sample.unwanted)]
            + [
                span(sample.rate(sample.unwanted, has)),
                span(sample.rate(sample.wanted, has)),
            ]
            + [f"{count(has & ~others)}: {count(has & ~others & sample.wanted)} / {count(has & ~others & sample.unwanted)}"]
            + [span(sample.corrections(others) - sample.corrections(out), "+")]
        )
    table(
        [
            "Rule",
            "Birds",
            "Wanted",
            "Unwanted",
            "Unwanted, %",
            "Wanted, %",
            "Alone: wanted / unwanted",
            "Without it",
        ],
        rows,
    )


def by_reason(sample: Sample, out: np.ndarray) -> None:
    rows = []
    for reason in REASONS:
        gave = (sample.birds["reason_1"] == reason).fill_null(False) | (sample.birds["reason_2"] == reason).fill_null(False)
        gave = gave.to_numpy() & sample.unwanted
        rows.append(
            [
                reason,
                str(int(gave.sum())),
                span(sample.rate(out, gave)) if gave.any() else "",
            ]
        )
    table(["Reason of a judge", "Unwanted birds", "Left out, %"], rows)


def read_birds() -> pl.DataFrame:
    return in_collages(pl.read_csv(HERE / "birds.csv", infer_schema_length=None))


def in_collages(birds: pl.DataFrame) -> pl.DataFrame:
    """The size and the sharpness of each bird, compared with the others in the collage that `material.py verdicts` made."""
    room = (COVERED * CANVAS / COMPANY) ** 0.5
    known = {row["id"]: row for row in birds.iter_rows(named=True)}
    rows = []
    for (part,), mine in birds.group_by("part", maintain_order=True):
        ordinary = mine.filter(pl.col("draw") == "ordinary")["id"].to_list()
        for tested, company in collages(part, mine["id"].to_list(), ordinary).values():
            unit, crisp = (sorted(known[bird][name] for bird in company)[COMPANY // 2] for name in ("unit", "crisp"))
            usual = min(room, unit)
            crisp = min(usual, crisp)
            has_heads = sum(known[bird]["has_head"] for bird in company) > COMPANY / 2
            for bird in tested:
                own = known[bird]
                rows.append((bird, own["unit"] / usual, own["crisp"] / crisp, has_heads and not own["has_head"]))
    found = pl.DataFrame(rows, schema=["id", "size", "clear", "headless"], orient="row")
    return birds.drop("size", "clear", "headless").join(found, on="id", validate="1:1")


def dev() -> None:
    values = {
        "small": [0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.8],
        "blur": [0, 0.2, 0.4, 0.45, 0.5, 0.55, 0.6, 0.8],
        "whole": [0, 0.6, 0.8, 0.85, 0.9, 0.95],
        "head": [True, False],
        "edge": [0.025, 0.05, 0.1, 0.15, 0.2, 0.3, np.inf],
        "elsewhere": [0.175, 0.3, 0.35, 0.4, 0.7, np.inf],
        "own": [False, True],
    }
    for name, sample in groups("dev", read_birds()).items():
        print(f"## {PARTS['dev']}, {name}: {sample.birds['label'].value_counts(sort=True).rows()}\n")
        today = TODAY.left_out(sample.birds)
        rows = [[title, *sample.row(rules.left_out(sample.birds), today)] for title, rules in RULES.items()]
        for title, start in {"today": TODAY, "chosen": CHOSEN}.items():
            for limit, tried in values.items():
                for value in tried:
                    if value != getattr(start, limit):
                        out = replace(start, **{limit: value}).left_out(sample.birds)
                        rows.append([f"{title}, `{limit}` = {value}", *sample.row(out, today)])
        table(HEAD, rows)
        for title, rules in {"Today's": TODAY, "Chosen": CHOSEN}.items():
            print(f"{title} rules:\n")
            by_rule(sample, rules.flaws(sample.birds))
            by_reason(sample, rules.left_out(sample.birds))


def program(part: str) -> None:
    after = pl.read_csv(HERE / "after.csv").select("id", after_ring="left_out_ring", after_packed="left_out_packed")
    birds = read_birds().join(after, on="id", validate="1:1")
    for name, sample in groups(part, birds).items():
        print(f"## {PARTS[part]}, {name}: {sample.birds['label'].value_counts(sort=True).rows()}\n")
        said = {
            column: sample.birds[column].to_numpy()
            for column in (
                "left_out_ring",
                "after_ring",
                "left_out_packed",
                "after_packed",
            )
        }
        today, chosen = said["left_out_ring"], said["after_ring"]
        rows = {
            "today": today,
            "chosen": chosen,
            "none": np.zeros_like(today),
            "today, `packed`": said["left_out_packed"],
            "chosen, `packed`": said["after_packed"],
        }
        table(HEAD, [[title, *sample.row(out, today)] for title, out in rows.items()])
        better = sample.corrections(chosen) - sample.corrections(np.zeros_like(chosen))
        print(f"Chosen rules compared with none: {span(better, '+')}\n")
        for title, rules in {"Today's": TODAY, "Chosen": CHOSEN}.items():
            same = (rules.left_out(sample.birds) == rows[title.split("'")[0].lower()]).sum()
            print(f"{title} rules, from beaker's numbers, which agree with the program on {same} of {len(chosen)} birds:\n")
            by_rule(sample, rules.flaws(sample.birds))
            by_reason(sample, rules.left_out(sample.birds))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["labels", "agree", "dev", "program"])
    parser.add_argument("paths", nargs="*", type=Path)
    arguments = parser.parse_args()
    match arguments.command:
        case "labels":
            *judges, test = arguments.paths
            join(judges, test)
        case "agree":
            agree(arguments.paths)
        case "dev":
            dev()
        case "program":
            program(str(arguments.paths[0]))


if __name__ == "__main__":
    main()
