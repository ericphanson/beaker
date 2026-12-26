# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "opencv-python-headless", "polars", "scipy"]
# ///
"""Every number of PLAN.md: beaker's answers against the labels, with 95% intervals.

    uv run score.py run FOLDER --part dev --variant now --beaker path/to/beaker
    uv run score.py run FOLDER --part dev --variant box=inner60,NOISY=0.06
    uv run score.py run FOLDER --part dev --variant now --beaker path/to/beaker --worse
    uv run score.py check FOLDER --part dev                    # regions.py against the program
    uv run score.py fit FOLDER --part dev                      # limits for the simple measures
    uv run score.py constants FOLDER --part dev                # each constant off, halved, doubled
    uv run score.py report FOLDER --part dev --variants now box=inner60
    uv run score.py report FOLDER --part test1 --variants repaired now --open

`run` asks the program and keeps its answers (answers.py), so that `report` can be repeated without it.
--worse adds photos made worse on purpose, once labels-<part>.csv says which are sharp or blurred.
Several variants are compared photo by photo with the first one, all in results/<part>.csv. The results
of a sealed part are shown only with --open, which adds those of the first variant to OPENED.md.
"""

import argparse
import csv
import datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta, rankdata

import answers
from answers import corners, main_bird, read_lines, regions

HERE = Path(__file__).parent
TIMES = 2000  # resamples
NAN = float("nan")
VERDICTS = {"sharp": 0, "soft": 1, "blurred": 2}
SMALLEST = 8  # no number from fewer rows
MEASURES = (
    "laplacian",
    "tenengrad",
    "tenengrad / variance",
    "plain ratio",
    "PaQ-2-PiQ",
)


# Metrics --------------------------------------------------------------------------------------------
# A table is a dictionary of columns, one of which, `group`, says what is resampled together. A metric
# makes a number of a table, NaN if it cannot.


class Share:
    """The share of the rows in which a column is true, among those in which another one is."""

    def __init__(self, column: str, among: str | None = None):
        self.column, self.among = column, among

    def values(self, table) -> np.ndarray:
        values = table[self.column]
        return values if self.among is None else values[table[self.among]]

    def __call__(self, table) -> float:
        values = self.values(table)
        return float(np.mean(values)) if len(values) else NAN

    def as_many(self, table) -> float:
        """How many rows of equal weight would tell as much"""
        return len(self.values(table))


class Weighted(Share):
    """The same, of rows that stand for `weight` rows each"""

    def weights(self, table) -> np.ndarray:
        weights = table["weight"]
        return weights if self.among is None else weights[table[self.among]]

    def __call__(self, table) -> float:
        weights = self.weights(table)
        return (
            float(self.values(table) @ weights / weights.sum()) if len(weights) else NAN
        )

    def as_many(self, table) -> float:
        weights = self.weights(table)
        return weights.sum() ** 2 / (weights**2).sum() if len(weights) else 0


def auc(high: np.ndarray, low: np.ndarray) -> float:
    """The chance that a value of `high` is above one of `low`."""
    if not (len(high) and len(low)):
        return NAN
    ranks = rankdata(np.concatenate([high, low]))[: len(high)]
    return float((ranks.mean() - (len(high) + 1) / 2) / len(low))


def ranking(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman's correlation."""
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return NAN
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def kappa(a: np.ndarray, b: np.ndarray, weight: np.ndarray | None = None) -> float:
    """Cohen's, over the three verdicts; to be off by two counts twice."""
    if not len(a):
        return NAN
    counts = np.bincount((a * 3 + b).astype(int), weight, 9).reshape(3, 3)
    shares, apart = counts / counts.sum(), np.abs(np.arange(3)[:, None] - np.arange(3))
    by_chance = (np.outer(shares.sum(1), shares.sum(0)) * apart).sum()
    return float(1 - (shares * apart).sum() / by_chance) if by_chance else NAN


def plain_kappa(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's, for answers without an order"""
    by_chance = sum(np.mean(a == word) * np.mean(b == word) for word in np.unique(a))
    return (
        float((np.mean(a == b) - by_chance) / (1 - by_chance)) if by_chance < 1 else NAN
    )


def auc_of(measure: str, positive: str = "positive"):
    return lambda t: auc(t[measure][t[positive]], t[measure][~t[positive]])


def pick(table: dict, mask: np.ndarray) -> dict:
    return {name: column[mask] for name, column in table.items()}


def rows_of(rows: list[dict]) -> dict:
    """Columns from rows. Missing numbers are NaN."""
    if not rows:
        return {"group": np.array([], str)}
    names = {name: None for row in rows for name in row}
    table = {}
    for name in names:
        values = [row.get(name) for row in rows]
        if any(isinstance(v, str) for v in values):
            table[name] = np.array([v or "" for v in values])
        elif all(isinstance(v, (bool, np.bool_)) for v in values):
            table[name] = np.array(values, bool)
        else:
            table[name] = np.array([NAN if v is None else v for v in values], float)
    return table


def resample(table: dict, metrics: dict) -> dict[str, np.ndarray]:
    """Each metric on TIMES tables made by drawing whole groups, the same ones for all metrics."""
    _, group = np.unique(table["group"], return_inverse=True)
    members = [np.flatnonzero(group == g) for g in range(group.max() + 1)]
    rng = np.random.default_rng(0)
    values = {name: np.empty(TIMES) for name in metrics}
    for i in range(TIMES):
        drawn = rng.integers(len(members), size=len(members))
        part = pick(table, np.concatenate([members[g] for g in drawn]))
        for name, metric in metrics.items():
            values[name][i] = metric(part)
    return values


def middle_95(values: np.ndarray) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if len(values) < TIMES / 2:
        return NAN, NAN
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def exact_95(share: float, rows: float) -> tuple[float, float]:
    """Clopper and Pearson's. Resampling cannot tell none in ten from none in a thousand."""
    hits = share * rows if rows % 1 else round(share * rows)
    low = beta.ppf(0.025, hits, rows - hits + 1) if hits else 0.0
    high = beta.ppf(0.975, hits + 1, rows - hits) if hits < rows else 1.0
    return float(low), float(high)


def outcome(value, low, high, limit: tuple[str, float], whole: bool = True) -> str:
    """`limit` is ("least", x) or ("most", x). A subgroup, which is not `whole`, fails only with all
    of its interval."""
    kind, bound = limit
    if not np.isfinite([value, low, high]).all():
        return "no data"
    if kind == "most":
        value, low, high, bound = -value, -high, -low, -bound
    if low >= bound:
        return "passes"
    return "fails" if (value if whole else high) < bound else "not shown"


class Report:
    def __init__(self):
        self.rows = []

    def add(
        self, question, what, table, metrics, limit=None, subgroup="all", apart=None
    ):
        """Metrics by variant on one table, and how far the others are from the first. `limit` holds
        for the first, or with `apart` for the difference."""
        count = len(table["group"])
        about = {
            "question": question,
            "what": what,
            "subgroup": subgroup,
            "rows": count,
        }
        if count < SMALLEST:
            self.rows.append(about | {"outcome": "too few" if limit else ""})
            return
        about["groups"] = len(np.unique(table["group"]))
        drawn = resample(table, metrics)
        first = next(iter(metrics))
        points = {name: metric(table) for name, metric in metrics.items()}
        for name, metric in metrics.items():
            low, high = middle_95(drawn[name])
            mine = about
            if isinstance(metric, Share) and np.isfinite(points[name]):
                rows = len(metric.values(table))
                exact = exact_95(points[name], metric.as_many(table))
                low, high = np.nanmin([low, exact[0]]), np.nanmax([high, exact[1]])
                mine = about | {"rows": rows}
            self.one(mine, name, points[name], low, high, None if apart else limit)
        for name in list(metrics)[1:]:
            low, high = middle_95(drawn[first] - drawn[name])
            value = points[first] - points[name]
            wanted = limit if apart in (True, name) else None
            self.one(about, f"{first} − {name}", value, low, high, wanted)

    def one(self, about, name, value, low, high, limit):
        row = about | {"variant": name, "value": value, "low": low, "high": high}
        if limit:
            row["limit"] = f"{'≥' if limit[0] == 'least' else '≤'} {limit[1]:g}"
            row["outcome"] = outcome(
                value, low, high, limit, about["subgroup"] == "all"
            )
        if row not in self.rows:
            self.rows.append(row)

    def print(self):
        last = None
        for row in self.rows:
            if row["question"] != last:
                last = row["question"]
                print(f"\n## Question {last}\n")
                print("| | | variant | value | 95% | rows | groups | limit | |")
                print("|---|---|---|---|---|---|---|---|---|")
            print("| " + " | ".join(self.cells(row)) + " |")

    @staticmethod
    def cells(row) -> list[str]:
        number = "value" in row and np.isfinite(row["value"])
        return [
            row["what"],
            row["subgroup"],
            row.get("variant", ""),
            f"{row['value']:.3f}" if number else "–",
            f"{row['low']:.3f} to {row['high']:.3f}" if number else "",
            str(row["rows"]),
            str(row.get("groups", "")),
            row.get("limit", ""),
            row.get("outcome", ""),
        ]

    def save(self, path: Path):
        path.parent.mkdir(exist_ok=True)
        names = (
            "question what subgroup variant value low high rows groups limit outcome"
        )
        with path.open("w", newline="") as f:
            out = csv.DictWriter(f, names.split(), lineterminator="\n")
            out.writeheader()
            for row in self.rows:
                numbers = {
                    k: f"{row[k]:.4f}" for k in ("value", "low", "high") if k in row
                }
                out.writerow(row | numbers)


# What is known of each photo --------------------------------------------------------------------------


def edge(sharpness: dict) -> float:
    """Width of the edges in pixels."""
    resolved = sharpness["resolved"]
    return sharpness["pixels"] / resolved if resolved else 1e6


def place_in_cull(sharpness: dict | None) -> float:
    """`better` in series.rs as one number, less is better: the blur without regard to the size of the
    head. The evaluation of series took out the rule of the first round that small heads go by their size,
    after those with a word."""
    if sharpness is None:
        return 3000.0
    width = edge(sharpness)
    blur = regions.blur_score(width / np.hypot(width, 2))
    return (0 if sharpness["part"] == "head" else 1000) + blur


def about(bird: dict | None) -> dict:
    """What the program says of one bird. `size` is the root of width times height of the head's box, or
    of the bird's if there is no head."""
    sharpness = bird and bird.get("sharpness")
    if not sharpness or "blur" not in sharpness:
        return {"found": False, "place": place_in_cull(None)}
    box = corners((bird["head"] if sharpness["part"] == "head" else bird)["bbox"])
    return {
        "found": True,
        "part": sharpness["part"],
        "verdict": VERDICTS.get(sharpness["verdict"]),
        "blur": sharpness["blur"],
        "width": edge(sharpness),
        "size": float(np.sqrt(np.prod(box[2:] - box[:2]))),
        "pixels": sharpness["pixels"],
        "place": place_in_cull(sharpness),
    }


def tie_of(variant: str) -> float:
    """Shots that differ by less are both kept. The program "now" kept one."""
    return (answers.parse(variant) or {}).get("TIE", regions.TIE)


def kept_alone(places: list[float], tie: float) -> int:
    """1 if `cull` keeps only the first of two shots, −1 if only the second, 0 if both"""
    apart = places[1] - places[0]
    judged = all(place % 1000 <= 100 for place in places)
    return 0 if judged and abs(apart) < tie else int(np.sign(apart))


class Answers:
    """The answers of one variant, by photo."""

    def __init__(self, folder: Path, part: str, variant: str, base: str):
        of_variant, of_base = (folder / "runs" / v / part for v in (variant, base))

        def read(name, place=of_variant):
            return {row["photo"]: row for row in read_lines(place / name)}

        self.birds = read("detect.jsonl")
        self.crops = read("crops.jsonl", of_base) | read("crops.jsonl")
        self.squares = read("squares.jsonl")
        self.worse = read("worse.jsonl")
        # Not all of them change with the measure.
        self.whole = read("whole.jsonl", of_base) | read("whole.jsonl")
        self.base_crops = read("crops.jsonl", of_base)
        self.simple = read("simple.jsonl", of_base)
        if not self.birds:
            raise SystemExit(f"{variant} was not run on {part}")

    def bird(self, photo: str, like=None) -> dict:
        """What the variant says of the main bird, or of the one with the box `like`."""
        found = about(main_bird(self.birds.get(photo, {}), like))
        if not found["found"]:
            return found
        crop = self.crops.get(f"{photo}#bird", {})
        return found | {
            "blur of the head": found["blur"] if found["part"] == "head" else None,
            "blur of the bird": (crop.get("sharpness") or {}).get("blur"),
        }

    def others(self, photo: str) -> dict:
        """The simple measures of the box, turned so that more is blurrier."""
        row = self.simple.get(photo, {})
        part = row.get("part") or {}
        crop = self.base_crops.get(f"{photo}#head") or self.base_crops.get(
            f"{photo}#bird"
        )
        found = {k: -v if k != "plain ratio" else v for k, v in part.items()}
        if crop and "quality" in crop:
            found["PaQ-2-PiQ"] = -crop["quality"]
        whole = self.whole.get(photo, {}).get("sharpness") or {}
        return found | {"whole photo": whole.get("blur")}


def read_labels(part: str, folder: Path = HERE) -> list[dict]:
    path = folder / f"labels-{part}.csv"
    if not path.exists():
        print(f"no {path.name}: only what needs no labels", file=sys.stderr)
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def asked(labels: list[dict], kind: str) -> list[dict]:
    """The questions about photos: no controls, and no second time."""
    return [
        r for r in labels if (r["kind"], r["repeat"], r["control"]) == (kind, "0", "")
    ]


def both(row: dict, question: str) -> str:
    """What both labellers said, or nothing."""
    first, second = (row[f"{question}_{i}"] for i in (1, 2))
    return first if first == second else ""


def box_of(text: str) -> np.ndarray:
    return np.array(text.split(), float)


def crops_table(files: dict, answered: dict[str, Answers], labels: list[dict]) -> dict:
    """One row for each photo that beaker found a bird in and that has some label."""
    said = {row["photo"]: row for row in asked(labels, "one")}
    first = next(iter(answered.values()))
    rows = []
    for name, file in files.items():
        label = said.get(name)
        if file["source"] not in answers.BIRDS or not (label or file["truth"]):
            continue
        like = box_of(label["box"]) if label else None
        row = {
            k: file[k] for k in ("source", "group", "truth", "iso", "focal", "quality")
        }
        row["photo"] = name
        found = {v: a.bird(name, like) for v, a in answered.items()}
        if not found[next(iter(found))]["found"]:
            continue
        for variant, bird in found.items():
            row |= {f"{key}@{variant}": value for key, value in bird.items()}
        row |= first.others(name)
        if label:
            row["extra"] = label["extra"]
            for i in (1, 2, "person"):
                row[f"said_{i}"] = VERDICTS.get(label.get(f"sharpness_{i}"))
            row["said"] = VERDICTS.get(both(label, "sharpness"))
            for question in ("cause", "grain", "plumage", "elsewhere", "shows"):
                row[question] = both(label, question)
        rows.append(row)
    table = rows_of(rows)
    for name in (
        "said",
        "said_1",
        "said_2",
        "said_person",
        "iso",
        "focal",
        "quality",
    ):
        table.setdefault(name, np.full(len(table["group"]), NAN))
    for name in (
        "cause",
        "grain",
        "plumage",
        "elsewhere",
        "shows",
        "extra",
        "source",
        "truth",
    ):
        table.setdefault(name, np.full(len(table["group"]), ""))
    return table


def bins(values: np.ndarray, *limits):
    """(name, mask) of the ranges between the limits"""
    ends = [-np.inf, *limits, np.inf]
    for low, high in zip(ends, ends[1:]):
        name = f"{low:g} to {high:g}" if np.isfinite([low, high]).all() else ""
        name = name or (f"under {high:g}" if np.isfinite(high) else f"{low:g} and up")
        yield name, (values >= low) & (values < high)


# The questions of the plan ------------------------------------------------------------------------------


def question_1(report, files, answered, labels, truths):
    rows = []
    for label in asked(labels, "two"):
        row = {
            "group": files[label["photo"]]["group"],
            "said": both(label, "sharper"),
            "extra": label["extra"],
        }
        for variant, a in answered.items():
            sides = [
                a.bird(label["photo"], box_of(label["box"])),
                a.bird(label["other"], box_of(label["other_box"])),
            ]
            if not all(side["found"] for side in sides):
                break
            better = np.sign(sides[1]["place"] - sides[0]["place"])
            truth = {"first": 1, "second": -1}.get(row["said"], 0)
            row[f"right@{variant}"] = float((1 + better * truth) / 2)
            row[f"apart@{variant}"] = abs(sides[0]["blur"] - sides[1]["blur"]) > 15
            alone = kept_alone([side["place"] for side in sides], tie_of(variant))
            row[f"decided@{variant}"] = alone != 0
            row[f"lost@{variant}"] = alone * truth < 0
            for kind in ("head", "bird"):
                blur = [side[f"blur of the {kind}"] for side in sides]
                known = None not in blur
                right = (1 + np.sign(blur[1] - blur[0]) * truth) / 2 if known else NAN
                row[f"right by the {kind}@{variant}"] = float(right)
            if variant == next(iter(answered)):
                other = [a.others(label[k]) for k in ("photo", "other")]
                for name in MEASURES:
                    if all(np.isfinite(o.get(name, NAN)) for o in other):
                        right = np.sign(other[1][name] - other[0][name]) * truth
                        row[f"right by {name}"] = float((1 + right) / 2)
                row["heads"] = sum(side["part"] == "head" for side in sides)
                row["pixels"] = min(side["pixels"] for side in sides)
                if row["heads"] == 1:
                    headless = "first" if sides[0]["part"] == "bird" else "second"
                    row["headless is preferred"] = both(label, "keep") == headless
                    row["preferred"] = both(label, "keep") in ("first", "second")
        else:
            rows.append(
                {"heads": 0, "headless is preferred": False, "preferred": False} | row
            )
    pairs = rows_of(rows)
    if rows:
        # Pairs with one head were added, and count only where the table is of those.
        with_added = pick(pairs, np.isin(pairs["said"], ["first", "second"]))
        seen = pick(with_added, with_added["extra"] == "")
        order = {v: Share(f"right@{v}") for v in answered}
        limit = ("least", 0.85)
        report.add("1", "bird pairs in the right order", seen, order, limit)
        for name, heads in (("two heads", [2]), ("one head", [1]), ("no head", [0])):
            part = pick(with_added, np.isin(with_added["heads"], heads))
            report.add("1", "bird pairs in the right order", part, order, limit, name)
        for name, mask in bins(seen["pixels"], 64, 200):
            part = pick(seen, mask & (seen["heads"] == 2))
            report.add(
                "1",
                "bird pairs in the right order",
                part,
                order,
                limit,
                f"head {name} px",
            )
        # What `cull` does with them, ties included
        said = np.isin(pairs["said"], ["first", "second", "same"])
        clear = pick(pairs, said & (pairs["extra"] == ""))
        what = "pairs that cull decides, in the right order"
        among = {v: Share(f"right@{v}", f"decided@{v}") for v in answered}
        report.add("1", what, seen, among, limit)
        lost = {v: Share(f"lost@{v}") for v in answered}
        report.add("1", "the visibly sharper photo is dropped", clear, lost)
        kept = {v: Share(f"decided@{v}") for v in answered}
        report.add("1", "cull keeps only one", clear, kept)
        same = pick(pairs, (pairs["said"] == "same") & (pairs["extra"] == ""))
        apart = {v: Share(f"apart@{v}") for v in answered}
        report.add(
            "1",
            "no difference seen, blur apart by over 15",
            same,
            apart,
            ("most", 0.10),
        )
    order_of_squares(report, answered, truths)
    return pairs


def order_of_squares(report, answered, truths):
    rows = []
    for square in truths:
        if square["sigma"] < 1:
            continue
        row = {k: square[k] for k in ("group", "source", "sigma")}
        # In a flat square, or one where something moved, blur explains little of the difference.
        row["clear"] = square["explained"] >= 0.5
        for variant, a in answered.items():
            blur = [
                (
                    a.squares.get(f"{square['photo']}/{k}", {}).get("sharpness") or {}
                ).get("blur")
                for k in ("sharp", "blurred")
            ]
            if None in blur:
                break
            row[f"right@{variant}"] = float((1 + np.sign(blur[1] - blur[0])) / 2)
        else:
            rows.append(row)
    if rows:
        table = rows_of(rows)
        table, flats = pick(table, table["clear"]), pick(table, ~table["clear"])
        order = {v: Share(f"right@{v}") for v in answered}
        what = "squares in the right order"
        for name, mask, least in (
            ("2 px and up", table["sigma"] >= 2, 0.95),
            ("1 to 2 px", table["sigma"] < 2, 0.80),
        ):
            part = pick(table, mask)
            report.add("1", f"{what}, {name}", part, order, ("least", least))
            flat = pick(
                flats, flats["sigma"] >= 2 if least == 0.95 else flats["sigma"] < 2
            )
            report.add(
                "1", f"{what}, {name}", flat, order, None, "flat or moved, not counted"
            )
            for source, kind in (("dpdd", "focus"), ("realblur", "motion")):
                here = pick(part, part["source"] == source)
                report.add("1", f"{what}, {name}", here, order, ("least", least), kind)


def verdict_shares(report, question, crops, variants, subgroup="all"):
    """The wrong verdicts of question 2. "Too small" is an answer withheld, not a wrong one."""
    crops = pick(crops, np.isfinite(crops["said"]))
    for v in variants:
        said = crops[f"verdict@{v}"]
        crops |= {
            f"given@{v}": np.isfinite(said),
            f"blurred@{v}": said == 2,
            f"sharp@{v}": said == 0,
            f"else@{v}": said > 0,
        }
    sharp, blurred = (pick(crops, crops["said"] == k) for k in (0, 2))
    for what, table, column, most in (
        ("sharp to people, blurred to beaker", sharp, "blurred", 0.05),
        ("sharp to people, not sharp to beaker", sharp, "else", 0.20),
        ("blurred to people, sharp to beaker", blurred, "sharp", 0.10),
    ):
        shares = {v: Share(f"{column}@{v}", f"given@{v}") for v in variants}
        report.add(question, what, table, shares, ("most", most), subgroup)


def with_other_limits(crops, variant, fitted) -> dict:
    """The verdicts of question 2's two alternatives, from the same boxes."""
    if variant == "now":
        name, (a, b, c, d) = "same limits at any size", (0, 1.26, 0, 1.76)
    else:
        name, (a, b, c, d) = "limits that grow with the head", fitted["growing"]
    width, side = crops[f"width@{variant}"], np.sqrt(crops[f"pixels@{variant}"])
    sharp, blurred = np.maximum(a * side, b), np.maximum(c * side, d)
    other = np.where(width <= sharp, 0.0, np.where(width < blurred, 1.0, 2.0))
    crops = crops | {f"verdict@{name}": other}
    if fitted:
        value = crops[fitted["measure"]]
        low, high = fitted["limits"]
        simple = np.where(value <= low, 0.0, np.where(value < high, 1.0, 2.0))
        crops[f"verdict@{fitted['measure']}"] = simple
    withheld = ~np.isfinite(crops[f"verdict@{variant}"])
    for name in list(crops):
        if name.startswith("verdict@"):
            crops[name] = np.where(withheld, NAN, crops[name])
    return crops


def question_2(report, crops, variants, fitted):
    first = variants[0]
    known = np.isfinite(crops["said_1"]) & np.isfinite(crops["said_2"])
    labelled = pick(crops, known & (crops["shows"] != "none"))
    if not len(labelled["group"]):
        return
    with_small, labelled = labelled, pick(labelled, labelled["extra"] == "")
    verdict_shares(report, "2", labelled, variants)
    if np.isfinite(labelled["said_person"]).any():
        by_person = labelled | {"said": labelled["said_person"]}
        verdict_shares(report, "2, by the person", by_person, variants)

    def ours(variant):
        def metric(t):
            given = np.isfinite(t[f"verdict@{variant}"])
            verdict = t[f"verdict@{variant}"][given]
            return np.mean([kappa(verdict, t[f"said_{i}"][given]) for i in (1, 2)])

        return metric

    def theirs(t):
        return kappa(t["said_1"], t["said_2"])

    judged = pick(labelled, np.isfinite(labelled[f"verdict@{first}"]))
    report.add(
        "2",
        "kappa between the labellers − with them",
        judged,
        {"labellers": theirs} | {v: ours(v) for v in variants},
        ("most", 0.15),
        apart=first,
    )
    if len(variants) > 1:
        what = "kappa with the labellers, by variant"
        report.add("2", what, judged, {v: ours(v) for v in variants})
    compared = with_other_limits(labelled, first, fitted)
    names = [n.split("@")[1] for n in compared if n.startswith("verdict@")]
    names = [first] + [n for n in names if n not in variants]
    report.add("2", "kappa with the labellers", compared, {n: ours(n) for n in names})
    verdict_shares(report, "2, alternatives", compared, names)

    withheld = labelled | {
        f"none@{v}": ~np.isfinite(labelled[f"verdict@{v}"]) for v in variants
    }
    report.add("2", "no verdict", withheld, {v: Share(f"none@{v}") for v in variants})
    # More small crops were labelled than chance would give, to answer this alone.
    pixels = with_small[f"pixels@{first}"]
    sizes = {
        name: pick(with_small, mask)
        for name, mask in bins(pixels, 24, 32, 48, 64, 128, 256)
    }
    for name, table in sizes.items():
        limit = ("least", 1e-9) if name == "32 to 48" else None
        report.add(
            "2",
            "kappa between the labellers",
            table,
            {"labellers": theirs},
            limit,
            f"{name} px",
        )
    # Fails if people agree as well on what beaker calls too small.
    small, enough = ((pixels >= a) & (pixels < b) for a, b in ((24, 32), (48, 64)))
    both_sizes = pick(with_small | {"small": small}, small | enough)
    report.add(
        "2",
        "kappa between the labellers, 48 to 64 px − 24 to 32 px",
        both_sizes,
        {
            "48 to 64": lambda t: theirs(pick(t, ~t["small"])),
            "24 to 32": lambda t: theirs(pick(t, t["small"])),
        },
        ("least", 1e-9),
        apart=True,
    )
    pixels = labelled[f"pixels@{first}"]
    for name, mask in (
        *((f"short side {name} px", mask) for name, mask in bins(pixels, 64, 128, 256)),
        ("ISO 1600 and up", labelled["iso"] >= 1600),
        ("200 mm and up", labelled["focal"] >= 200),
        ("JPEG quality under 90", labelled["quality"] < 90),
        *((f"cause: {k}", labelled["cause"] == k) for k in ("focus", "motion")),
        *((f"grain: {k}", labelled["grain"] == k) for k in ("none", "some", "strong")),
        *((f"plumage: {k}", labelled["plumage"] == k) for k in ("plain", "patterned")),
        ("something else is sharper", labelled["elsewhere"] == "yes"),
        ("head", labelled[f"part@{first}"] == "head"),
    ):
        verdict_shares(report, "2", pick(labelled, mask), variants, name)


def sources_of_truth(crops):
    """(name, rows, whether each is blurred) for the AUC of questions 3 and 4"""
    commons = pick(crops, (crops["source"] == "commons") & (crops["truth"] != ""))
    inat = pick(crops, np.isin(crops["truth"], ["blurry", "not said"]))
    labelled = pick(crops, np.isin(crops["said"], [0, 2]) & (crops["shows"] != "none"))
    labelled |= {"positive": labelled["said"] == 2}
    yield "labelled crops", labelled
    # Most of the sharp ones come from Commons and all blurred ones from iNaturalist, so what tells the
    # two sources apart seems to tell sharp from blurred.
    yield "labelled crops of inat", pick(labelled, labelled["source"] == "inat")
    yield "commons", commons | {"positive": commons["truth"] == "not sharp"}
    yield "inat", inat | {"positive": inat["truth"] == "blurry"}


def usable(table: dict, names) -> dict:
    return pick(table, np.all([np.isfinite(table[n]) for n in names], axis=0))


def question_3(report, crops, pairs, variants, fitted):
    first = f"blur@{variants[0]}"
    others = [*MEASURES, "whole photo"]
    for source, table in sources_of_truth(crops):
        blurs = {v: auc_of(f"blur@{v}") for v in variants}
        table = usable(table, [f"blur@{v}" for v in variants])
        report.add("3", f"AUC on {source}", table, blurs)
        compared = [n for n in others if n in table]
        table = usable(table, compared)
        metrics = {variants[0]: auc_of(first)} | {n: auc_of(n) for n in compared}
        best = fitted and fitted["measure"]
        limit = ("least", 0.02) if best and source == "labelled crops" else None
        report.add("3", f"AUC on {source}", table, metrics, limit, "all", best or True)
    if len(pairs["group"]):
        seen = np.isin(pairs["said"], ["first", "second"]) & (pairs["heads"] == 2)
        names = [f"right by {m}" for m in MEASURES if f"right by {m}" in pairs]
        table = usable(pick(pairs, seen & (pairs["extra"] == "")), names)
        metrics = {variants[0]: Share(f"right@{variants[0]}")}
        metrics |= {n.removeprefix("right by "): Share(n) for n in names}
        report.add("3", "bird pairs in the right order, two heads", table, metrics)


def question_4(report, crops, pairs, variants):
    for source, table in sources_of_truth(crops):
        first = variants[0]
        names = [f"blur of the {k}@{first}" for k in ("head", "bird")]
        if not len(table["group"]) or any(n not in table for n in names):
            continue
        table = usable(table, names)
        limit = ("least", 0.02) if source in ("labelled crops", "commons") else None
        metrics = {"head": auc_of(names[0]), "bird": auc_of(names[1])}
        report.add(
            "4", f"AUC on {source}, head or bird", table, metrics, limit, apart=True
        )
    said = (
        pick(pairs, np.isin(pairs.get("said", np.array([])), ["first", "second"]))
        if len(pairs["group"])
        else pairs
    )
    if len(said["group"]):
        names = [f"right by the {k}@{variants[0]}" for k in ("head", "bird")]
        table = usable(said, names)
        metrics = {k: Share(n) for k, n in zip(("head", "bird"), names)}
        report.add("4", "pairs in the right order, by head or bird", table, metrics)
        table = pick(pairs, (pairs["heads"] == 1) & pairs["preferred"])
        share = {variants[0]: Share("headless is preferred")}
        what = "one head: the photo without it is preferred"
        report.add("4", what, table, share, ("most", 0.20))


def headless(report, crops, variants):
    """The verdicts on birds without a head, of which more were labelled than chance would give"""
    first = variants[0]
    alone = pick(crops, (crops[f"part@{first}"] == "bird") & (crops["shows"] != "none"))
    if not len(alone["group"]):
        return
    verdict_shares(report, "4, no head found", alone, variants)
    alone["wrong"] = alone["said"] > 0
    what = "sharp to beaker, not sharp to people"
    for v in variants:  # Those that never say it have no row.
        called = np.isfinite(alone["said"]) & (alone[f"verdict@{v}"] == 0)
        share = {v: Share("wrong")}
        report.add("4, no head found", what, pick(alone, called), share, ("most", 0.20))


def question_5(report, crops, answered, labels):
    variants = list(answered)
    blurs = {v: auc_of(f"blur@{v}") for v in variants}
    # A photo that came between the runs of two programs has the answer of one of them only.
    commons = usable(
        pick(crops, crops["source"] == "commons"), [f"blur@{v}" for v in variants]
    )
    commons["positive"] = commons["truth"] == "not sharp"
    for other in ("noisy", "good, high ISO"):
        part = pick(commons, commons["positive"] | (commons["truth"] == other))
        report.add("5", f'AUC of "not sharp" against "{other}"', part, blurs)
    apart = pick(commons, (commons["iso"] < 800) | (commons["iso"] >= 1600))
    blur = auc_of(f"blur@{variants[0]}")
    metrics = {
        "ISO under 800": lambda t: blur(pick(t, t["iso"] < 800)),
        "ISO 1600 and up": lambda t: blur(pick(t, t["iso"] >= 1600)),
    }
    report.add("5", "AUC on commons", apart, metrics, ("most", 0.10), apart=True)

    group = dict(zip(crops.get("photo", []), crops["group"]))
    for how in answers.WORSE:
        rows = []
        for photo, said in wanted_worse(labels):
            row = {"group": group.get(photo), "said": said}
            for variant, a in answered.items():
                before = main_bird(a.birds.get(photo, {}))
                after = before and main_bird(
                    a.worse.get(f"{photo}#{how}", {}),
                    corners(before["bbox"]) / (2 if how == "half size" else 1),
                )
                verdicts = [
                    VERDICTS.get((bird or {}).get("sharpness", {}).get("verdict"))
                    for bird in (before, after)
                ]
                if None in verdicts or row["group"] is None:
                    break
                row[f"far@{variant}"] = abs(verdicts[1] - verdicts[0]) == 2
                row[f"moved@{variant}"] = verdicts[1] != verdicts[0]
            else:
                rows.append(row)
        if not rows:
            continue
        table = rows_of(rows)
        limit = ("most", 0.10) if how in ("noise 4", "noise 10", "quality 75") else None
        for what, column, bound in (
            ("from sharp to blurred or back", "far", limit),
            ("verdict changes", "moved", None),
        ):
            shares = {v: Share(f"{column}@{v}") for v in variants}
            report.add("5", f"{how}: {what}", table, shares, bound)
            for said in ("sharp", "blurred"):
                part = pick(table, table["said"] == said)
                report.add(
                    "5", f"{how}: {what}", part, shares, bound, f"{said} to people"
                )


def wanted_worse(labels) -> list[tuple[str, str]]:
    """Photos whose bird both labellers call sharp, or both blurred."""
    said = [
        (row["photo"], both(row, "sharpness"))
        for row in asked(labels, "one")
        if not row["extra"]
    ]
    return [(photo, what) for photo, what in said if what in ("sharp", "blurred")]


def question_6(report, files, answered):
    first = next(iter(answered))
    rows = []
    for name, file in files.items():
        if file["source"] not in answers.WHOLE:
            continue
        row = {k: file[k] for k in ("source", "group", "score")}
        for variant, a in answered.items():
            found = a.whole.get(name, {})
            row[variant] = (found.get("sharpness") or {}).get("blur")
            if variant == first:
                row["PaQ-2-PiQ"] = found.get("quality") and -found["quality"]
                laplacian = a.simple.get(name, {}).get("whole", {}).get("laplacian")
                row["laplacian"] = laplacian and -laplacian
        rows.append(row)
    if not rows:
        return
    table = rows_of(rows)
    names = [*answered, "PaQ-2-PiQ", "laplacian"]
    table = usable(table, names)
    for source in answers.WHOLE:
        part = pick(table, table["source"] == source)
        if source == "vizwiz":
            part = pick(part, (part["score"] <= 1) | (part["score"] >= 4))
            part["positive"] = part["score"] >= 4
            what, metrics = (
                "AUC, 4 or 5 votes against 0 or 1",
                {n: auc_of(n) for n in names},
            )
        else:
            what = "rank correlation with the grades"
            metrics = {n: lambda t, n=n: ranking(-t[n], t["score"]) for n in names}
        for other in ("PaQ-2-PiQ", "laplacian"):
            chosen = {n: metrics[n] for n in (*answered, other)}
            report.add("6", what, part, chosen, ("least", 0.02), source, other)


def agreement(report, labels):
    """How far the labellers agree, with each other, with themselves, and with what is known."""
    questions = {
        "one": ("sharpness", "cause", "grain", "plumage", "elsewhere", "shows"),
        "two": ("sharper", "keep"),
    }
    firsts = {row["name"]: row for row in labels if row["repeat"] == "0"}
    for kind, names in questions.items():
        for question in names:
            for title, rows in (
                ("the same answer from both", asked(labels, kind)),
                ("the same answer twice", [r for r in labels if r["repeat"] == "1"]),
            ):
                made = []
                for row in rows:
                    if row["kind"] != kind:
                        continue
                    first = firsts[row["name"].removesuffix("+")]
                    group = {"group": row["photo"]}
                    if row["repeat"] == "0":
                        same = row[f"{question}_1"] == row[f"{question}_2"]
                        made.append(group | {"same": same})
                    for i in (1, 2) if row["repeat"] == "1" else ():
                        same = row[f"{question}_{i}"] == first[f"{question}_{i}"]
                        made.append(group | {"same": same})
                if made:
                    table = rows_of(made)
                    report.add("labels", title, table, {question: Share("same")})
            table = rows_of(
                [
                    {k: r[f"{question}_{i}"] for i, k in ((1, "a"), (2, "b"))}
                    | {"group": r["photo"]}
                    for r in asked(labels, kind)
                ]
            )
            metric = {question: lambda t: plain_kappa(t["a"], t["b"])}
            report.add("labels", "agreement beyond chance (Cohen)", table, metric)
        question, allowed = (
            names[0],
            ("sharp", "soft", "blurred", "first", "second", "same"),
        )
        for i in (1, 2):
            pairs = [
                (r.get(f"{question}_person"), r[f"{question}_{i}"]) for r in labels
            ]
            made = [
                {"a": a, "b": b, "group": r["photo"]}
                for (a, b), r in zip(pairs, labels)
                if r["kind"] == kind and a in allowed and b in allowed
            ]
            if made:
                what = "the person and a judge, beyond chance"
                metric = {
                    f"{question}, judge {i}": lambda t: plain_kappa(t["a"], t["b"])
                }
                report.add("labels", what, rows_of(made), metric, ("least", 0.6))
    made = [
        {"group": r["photo"], "far": {r["sharpness_1"], r["sharpness_2"]}}
        for r in asked(labels, "one")
        if "unsure" not in (r["sharpness_1"], r["sharpness_2"])
    ]
    if made:
        table = rows_of([r | {"far": r["far"] == {"sharp", "blurred"}} for r in made])
        what = "sharp to one, blurred to the other"
        report.add("labels", what, table, {"sharpness": Share("far")})
    known = [row for row in labels if row["control"]]
    for control in sorted({row["control"] for row in known}):
        made = [
            {"group": row["name"], "same": row[question] == row["truth"]}
            for row in known
            if row["control"] == control
            for i in (1, 2)
            for question in (
                f"{'sharpness' if row['kind'] == 'one' else 'sharper'}_{i}",
            )
        ]
        report.add(
            "labels", f"control: {control}", rows_of(made), {"right": Share("same")}
        )


# Steps --------------------------------------------------------------------------------------------------


def everything(folder: Path, part: str, variants: list[str], base: str) -> Report:
    files = {
        r["path"]: r
        for r in answers.photos(folder, part, answers.BIRDS + answers.WHOLE).to_dicts()
    }
    answered = {v: Answers(folder, part, v, base) for v in variants}
    labels = read_labels(part)
    crops = crops_table(files, answered, labels)
    fitted = json.loads(FITTED.read_text()) if FITTED.exists() else None
    report = Report()
    if labels:
        agreement(report, labels)
    pairs = question_1(
        report, files, answered, labels, answers.true_blurs(folder, part)
    )
    question_2(report, crops, variants, fitted)
    more, crops = crops, pick(crops, crops["extra"] == "")
    question_3(report, crops, pairs, variants, fitted)
    question_4(report, crops, pairs, variants)
    headless(report, pick(more, more["extra"] != "small"), variants)
    question_5(report, crops, answered, labels)
    question_6(report, files, answered)
    return report


FITTED = HERE / "fitted.json"


def fit(options):
    """The simple measure that tells the labelled dev crops apart best, and two limits for it."""
    crops = labelled_crops(options.folder, [options.base], options.base)
    crops = pick(crops, np.isfinite(crops["said"]))
    measures = [name for name in MEASURES if name in crops]
    crops = usable(crops, measures)
    told = pick(crops, crops["said"] != 1)
    told["positive"] = told["said"] == 2
    scores = {name: auc_of(name)(told) for name in measures}
    best = max(scores, key=scores.get)
    value, said = crops[best], crops["said"]
    steps = np.unique(np.percentile(value, np.linspace(1, 99, 60)))
    limits = max(
        ((a, b) for a in steps for b in steps if a <= b),
        key=lambda ab: kappa(
            np.where(value <= ab[0], 0, np.where(value < ab[1], 1, 2)), said
        ),
    )
    found = {
        "measure": best,
        "limits": [float(x) for x in limits],
        "AUC on dev": scores,
    }
    known = json.loads(FITTED.read_text()) if FITTED.exists() else {}
    FITTED.write_text(json.dumps(known | found, indent=1) + "\n")
    print(found)


def labelled_crops(folder: Path, variants: list[str], base: str, part="dev") -> dict:
    """The crops that show a bird and that chance drew, with what the variants say"""
    files = {
        r["path"]: r for r in answers.photos(folder, part, answers.BIRDS).to_dicts()
    }
    answered = {v: Answers(folder, part, v, base) for v in variants}
    crops = crops_table(files, answered, read_labels(part))
    return pick(crops, (crops["shows"] != "none") & (crops["extra"] == ""))


def check(options):
    """regions.py must give the program's numbers, and place_in_cull its order."""
    folder, apart, verdicts = options.folder, [], 0
    (program,) = options.variant
    change = answers.parse(answers.UNCHANGED) if program == "now" else {}
    runs = folder / "runs" / program / options.part
    places = {}
    for row in read_lines(runs / "detect.jsonl"):
        birds = [bird.get("sharpness") for bird in row.get("birds") or []]
        places[row["photo"]] = min(map(place_in_cull, [None, *birds]))
        bird = main_bird(row)
        if not bird or "sharpness" not in bird:
            continue
        gray = answers.grey(answers.read_photo(folder / row["photo"]))
        with answers.changed(change):
            again = answers.judge_again(row, gray, change.get("box", "middle"))
        ours, theirs = again["birds"][0]["sharpness"], bird["sharpness"]
        apart.append(abs(ours["blur"] - theirs["blur"]))
        verdicts += ours["verdict"] != theirs["verdict"]
    apart = np.array(apart)
    print(
        f"{len(apart)} birds: blur differs by {np.median(apart):.4f} in the median, by up to "
        f"{apart.max():.3f}, by over 0.5 in {np.sum(apart > 0.5)}; {verdicts} other verdicts"
    )
    pairs = [row["photos"] for row in read_lines(runs / "cull.jsonl")]
    if pairs:
        kept = [min(row, key=lambda name: row[name]["rank"]) for row in pairs]
        same = [places[k] == min(places[n] for n in row) for k, row in zip(kept, pairs)]
        print(f"{len(pairs)} pairs: cull keeps the photo expected here in {sum(same)}")


CONSTANTS = {
    "DENOISE": "0 0.5 2",
    "REBLUR": "1 4",
    "SHARED": "0 0.01 0.04",
    "WORST": "0",
    "BLOCK": "4 16",
    "FLATTEST": "0.05 0.2",
    "NOISY": "9 0.015 0.06",
    "EVEN": "9 0.175 0.7",
    "SMALLEST": "16 64",
    "BLACK": "-1 10",
    "BLOWN_OUT": "256 245",
    "SHARP": "0/0.6 0/2.4",
    "BLURRED": "0/0.95 0/3.8",
    "MIDDLE": "1 0.3 0.8",
    "TIE": "5 10",
}


def constants(options):
    """What each constant is good for, on dev only: the difference to beaker as it is."""
    changes = [
        f"{name}={value}"
        for name, values in CONSTANTS.items()
        for value in values.split()
    ]
    runs = options.folder / "runs"
    new = [
        change
        for change in changes
        if not (runs / change / "dev/squares.jsonl").exists()
    ]
    if new:
        answers.answer_changes(options.folder, "dev", new, options.base)
    first = options.variant[0]
    report = everything(options.folder, "dev", [first, *changes], options.base)
    moved = [
        r for r in report.rows if r["subgroup"] == "all" and "−" in r.get("variant", "")
    ]
    report.rows = [r for r in moved if r["variant"].split("− ")[1] in changes]
    report.print()
    report.save(HERE / "results/constants.csv")


def git(*command) -> str:
    done = subprocess.run(
        ["git", "-C", HERE, *command], capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


def summary(rows: list[dict]) -> str:
    """The outcome of one question in a line, worst first."""
    order = {"fails": 0, "not shown": 1, "passes": 2}
    rows = [r for r in rows if r.get("outcome") in order and r["subgroup"] == "all"]
    rows.sort(key=lambda r: order[r["outcome"]])
    return "; ".join(
        f"{r['outcome']}: {r['what']} {r['value']:.3f} ({r['low']:.3f} to {r['high']:.3f}, "
        f"limit {r['limit']})"
        for r in rows
    )


def write_down(report: Report, options, commit: str):
    with (HERE / "OPENED.md").open("a") as f:
        for question in dict.fromkeys(row["question"] for row in report.rows):
            rows = [
                row
                for row in report.rows
                if row["question"] == question
                and row.get("variant") not in options.variants[1:]
            ]
            result = summary(rows) or "no limit; see results/"
            f.write(
                f"| {datetime.date.today()} | {options.part} | {question} | {commit} "
                f"({', '.join(options.variants)}) | {result.replace('|', '/')} |\n"
            )


def print_report(options):
    if options.part != "dev":
        if not options.open:
            raise SystemExit(
                f"{options.part} is sealed. --open shows it, and OPENED.md will say so."
            )
        if git("status", "--porcelain", "--untracked-files=no"):
            raise SystemExit("commit first, so that OPENED.md can say what was tested")
        if (
            f"| {options.part} |" in (HERE / "OPENED.md").read_text()
            and not options.once_more
        ):
            raise SystemExit(
                f"{options.part} was opened before. --once-more adds another entry."
            )
    report = everything(options.folder, options.part, options.variants, options.base)
    if options.part != "dev":
        write_down(report, options, git("rev-parse", "--short", "HEAD"))
    name = options.name or options.part
    report.save(HERE / f"results/{name}.csv")
    report.print()


def run(options):
    labels = read_labels(options.part) if options.worse else []
    worse = [photo for photo, _ in wanted_worse(labels)]
    changes = [v for v in options.variant if answers.parse(v) is not None]
    for variant in options.variant:
        if variant in changes:
            continue
        if options.beaker is None:
            raise SystemExit(f"{variant} is a program: say where with --beaker")
        asked = options.folder, options.part, variant, options.beaker, worse
        answers.answer(*asked, options.steps)
        version = subprocess.run(
            [options.beaker, "version"], capture_output=True, text=True, check=True
        )
        about = {
            "program": hashlib.md5(options.beaker.read_bytes()).hexdigest(),
            "worktree": git("rev-parse", "HEAD"),
            "version": version.stdout.splitlines(),
        }
        out = options.folder / "runs" / variant / options.part
        (out / "run.json").write_text(json.dumps(about, indent=1) + "\n")
    if changes:
        answers.answer_changes(options.folder, options.part, changes, options.base)
    for variant in options.variant:
        out = options.folder / "runs" / variant / options.part
        counts = {p.name: len(read_lines(p)) for p in sorted(out.glob("*.jsonl"))}
        print(variant, options.part, counts)


def main():
    arguments = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    arguments.add_argument(
        "step", choices=["run", "check", "fit", "constants", "report"]
    )
    arguments.add_argument("folder", type=Path)
    arguments.add_argument(
        "--part", required=True, choices=["dev", "test1", "test2", "test3"]
    )
    arguments.add_argument("--variant", nargs="+", default=["now"], help="to run")
    arguments.add_argument("--variants", nargs="+", default=["now"], help="to report")
    arguments.add_argument(
        "--beaker", type=Path, help="the program that the variant is"
    )
    arguments.add_argument(
        "--base", default="now", help="the program that found the boxes"
    )
    arguments.add_argument("--worse", action="store_true")
    arguments.add_argument(
        "--steps", nargs="+", choices=answers.STEPS, default=answers.STEPS
    )
    arguments.add_argument("--name", help="of the file in results/, if not the part's")
    arguments.add_argument("--open", action="store_true", help="open a sealed part")
    arguments.add_argument("--once-more", action="store_true", help="look again")
    options = arguments.parse_args()
    if options.step in ("fit", "constants") and options.part != "dev":
        raise SystemExit(f"{options.step} is for dev only")
    if options.step == "check" and options.part != "dev":
        if f"| {options.part} |" not in (HERE / "OPENED.md").read_text():
            raise SystemExit(f"{options.part} is sealed")
    steps = {"run": run, "check": check, "fit": fit, "constants": constants}
    steps.get(options.step, print_report)(options)


if __name__ == "__main__":
    main()
