# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "opencv-python-headless", "polars", "scipy"]
# ///
"""The second round: the merged program on test2. PLAN.md, "Second round", says why it is done so.

    uv run second.py choose FOLDER              # what dev and test1 say, for the plan
    uv run second.py sheets FOLDER              # two sets for the judges
    uv run second.py sheets FOLDER --part dev   # the same from dev, to look at
    uv run second.py expect FOLDER              # how wide the intervals will be; `sheets` says so too
    uv run label.py read FOLDER --part test2 labels/test2-A labels/test2-B
    uv run second.py report FOLDER --open       # once
    uv run second.py after FOLDER               # what that changes, for RESULTS.md; it decides nothing
    uv run second.py check FOLDER               # that the program now does what test2 decided

All need `score.py run FOLDER --part PART --variant merged --beaker PROGRAM --steps detect simple` on dev,
test1 and test2, and `report` the steps cull and squares too. `sheets` handles test2 unseen and prints only
how much there is of what. A judge's folder has ash.csv and yew.csv, the answers about the two sets. `after`
also needs what the first round ran. `check` needs `--variant sized --steps detect cull` on test2, run with the
program that came out of the report.
"""

import argparse
import collections
import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize

import answers
import label
import score
from score import Weighted, both, box_of, kappa, pick, regions

HERE = Path(__file__).parent
PROGRAM, CHANGED = "merged", "sized"
# The rules for the words. An edge is sharp up to 1.2 px and blurred from 1.9 px, either as it is, or as
# wide as it would be in a head of the usual size: a head twice as large may have edges 2^¼ as wide. That
# loosens the limits for larger heads and tightens them for smaller ones, or only the former counts.
NOW, SIZED, LARGE = "now", "by size", "by size in large heads"
RULES = (SIZED, LARGE, NOW)
POWER, USUAL = 1 / 4, 200  # px, the root of width times height of the head's box
# The orders of two shots: the narrower edge, the same by size, or the most edges side by side in a head
DETAIL = "size / width"
ORDERS = (DETAIL, NOW, SIZED)
OTHER_SIZE = 1.25  # times as large

# Of test1, these photos of Commons were there when it was opened. The others came later, unseen.
OPENED = {
    f"test1/commons/{n}.jpg" for n in ("0a1773a0da64", "4bc565811c22", "d637a1df63aa")
}
SETS = {"test2": ("ash", "yew"), "dev": ("box", "bay")}
SHEETS = 130  # at most, for one set
# Variance of the Laplacian in the head's box, which has nothing to do with beaker. On dev and test1 these
# limits make thirds of the heads of iNaturalist.
SMOOTH, CRISP = 75, 250
# Large heads in which the rules differ, from photos that are not in the sample. They are drawn for
# question 2 alone, since most large heads that differ would be sharp ones of Commons without them.
MORE = "words differ, more large heads"
# At least so many of the strata that are not asked about in full. What room is left goes to them in turn.
SOME = {"crisp": 150, "between": 50, "smooth": 60, "small": 40, "headless": 40}
SINGLE_CONTROLS = {"made sharp": 12, "made blurred": 12}
LARGE_CONTROLS = {"blurred at full size": 6}


# Answers and labels -----------------------------------------------------------------------------------


def by_size(width, size, power=POWER, usual=USUAL):
    return width * (usual / size) ** power


def word(width) -> np.ndarray:
    (_, sharp), (_, blurred) = regions.SHARP, regions.BLURRED
    return np.where(width <= sharp, 0.0, np.where(width < blurred, 1.0, 2.0))


def everything_about(folder: Path, asked: list[dict]) -> tuple[dict, dict]:
    """The files of the parts that the questions are about, and the program's answers"""
    files, given = {}, {}
    for part in dict.fromkeys(row["photo"].split("/")[0] for row in asked):
        for row in answers.photos(folder, part, answers.BIRDS).to_dicts():
            files[row["path"]] = row
        given[part] = score.Answers(folder, part, PROGRAM, PROGRAM)
    return files, given


def reason(sharpness: dict) -> str:
    """Why a bird gets no word, or nothing"""
    if sharpness["part"] != "head":
        return "headless"
    return "small" if sharpness["pixels"] < regions.SMALLEST else ""


def heads_table(folder: Path, labels: list[dict]) -> dict:
    """A row for each single crop that shows a bird. Of the first round without the small heads and birds
    without a head that were added, since their number is not weighted."""
    asked = [row for row in score.asked(labels, "one") if not row["extra"]]
    files, given = everything_about(folder, asked)
    rows = []
    for row in asked:
        bird = given[row["photo"].split("/")[0]].bird(row["photo"], box_of(row["box"]))
        if not bird["found"] or both(row, "shows") == "none":
            continue
        why = reason(bird)
        said = [score.VERDICTS.get(row[f"sharpness_{i}"]) for i in (1, 2)]
        rows.append(
            {k: files[row["photo"]][k] for k in ("group", "source")}
            | {k: bird[k] for k in ("verdict", "width", "size", "pixels")}
            | {
                "weight": float(row.get("weight") or 1),
                "more": row.get("stratum") == MORE,
                "why": why,
                "word": why == "",
                "said_1": said[0],
                "said_2": said[1],
                "said": said[0] if said[0] == said[1] else None,
            }
        )
    table = score.rows_of(rows)
    width, size, given = table["width"], table["size"], table["word"]
    for rule, seen in (
        (NOW, width),
        (SIZED, by_size(width, size)),
        (LARGE, by_size(width, np.maximum(size, USUAL))),
    ):
        table[f"word@{rule}"] = np.where(given, word(seen), np.nan)
    if (table[f"word@{NOW}"][given] != table["verdict"][given]).any():
        raise SystemExit("the limits in this script are not those of the program")
    return table


def places(first: dict, second: dict) -> dict[str, tuple[float, float]]:
    """The place that each of the ORDERS gives two shots, less is better. All put a head before a bird
    without one; two of those go by blur."""
    if any(side["part"] != "head" for side in (first, second)):
        return dict.fromkeys(ORDERS, (first["place"], second["place"]))
    return {
        DETAIL: tuple(side["width"] / side["size"] for side in (first, second)),
        NOW: (first["place"], second["place"]),
        SIZED: tuple(by_size(side["width"], side["size"]) for side in (first, second)),
    }


def pairs_table(folder: Path, labels: list[dict]) -> dict:
    """A row for each pair, with whether each order puts first what the judges do"""
    asked = [row for row in score.asked(labels, "two") if not row["extra"]]
    files, given = everything_about(folder, asked)
    kept = {}
    for part in given:
        for row in answers.read_lines(folder / "runs" / PROGRAM / part / "cull.jsonl"):
            kept |= {name: photo["rank"] == 1 for name, photo in row["photos"].items()}
    rows, compared = [], 0
    for row in asked:
        names, boxes = (row["photo"], row["other"]), (row["box"], row["other_box"])
        a = given[names[0].split("/")[0]]
        sides = [a.bird(name, box_of(box)) for name, box in zip(names, boxes)]
        if not all(side["found"] for side in sides):
            continue
        place = places(*sides)
        if names[0] in kept and place[NOW][0] != place[NOW][1]:
            compared += 1
            if kept[names[0]] != (place[NOW][0] < place[NOW][1]):
                raise SystemExit(f"cull keeps another photo than this script: {names}")
        heads = sum(side["part"] == "head" for side in sides)
        about = {
            "group": files[names[0]]["group"],
            "weight": float(row.get("weight") or 1),
            "heads": heads,
            "blur apart": abs(sides[0]["blur"] - sides[1]["blur"]),
            "times": max(ratio := sides[0]["size"] / sides[1]["size"], 1 / ratio),
            "detail apart": max(ratio := place[DETAIL][0] / place[DETAIL][1], 1 / ratio)
            if heads == 2
            else np.nan,
            "differ": len({np.sign(b - a) for a, b in place.values()}) > 1,
        }
        for question in ("sharper", "keep"):
            said = both(row, question)
            truth = {"first": 1, "second": -1}.get(said, 0)
            about[f"{question}: seen"] = truth != 0
            about[f"{question}: same"] = said == "same"
            for order, (first, second) in place.items():
                right = (1 + np.sign(second - first) * truth) / 2
                about[f"{question}@{order}"] = float(right)
        rows.append(about)
    print(f"{len(rows)} pairs, of which {compared} were compared with what cull keeps")
    return score.rows_of(rows)


def joined(*tables: dict) -> dict:
    return {name: np.concatenate([t[name] for t in tables]) for name in tables[0]}


# Metrics ------------------------------------------------------------------------------------------------


def with_judges(name: str):
    """Kappa of the words with each judge, averaged"""

    def metric(t):
        words = t[f"word@{name}"]
        return np.mean([kappa(words, t[f"said_{i}"], t["weight"]) for i in (1, 2)])

    return metric


def between_judges(t):
    return kappa(t["said_1"], t["said_2"], t["weight"])


def exponent(t) -> float:
    """The power of the size by which an edge may be wider. Ordered logistic regression of what the judges
    say on the logarithms of width and size."""
    x = np.log(np.stack([np.minimum(t["width"], 100), t["size"] / USUAL], 1))
    x, said = np.tile(x, (2, 1)), np.concatenate([t["said_1"], t["said_2"]]).astype(int)

    def loss(p):  # and its gradient
        ends = np.array([p[2], p[2] + np.exp(p[3])]) - (x @ p[:2])[:, None]
        below = 1 / (1 + np.exp(-np.clip(ends, -30, 30)))
        likely = np.stack([below[:, 0], below[:, 1] - below[:, 0], 1 - below[:, 1]], 1)
        likely = likely[np.arange(len(said)), said] + 1e-12
        slope = below * (1 - below) / likely[:, None]
        slope *= np.array([[1, 0], [-1, 1], [0, -1]])[said]
        along = np.array([slope.sum(1).mean(), slope[:, 1].mean() * np.exp(p[3])])
        across = -(slope.sum(1) @ x) / len(said)
        return -np.log(likely).mean(), -np.concatenate([across, along])

    found = minimize(loss, [5, -1, 0, 1], method="BFGS", jac=True).x
    return -found[1] / found[0]


ERRORS = (
    ("sharp to both, not sharp to beaker", 0, lambda said: said > 0, 0.20),
    ("sharp to both, blurred to beaker", 0, lambda said: said == 2, 0.05),
    ("blurred to both, sharp to beaker", 2, lambda said: said == 0, 0.10),
)


def errors(report, question, table, names, subgroup):
    """Shares of wrong words among the heads that have one"""
    for what, said, wrong, most in ERRORS:
        rows = pick(table, (table["said"] == said) & table["word"])
        rows |= {f"wrong@{n}": wrong(rows[f"word@{n}"]) for n in names}
        shares = {n: Weighted(f"wrong@{n}") for n in names}
        report.add(question, what, rows, shares, ("most", most), subgroup)


def judged(table: dict) -> dict:
    """Heads with a word from beaker and from both judges"""
    known = np.isfinite(table["said_1"]) & np.isfinite(table["said_2"])
    return pick(table, known & table["word"])


LARGE_HEADS, SMALL_HEADS = f"heads of {USUAL} px and up", f"heads under {USUAL} px"
GROUPS = {
    "all": lambda t: t["size"] > 0,
    LARGE_HEADS: lambda t: t["size"] >= USUAL,
    f"{LARGE_HEADS}, inat": lambda t: (t["size"] >= USUAL) & (t["source"] == "inat"),
    f"heads of {2 * USUAL} px and up": lambda t: t["size"] >= 2 * USUAL,
    SMALL_HEADS: lambda t: t["size"] < USUAL,
    "inat": lambda t: t["source"] == "inat",
    "commons": lambda t: t["source"] == "commons",
}


# The questions ------------------------------------------------------------------------------------------


def question_1(report, table, scope):
    """What the words are worth"""
    question, table = f"1, {scope}", pick(table, ~table["more"])
    for name, group in GROUPS.items():
        errors(report, question, pick(table, group(table)), [NOW], name)
    report.add(
        question,
        "kappa between the judges − with them",
        judged(table),
        {"judges": between_judges, NOW: with_judges(NOW)},
        ("most", 0.15),
        apart=NOW,
    )
    agreed = pick(table, np.isfinite(table["said"]))
    for name, number in score.VERDICTS.items():
        people = pick(agreed, agreed["said"] == number)
        people |= {"no word": ~people["word"]}
        people |= {why: people["why"] == why for why in ("small", "headless")}
        for column in ("no word", "small", "headless"):
            what = f"{name} to both: {column}"
            report.add(question, what, people, {NOW: Weighted(column)})
        called = pick(agreed, agreed[f"word@{NOW}"] == number)
        called["right"] = called["said"] == number
        what = f"called {name}, and {name} to both"
        report.add(question, what, called, {NOW: Weighted("right")})


TWO_HEADS = "pairs with two heads"
NEARER, GAIN = "words nearer to the judges, where the two differ", f"{SIZED} − {NOW}"
GAINS = {GAIN: lambda t: float(t["gain"] @ t["weight"] / t["weight"].sum())}


def with_gain(given: dict) -> dict:
    """The heads in which SIZED and NOW differ, and by how much SIZED is nearer to the judges. Where two
    rules give the same word, the judges cannot tell them apart. LARGE differs from NOW in the same large
    heads."""
    rows = pick(given, given[f"word@{SIZED}"] != given[f"word@{NOW}"])
    far = {
        n: sum(abs(rows[f"word@{n}"] - rows[f"said_{i}"]) for i in (1, 2)) / 2
        for n in (NOW, SIZED)
    }
    return rows | {"gain": far[NOW] - far[SIZED]}


def question_2(report, table, scope):
    """Limits that take the size of the head into account, against those of now"""
    question, given = f"2, {scope}", judged(table)
    rows = with_gain(given)
    kappas = {n: with_judges(n) for n in RULES}
    for name, group in GROUPS.items():
        # What was added counts only among large heads, where all are drawn in which the rules differ.
        some = pick(rows, group(rows) & (~rows["more"] | (LARGE_HEADS in name)))
        report.add(question, NEARER, some, GAINS, ("least", 1e-9), name)
        drawn = pick(given, group(given) & ~given["more"])
        report.add(question, "kappa with the judges", drawn, kappas, None, name)
        some = pick(table, group(table) & ~table["more"])
        errors(report, question, some, RULES, name)


def found(report, question, what, variant, subgroup="all") -> dict:
    """One row of the report. What it lacks, for want of cases, is NaN, so that no condition holds."""
    wanted = question, what, variant, subgroup
    names = "question", "what", "variant", "subgroup"
    rows = [r for r in report.rows if tuple(r.get(n) for n in names) == wanted]
    return rows[0] if rows else dict.fromkeys(("value", "low", "high"), np.nan)


def decision_2(report, scope) -> dict[str, dict[str, bool]]:
    """The conditions of the plan under which the size counts from now on, in large and in small heads"""
    not_sharp, _, still_sharp = (what for what, *_ in ERRORS)

    def number(name, what, subgroup, variant=GAIN):
        return found(report, f"2, {scope}", what, variant, subgroup)[name]

    clearly = "words clearly nearer to the judges"
    inat, blurred = f"{LARGE_HEADS}, inat", (still_sharp, LARGE_HEADS, SIZED)
    return {
        LARGE_HEADS: {
            clearly: number("low", NEARER, LARGE_HEADS) > 0,
            "nearer in inat alone": number("value", NEARER, inat) > 0,
            "at most 10% of the blurred are sharp": number("value", *blurred) <= 0.1,
        },
        SMALL_HEADS: {
            clearly: number("low", NEARER, SMALL_HEADS) > 0,
            "not clearly more of the sharp are called soft": number(
                "low", not_sharp, SMALL_HEADS
            )
            <= 0,
        },
    }


def decision_3(report, scope) -> str:
    """What the evaluation of series is told"""
    keep, sharper = (
        found(report, f"3, {scope}", f"{asked}: {TWO_HEADS}", f"{DETAIL} − {NOW}")
        for asked in ("keep", "sharper")
    )
    if keep["low"] > 0:
        if sharper["high"] < 0:
            return f"{DETAIL} chooses the larger bird, not the sharper one"
        return f"the evidence is for {DETAIL}"
    if keep["high"] < 0:
        return "the order by width is better"
    return f"{DETAIL} is not shown to be better"


def question_3(report, pairs, scope):
    """By what to order two shots"""
    question = f"3, {scope}"
    seen = pick(pairs, pairs["sharper: seen"])
    now = {NOW: Weighted(f"sharper@{NOW}")}
    report.add(question, "sharper: all pairs", seen, now, ("least", 0.85))
    two = pick(pairs, pairs["heads"] == 2)
    for asked in ("sharper", "keep"):
        rows = pick(two, two[f"{asked}: seen"])
        orders = {name: Weighted(f"{asked}@{name}") for name in ORDERS}
        what = f"{asked}: {TWO_HEADS}"
        report.add(question, what, rows, orders)
        for name, mask in (
            ("heads of different size", rows["times"] > OTHER_SIZE),
            ("heads of the same size", rows["times"] <= OTHER_SIZE),
            ("the orders differ", rows["differ"]),
        ):
            report.add(question, what, pick(rows, mask), orders, None, name)


def question_4(report, pairs, scope):
    """Below which difference the order is a coin toss"""
    question, two = f"4, {scope}", pick(pairs, pairs["heads"] == 2)
    differences = {
        "blur": (NOW, two["blur apart"], (2.5, 5, 10, 20)),
        "times as large": (NOW, two["times"], (1.1, 1.25, 1.5, 2)),
        "times the detail": (DETAIL, two["detail apart"], (1.1, 1.25, 1.5, 2)),
    }
    for name, (order, apart, limits) in differences.items():
        for between, mask in score.bins(apart, *limits):
            rows = pick(two, mask)
            subgroup = f"{name}: {between}"
            for asked in ("sharper", "keep"):
                some = pick(rows, rows[f"{asked}: seen"])
                share = {order: Weighted(f"{asked}@{order}")}
                report.add(question, f"{asked}: right", some, share, None, subgroup)
            same = {"judges": Weighted("sharper: same")}
            report.add(question, "no difference to both", rows, same, None, subgroup)


def print_report(options):
    folder = options.folder
    if not options.open:
        raise SystemExit("test2 is sealed. --open shows it, and OPENED.md will say so.")
    if score.git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("commit first, so that OPENED.md can say what was tested")
    if "| test2 |" in (HERE / "OPENED.md").read_text() and not options.once_more:
        raise SystemExit("test2 was opened before. --once-more adds another entry.")
    labels, first = score.read_labels("test2"), score.read_labels("test1")
    if not labels:
        raise SystemExit("no labels")
    report = score.Report()
    score.agreement(report, labels)
    heads, old = heads_table(folder, labels), heads_table(folder, first)
    pairs = pairs_table(folder, labels)
    known = [pairs_table(folder, score.read_labels(part)) for part in ("dev", "test1")]
    question_1(report, heads, "unseen photos")
    question_1(report, joined(heads, old), "with test1")
    question_2(report, heads, "unseen photos")
    question_3(report, pairs, "unseen photos")
    question_4(report, pairs, "unseen photos")
    question_4(report, joined(pairs, *known), "with dev and test1")
    given = {PROGRAM: score.Answers(folder, "test2", PROGRAM, PROGRAM)}
    score.order_of_squares(report, given, answers.true_blurs(folder, "test2"))
    about = SimpleNamespace(part="test2", variants=[NOW, SIZED, LARGE, DETAIL])
    score.write_down(report, about, score.git("rev-parse", "--short", "HEAD"))
    report.save(HERE / "results/test2.csv")
    report.print()
    print_decision(report, "unseen photos")


def print_decision(report, scope):
    met = decision_2(report, scope)
    print("\n| Does the size count? | | |\n|---|---|---|")
    for heads, conditions in met.items():
        for what, yes in conditions.items():
            print(f"| {heads} | {what} | {'yes' if yes else 'no'} |")
    large, small = (all(conditions.values()) for conditions in met.values())
    print(f"\nWords: {(SIZED if small else LARGE) if large else NOW}")
    print(f"Order: {decision_3(report, scope)}")


def worded(bird: dict, rule: str) -> float | None:
    """The word for a bird of score.about, None if it gets none"""
    if bird["verdict"] is None:
        return None
    size = max(bird["size"], USUAL) if rule == LARGE else USUAL
    return float(word(by_size(bird["width"], size)))


def apart_from_first_round(report, folder, parts):
    """Questions 2 and 3 once more, on fewer photos. The unseen photos of test1 are partly by people whose
    other photos the judges saw in the first round, which the protocol does not allow."""
    group = {
        row["path"]: row["group"]
        for part in parts
        for row in answers.photos(folder, part, answers.BIRDS).to_dicts()
    }
    first = [row for part in ("dev", "test1") for row in parts[part]]
    known = {group[row["photo"]] for row in first if not row["control"]}
    for scope, wanted in (
        ("photographers new to the judges", lambda name: group[name] not in known),
        ("test2's own photos", lambda name: name.startswith("test2/")),
    ):
        asked = [r for r in parts["test2"] if not r["control"] and wanted(r["photo"])]
        rows = with_gain(judged(heads_table(folder, asked)))
        for name in (LARGE_HEADS, f"{LARGE_HEADS}, inat"):
            some = pick(rows, GROUPS[name](rows))
            report.add(f"2, {scope}", NEARER, some, GAINS, None, name)
        question_3(report, pairs_table(folder, asked), scope)


def after(options):
    """The program as it is now against the one that was tested"""
    folder, report = options.folder, score.Report()
    parts = {part: score.read_labels(part) for part in ("dev", "test1", "test2")}
    rules = LARGE, NOW
    tables = {part: heads_table(folder, labels) for part, labels in parts.items()}
    tables["test2 and test1"] = joined(tables["test2"], tables["test1"])
    for part, table in tables.items():
        table = pick(table, ~table["more"])
        for name in ("all", LARGE_HEADS, SMALL_HEADS):
            some = pick(table, GROUPS[name](table))
            errors(report, part, some, rules, name)
            kappas = {rule: with_judges(rule) for rule in rules}
            report.add(part, "kappa with the judges", judged(some), kappas, None, name)
        both_ways = {"judges": between_judges, LARGE: with_judges(LARGE)}
        report.add(
            part, "kappa between the judges − with them", judged(table), both_ways
        )
        for name, number in score.VERDICTS.items():
            for said, other in score.VERDICTS.items():
                called = pick(table, table[f"word@{LARGE}"] == number)
                called = pick(called, np.isfinite(called["said"]))
                called["said so"] = called["said"] == other
                what = f"called {name}: {said} to both"
                report.add(part, what, called, {LARGE: Weighted("said so")})
    apart_from_first_round(report, folder, parts)
    # Photos made worse, as the programs of the first round saw them. The measure is the same.
    for part, program in (("dev", "final"), ("test1", "repaired")):
        seen = score.Answers(folder, part, program, "now")
        for how in answers.WORSE:
            rows = []
            for photo, _ in score.wanted_worse(parts[part]):
                first = answers.main_bird(seen.birds.get(photo, {}))
                if not first:
                    continue
                box = answers.corners(first["bbox"]) / (2 if how == "half size" else 1)
                birds = (
                    first,
                    answers.main_bird(seen.worse.get(f"{photo}#{how}", {}), box),
                )
                birds = [score.about(bird) for bird in birds]
                if not all(bird["found"] for bird in birds):
                    continue
                row = {"group": photo}
                for rule in rules:
                    one, two = (worded(bird, rule) for bird in birds)
                    if None in (one, two):
                        break
                    row |= {
                        f"far@{rule}": abs(one - two) == 2,
                        f"moved@{rule}": one != two,
                    }
                else:
                    rows.append(row)
            for what, column in (
                ("from sharp to blurred or back", "far"),
                ("another word", "moved"),
            ):
                shares = {rule: score.Share(f"{column}@{rule}") for rule in rules}
                report.add(part, f"{how}: {what}", score.rows_of(rows), shares)
    report.save(HERE / "results/after-test2.csv")
    report.print()
    print()
    gains = with_gain(judged(tables["test2"]))
    for name in (LARGE_HEADS, SMALL_HEADS):
        gain = pick(gains, GROUPS[name](gains))["gain"]
        print(
            f"test2, {name}: {SIZED} is nearer in {sum(gain > 0)} of {len(gain)} where the two differ, "
            f"farther in {sum(gain < 0)}"
        )
    # `detect` and `cull` call the bird with the narrowest edges the sharpest of a photo.
    print()
    for part in parts:
        several, blur, words = 0, 0, 0
        for row in answers.read_lines(
            folder / "runs" / PROGRAM / part / "detect.jsonl"
        ):
            birds = [score.about(bird) for bird in row.get("birds") or []]
            birds = [b for b in birds if b["found"] and b["part"] == "head"]
            if len(birds) < 2:
                continue
            several += 1
            first = min(birds, key=lambda b: b["width"])
            least = min(birds, key=lambda b: by_size(b["width"], max(b["size"], USUAL)))
            blur += first is not least
            words += worded(first, LARGE) != worded(least, LARGE)
        print(
            f"{part}: {several} photos with several heads; in {blur} another one has the least blur, in "
            f"{words} with another word"
        )


def check(options):
    """CHANGED must see what PROGRAM saw, call it by the words of LARGE, and keep the same photos."""
    before, after = (
        {
            name: {row[key]: row for row in answers.read_lines(runs / f"{name}.jsonl")}
            for name, key in (("detect", "photo"), ("cull", "pair"))
        }
        for runs in (options.folder / "runs" / p / "test2" for p in (PROGRAM, CHANGED))
    )
    if not after["detect"] or before["detect"].keys() != after["detect"].keys():
        raise SystemExit(f"{CHANGED} was not run on the same photos")
    birds, other, wrong, unlike = 0, 0, [], []
    for photo, row in after["detect"].items():
        seen = (r.get("birds") or [] for r in (before["detect"][photo], row))
        for old, new in zip(*seen, strict=True):
            old, new = score.about(old), score.about(new)
            birds += 1
            if not np.isclose(old["width"], new["width"], rtol=1e-3):
                unlike.append(photo)
            expected = old["verdict"]
            if expected is not None:
                expected = word(by_size(new["width"], max(new["size"], USUAL)))
            other += expected != old["verdict"]
            if new["verdict"] != expected:
                wrong.append(photo)
    print(
        f"{birds} birds, {len(unlike)} of them measured otherwise than before: {unlike}"
    )
    print(
        f"another word than before: {other}; not the word expected: {len(wrong)} {wrong}"
    )
    kept = [
        {
            pair: {n: p["rank"] for n, p in row["photos"].items()}
            for pair, row in of.items()
        }
        for of in (before["cull"], after["cull"])
    ]
    moved = sum(kept[1].get(pair) != ranks for pair, ranks in kept[0].items())
    print(f"{len(kept[0])} pairs; cull keeps another photo in {moved}")


# The numbers behind the plan -----------------------------------------------------------------------------


def choose(options):
    """What the labels of dev and test1 say about the exponent, and then the questions of the plan"""
    labels = [score.read_labels(part) for part in ("dev", "test1")]
    heads = joined(*(heads_table(options.folder, rows) for rows in labels))
    pairs = joined(*(pairs_table(options.folder, rows) for rows in labels))
    report, scope = score.Report(), "dev and test1"
    given = judged(heads)
    agreed = pick(given, np.isfinite(given["said"]))
    powers = {f"{p:.2f}": p for p in (0, 1 / 4, 1 / 2, 3 / 4, 1)}
    for source, name in ((answers.BIRDS, "all"), (("inat",), "inat")):
        rows = pick(agreed, np.isin(agreed["source"], source))
        for what, first in (
            ("sharp", rows["said"] == 0),
            ("blurred", rows["said"] < 2),
        ):

            def area(p):
                def metric(t):
                    width = by_size(t["width"], t["size"], p)
                    return score.auc(width[~t["first"]], width[t["first"]])

                return metric

            table = rows | {"first": first}
            metrics = {power: area(p) for power, p in powers.items()}
            what = f"AUC of width / size^x, {what} against the rest"
            report.add("size", what, table, metrics, None, name)
        some = pick(given, np.isin(given["source"], source))
        report.add("size", "the best x", some, {"fitted": exponent}, None, name)
    for usual in (100, 150, 200, 250, 300):
        rows = given | {
            "word@tried": word(by_size(given["width"], given["size"], usual=usual))
        }
        tried = {f"usual size {usual} px": with_judges("tried")}
        report.add("size", "kappa with the judges", rows, tried)
    question_1(report, heads, scope)
    question_2(report, heads, scope)
    question_3(report, pairs, scope)
    question_4(report, pairs, scope)
    report.save(HERE / "results/before-test2.csv")
    report.print()
    print_decision(report, scope)


# Sheets ---------------------------------------------------------------------------------------------------


def crops_of(folder: Path, part: str) -> label.Crops:
    """The birds that the program found in one part, with the `texture` of each"""
    crops = label.Crops(folder, part, PROGRAM)
    rows = answers.read_lines(folder / "runs" / PROGRAM / part / "simple.jsonl")
    crops.texture = {r["photo"]: r["part"]["laplacian"] for r in rows if "part" in r}
    return crops


def side_of(crops, name: str) -> dict:
    return score.about(crops.birds[name])


def stratum(crops, name: str) -> str:
    """Of a single bird"""
    bird, texture = side_of(crops, name), crops.texture[name]
    if why := reason(bird):
        return why
    if word(bird["width"]) != word(by_size(bird["width"], bird["size"])):
        return "words differ"
    return "smooth" if texture < SMOOTH else "crisp" if texture >= CRISP else "between"


class Sample:
    """What the judges are asked of one part. With test2 go the photos of test1 that came after it was
    opened, and its pairs that nobody was asked about."""

    def __init__(self, folder: Path, part: str):
        self.main = crops_of(folder, part)
        self.before = [crops_of(folder, p) for p in ("dev", "test1")]
        self.late = [self.before[1]] if part == "test2" else []

    def singles(self) -> dict[str, list[dict]]:
        """By stratum: the largest bird of each photo that belongs to no pair, and of one photo of each
        pair. Then, of the other photos, the large heads in which the rules differ."""
        chosen = [
            (self.main, n) for n in self.main.birds if self.main.files[n]["truth"]
        ]
        others = []
        for crops in self.late:
            late = [n for n in crops.birds if "/commons/" in n and n not in OPENED]
            chosen += [(crops, name) for name in late]
            others += [(crops, name) for paths in self.unasked(crops) for name in paths]
        for paths in by_pair(self.main).values():
            one, *rest = sorted(paths, key=lambda path: label.number("which", path))
            chosen.append((self.main, one))
            others += [(self.main, name) for name in rest]
        kinds = "words differ", MORE, "crisp", "between", "smooth", "small", "headless"
        strata = {kind: [] for kind in kinds}
        for crops, name in in_order("second", chosen):
            strata[stratum(crops, name)].append(crops.one(name))
        for crops, name in in_order("second", others):
            large = side_of(crops, name)["size"] >= USUAL
            if large and stratum(crops, name) == "words differ":
                strata[MORE].append(crops.one(name))
        return strata

    def unasked(self, crops) -> list[list[str]]:
        """The pairs that nobody was asked about in the first round"""
        known = {
            frozenset((row["photo"], row["other"]))
            for row in score.read_labels("test1")
            if row["kind"] == "two"
        }
        pairs = [paths for paths in by_pair(crops).values() if len(paths) == 2]
        return [paths for paths in pairs if frozenset(paths) not in known]

    def pairs(self) -> dict[str, list[dict]]:
        """By stratum. With several birds in a photo it is not clear which two to compare."""
        kinds = "orders differ", "different size", "same size", "no two heads"
        strata = {kind: [] for kind in kinds}
        found = [
            (crops, *paths)
            for crops in (self.main, *self.late)
            for paths in self.unasked(crops)
            if all(len(crops.rows.get(p, {}).get("birds", [])) == 1 for p in paths)
        ]
        for crops, *paths in in_order("pair", found):
            sides = [side_of(crops, path) for path in paths]
            ratio = sides[0]["size"] / sides[1]["size"]
            if any(side["part"] != "head" for side in sides):
                kind = "no two heads"
            elif len({np.sign(b - a) for a, b in places(*sides).values()}) > 1:
                kind = "orders differ"
            else:
                other = max(ratio, 1 / ratio) > OTHER_SIZE
                kind = "different size" if other else "same size"
            strata[kind].append(crops.two(*paths))
        return strata

    def large(self) -> list[tuple]:
        """Heads that both judges of the first round called sharp, for the controls, the largest last"""
        found = []
        for crops in self.before:
            for row in score.asked(score.read_labels(crops.part), "one"):
                name = row["photo"]
                said = both(row, "sharpness"), both(row, "shows")
                if said != ("sharp", "head") or name not in crops.birds:
                    continue
                if not reason(bird := side_of(crops, name)) and bird["pixels"] >= 108:
                    found.append((crops, name))
        return sorted(found, key=lambda x: side_of(*x)["size"])


def in_order(why: str, photos: list[tuple]) -> list[tuple]:
    """In the order of a hash of their names, those in which the program found no bird left out"""
    seen = [of for of in photos if all(name in of[0].birds for name in of[1:])]
    return sorted(seen, key=lambda of: label.number(why, *of[1:]))


def by_pair(crops) -> dict[str, list[str]]:
    found = collections.defaultdict(list)
    for name in crops.order(crops.files, "side"):
        if pair := crops.files[name]["pair"]:
            found[pair].append(name)
    return found


def filled(strata: dict, controls: list[dict], least: dict) -> list[dict]:
    """As many items as SHEETS hold: all of each stratum but those named in `least`, of which there are at
    least so many, and then what there is room for, in the order of `least`. Each item also stands for
    those of its stratum that were not taken."""
    must = [i for name, of in strata.items() for i in of[: least.get(name)]]
    rest = [(name, i) for name in least for i in strata[name][least[name] :]]
    made, count = label.fitting([i for _, i in rest], [*must, *controls], SHEETS)
    if not made:
        raise SystemExit(
            f"{len(must)} items and the controls need over {SHEETS} sheets"
        )
    added = collections.Counter(name for name, _ in rest[:count])
    taken = []
    for name, of in strata.items():
        some = of[: least[name] + added[name]] if name in least else of
        weight = len(of) / max(len(some), 1)
        about = {"stratum": name, "weight": weight, "mirror": True}
        taken += [item | about for item in some]
        print(f"  {name}: {len(some)} of {len(of)}")
    return taken


def sheets(options):
    folder, part = options.folder, options.part
    sample, out = Sample(folder, part), folder / "labels/sheets"
    key = key_of(options)
    singles, pairs = (out / name for name in SETS[part])
    pool, big = sample.large(), sum(LARGE_CONTROLS.values())
    large, pool = (
        pool[-big:],
        sorted(pool[:-big], key=lambda x: label.number("c", x[1])),
    )

    controls = sample.main.controls(pool, SINGLE_CONTROLS)
    pool = pool[: -len(controls)]
    print("single heads")
    heads = filled(sample.singles(), controls, SOME)
    made = label.arrange(label.prepared([*heads, *controls]))
    rows = label.write(made, singles, key, [], 1, ("stratum", "weight"))
    apart(rows, "one")

    controls = sample.main.controls(pool, label.PAIRS)
    controls += sample.main.controls(large, LARGE_CONTROLS)
    print("pairs")
    least = {"same size": 0, "no two heads": 0}
    asked = filled(sample.pairs(), controls, least)
    made = label.arrange(label.prepared([*asked, *controls]))
    rows = label.write(made, pairs, key, rows, 1, ("stratum", "weight"))
    apart(rows, "two")
    expect(options)


def key_of(options) -> Path:
    name = options.part if options.part == "test2" else f"{options.part}-2"
    return options.folder / "labels/keys" / f"{name}.csv"


def expect(options):
    """How much the intervals will tell, if the judges say of each stratum what they said of it in the
    first round. From the key, with numbers only."""
    folder, sample = options.folder, Sample(options.folder, options.part)
    with key_of(options).open(newline="") as f:
        key = [r for r in csv.DictReader(f) if r["stratum"] and r["repeat"] == "0"]
    heads, pairs = ([r for r in key if r["kind"] == kind] for kind in ("one", "two"))
    parts = {crops.part: crops for crops in (sample.main, *sample.late)}

    def size(name):
        return side_of(parts[name.split("/")[0]], name)["size"]

    said, seen = collections.defaultdict(list), collections.defaultdict(list)
    tables = []
    for crops in sample.before:
        labels = score.read_labels(crops.part)
        for row in score.asked(labels, "one"):
            if not row["extra"] and row["photo"] in crops.birds:
                source = row["photo"].split("/")[1]
                kind = stratum(crops, row["photo"])
                said[source, kind].append(both(row, "sharpness"))
        table = pairs_table(folder, labels)
        for differ, *known in zip(
            table["differ"], table["sharper: seen"], table["keep: seen"]
        ):
            seen[bool(differ)].append(known)
        tables.append(heads_table(folder, labels))
    gains = with_gain(judged(joined(*tables)))
    for name, large in ((LARGE_HEADS, True), (SMALL_HEADS, False)):
        rows = [r for r in heads if r["stratum"] in ("words differ", MORE)]
        rows = [r for r in rows if (size(r["photo"]) >= USUAL) == large]
        inat = sum("/inat/" in r["photo"] for r in rows)
        spread = gains["gain"][(gains["size"] >= USUAL) == large].std()
        print(
            f"{name}: the rules differ in {len(rows)}, {inat} of them of inat; the gain gets "
            f"±{1.96 * spread / len(rows) ** 0.5:.2f}"
        )
    heads = [r for r in heads if r["stratum"] not in ("small", "headless", MORE)]
    weight = np.array([float(r["weight"]) for r in heads])
    for name, share, old in (("sharp", 0.25, 33), ("blurred", 0.05, 44)):
        chance = [
            np.mean(
                [s == name for s in said[r["photo"].split("/")[1], r["stratum"]]] or [0]
            )
            for r in heads
        ]
        many = (chance @ weight) ** 2 / (chance @ weight**2)
        for what, count in (("alone", many), ("with test1", many + old)):
            low, high = score.exact_95(share, round(count))
            print(
                f"{name} to both, {what}: as good as {count:.0f}; {share:.0%} gets {low:.0%} to {high:.0%}"
            )
    two = [r for r in pairs if r["stratum"] != "no two heads"]
    ratio = [size(r["photo"]) / size(r["other"]) for r in two]
    other = sum(max(x, 1 / x) > OTHER_SIZE for x in ratio)
    print(f"{len(two)} pairs with two heads, {other} of different size")
    for i, name in enumerate(("sharper", "keep")):
        counts = [
            sum(
                np.mean([s[i] for s in seen[differ]])
                for r in pairs
                if (r["stratum"] == "orders differ") == differ
            )
            for differ in (True, False)
        ]
        low, high = score.exact_95(0.7, round(counts[0]))
        print(
            f"{name}: about {sum(counts):.0f} pairs with an answer from both, {counts[0]:.0f} of them where "
            f"the orders differ; there 70% gets {low:.0%} to {high:.0%}"
        )


def apart(rows: list[dict], kind: str):
    """How many sheets lie between the two times that a thing is asked"""
    place = {r["name"]: int(r["sheet"][-3:]) for r in rows if r["kind"] == kind}
    found = [abs(place[n] - place[n[:-1]]) for n in place if n.endswith("+")]
    print(
        f"{len(found)} asked twice, {min(found)} to {max(found)} of {max(place.values())} sheets apart"
    )


def main():
    arguments = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    arguments.add_argument(
        "step", choices=["choose", "sheets", "expect", "report", "after", "check"]
    )
    arguments.add_argument("folder", type=Path)
    arguments.add_argument("--part", choices=list(SETS), default="test2")
    arguments.add_argument("--open", action="store_true", help="open test2")
    arguments.add_argument("--once-more", action="store_true", help="look again")
    options = arguments.parse_args()
    steps = {
        "choose": choose,
        "sheets": sheets,
        "expect": expect,
        "report": print_report,
        "after": after,
        "check": check,
    }
    steps[options.step](options)


if __name__ == "__main__":
    sys.exit(main())
