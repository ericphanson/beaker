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

EVAL is the folder that holds sharpness/ and cull/, as for ../cull/rules.py. ANSWERS is a folder with
words-first.csv and words-second.csv, the answers about the two sets.
"""

import argparse
import collections
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
import polars as pl

import answers
import label
import score
from score import NAN, Report, Weighted, box_of, pick, regions

HERE = Path(__file__).resolve().parent
CULL = HERE.parent / "cull/labels"
RUN = "words"
OPENED = "dev", "test1", "test2"  # and with them ../cull/labels/labels-dev.csv
TEST = "test3"  # and with it ../cull/labels/labels-test.csv
SAID = score.VERDICTS  # "sharp" is 0, "soft" 1 and "blurred" 2
WORDS = ("sharp", "blurred")

# A word is given by the detail of a head: the root of its size, divided by the width of its edges. What was chosen on
# the validation photos, committed before the test.
SHARP, BLURRED = regions.DETAIL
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
            {
                k: row[k]
                for k in ("photo", "like", "group", "source", "weight", "labels")
            }
            | {k: head[k] for k in ("size", "width", "blur")}
            | {"detail": head["size"] ** 0.5 / head["width"]}
            | {"first": first, "second": second, "agreed": first == second}
        )
    return score.rows_of(table)


def unseen(top: Path) -> list[str]:
    """The photos of test3 that no judge has seen: those of ../cull are left out, and of two alike one is taken"""
    with (CULL / "labels-test.csv").open(newline="") as f:
        seen = {row["photo"] for row in csv.DictReader(f)}
    found = {}
    for name, file in groups().items():
        if file["split"] == TEST and file["source"] in answers.BIRDS:
            found.setdefault(file["pair"] or name, []).append(name)
    first = [
        min(names, key=lambda name: label.number("words", name))
        for names in found.values()
    ]
    return [name for name in first if name not in seen and (top / name).exists()]


def run(options):
    """Asks the program about the photos of a part, those of the test without a word about what it says"""
    top = options.eval
    if options.part == "validation":
        photos = [row["photo"] for part in OPENED for row in of_sharpness(part)]
        photos += [row["photo"] for row in of_cull(top, "dev")]
    else:
        photos = [row["photo"] for row in of_cull(top, "test")] + unseen(top)
    to = stored(top, options.part)
    to.parent.mkdir(parents=True, exist_ok=True)
    left = answers.todo(dict.fromkeys(photos), to)
    answers.ask(options.beaker, "detect", {name: top / name for name in left}, to)
    print(f"{to}: {len(read(to))} photos")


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


# ── The test ─────────────────────────────────────────────────

ASKED = {0: 80, 2: 80, 1: 45}  # new heads for each word and for silence
EACH = 2  # heads of one photographer at most
KNOWN = 8  # validation heads for each word of the earlier judges, to compare the new one with them
PASSES = ("first", "second")


def candidates(top: Path) -> dict:
    """The heads of the photos of test3 that nobody has labeled, in the order in which they are taken"""
    files, said = groups(), read(stored(top, TEST))
    rows = [
        {"photo": name, "like": answers.corners(bird["bbox"])}
        | {k: files[name][k] for k in ("group", "source")}
        | {"weight": 1.0, "said": ["soft", "soft"], "labels": "new"}
        for name in sorted(unseen(top), key=lambda name: label.number("take", name))
        if (bird := answers.main_bird(said[name]))
    ]
    return table_of(rows, said)


def sample(top: Path) -> dict:
    """Those that the judge gets. `weight` is how many heads with the same word each stands for."""
    table = candidates(top)
    word, taken, chosen = words(table), collections.Counter(), []
    weight = np.ones(len(word))
    for k, most in ASKED.items():
        mine = []
        for i in np.flatnonzero(word == k):
            if len(mine) < most and taken[table["group"][i]] < EACH:
                taken[table["group"][i]] += 1
                mine.append(i)
        weight[mine] = (word == k).sum() / max(len(mine), 1)
        chosen += mine
    return pick(table | {"weight": weight}, np.array(chosen))


def known(top: Path) -> dict:
    table = validation(top)
    order = np.array([label.number("known", name) for name in table["photo"]])
    is_mine = (table["labels"] == "words") & table["agreed"]
    chosen = [
        i
        for k in SAID.values()
        for i in sorted(
            np.flatnonzero(is_mine & (table["first"] == k)), key=order.__getitem__
        )[:KNOWN]
    ]
    return pick(table, np.array(chosen))


def key_of(top: Path, k: int) -> Path:
    return top / "sharpness/labels/keys" / f"{RUN}-{k + 1}.csv"


def sheets(options):
    """Two sets with the same heads, in another order and mirrored the second time"""
    top = options.eval
    if key_of(top, 0).exists():
        raise SystemExit("the sheets exist, and the judge may have seen them")
    items = []
    for part, table, control in (
        (TEST, sample(top), ""),
        ("validation", known(top), "known"),
    ):
        said = read(stored(top, part))
        for name, like in zip(table["photo"], table["like"]):
            bird = answers.main_bird(said[name], like)
            item = {"kind": "one", "photo": name, "control": control}
            item["pictures"] = lambda name=name, bird=bird: [
                label.shown(top, name, bird, "head")
            ]
            size = max(item["pictures"]()[0][0].shape[:2])
            items.append(item | {"width": 1 + (size > label.PICTURE)})
    for k, name in enumerate(PASSES):
        order = sorted(items, key=lambda item: label.number(name, item["photo"]))
        about = {"swapped": False, "repeat": k, "mirror": True}
        out = top / "sharpness/labels/sheets" / f"{label.NAMES[TEST]}-{k + 1}"
        made = label.arrange([item | about for item in order])
        label.write(made, out, key_of(top, k), [], 1)
        digest = hashlib.sha256(key_of(top, k).read_bytes()).hexdigest()
        print(f"{key_of(top, k)}: SHA-256 {digest}")


def answered(top: Path, folder: Path) -> dict[str, list[dict]]:
    """Both answers about each photo"""
    found = collections.defaultdict(list)
    for k, name in enumerate(PASSES):
        with (folder / f"words-{name}.csv").open(newline="") as f:
            said = {(row["sheet"], row["item"]): row for row in csv.DictReader(f)}
        with key_of(top, k).open(newline="") as f:
            for row in csv.DictReader(f):
                answer = said.pop((row["sheet"], row["item"]))
                if answer["sharpness"] not in label.QUESTIONS["one"]["sharpness"]:
                    raise SystemExit(f"{name}: {answer}")
                found[row["photo"]].append(answer)
        if said:
            raise SystemExit(f"{name}: answers about nothing: {list(said)}")
    return found


def with_answers(table: dict, found: dict[str, list[dict]]) -> dict:
    """The table with the words of the judge, without heads that they cannot see or judge"""
    said = [found[name] for name in table["photo"]]
    first, second = (
        np.array([SAID.get(both[k]["sharpness"], NAN) for both in said])
        for k in range(2)
    )
    is_seen = np.array([any(one["shows"] != "none" for one in both) for both in said])
    table = table | {"first": first, "second": second, "agreed": first == second}
    return pick(table, is_seen & ~np.isnan(first + second))


def together(*tables: dict) -> dict:
    return {k: np.concatenate([table[k] for table in tables]) for k in tables[0]}


def outcome(report: Report, word: str) -> str:
    """What the plan calls it"""
    what = f"{word}: both judges say so, where they agree"
    row = next(r for r in report.rows if (r["what"], r["subgroup"]) == (what, "all"))
    if "value" not in row:
        return "undecided"
    if row["value"] < 0.9:
        return "fails"
    return "passes" if row["value"] >= RIGHT and row["low"] >= 0.85 else "undecided"


def report(options):
    if not options.open:
        raise SystemExit(f"{TEST} is sealed for this question. --open shows it.")
    top = options.eval
    found = answered(top, options.answers)
    old = table_of(of_cull(top, "test"), read(stored(top, TEST)))
    new = with_answers(sample(top), found)
    tables = {
        "both": together(old, new)
        | {"weight": np.ones(len(old["photo"]) + len(new["photo"]))},
        "old": old,
        "new": new,
    }
    told = Report()
    for question, table in tables.items():
        table |= {"new": words(table), "0.7": words_before(table)}
        for group, among in GROUPS.items():
            shares(told, question, pick(table, among(table)), ("new", "0.7"), group)
    told.print()
    told.save(HERE / f"results/words-{TEST}.csv")
    for word in WORDS:
        print(f"{word}: {outcome(told, word)}")
    print("\nThe judge, first and second time:")
    print(crossed(new["first"], new["second"]))
    earlier = known(top)
    judge = with_answers(earlier, found)
    print("\nThe earlier judges and this one, on the same validation heads:")
    truth = dict(zip(earlier["photo"], earlier["first"]))
    truth = np.array([truth[name] for name in judge["photo"]])
    print(crossed(np.tile(truth, 2), np.concatenate([judge["first"], judge["second"]])))


def crossed(one: np.ndarray, other: np.ndarray) -> str:
    lines = [f"{'':>8}" + "".join(f"{name:>9}" for name in SAID)]
    for name, k in SAID.items():
        counts = [int(((one == k) & (other == m)).sum()) for m in SAID.values()]
        lines.append(f"{name:>8}" + "".join(f"{n:>9}" for n in counts))
    return "\n".join(lines)


def main():
    arguments = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    steps = {"run": run, "choose": choose, "sheets": sheets, "report": report}
    arguments.add_argument("step", choices=list(steps))
    arguments.add_argument("eval", type=Path)
    arguments.add_argument("answers", type=Path, nargs="?")
    arguments.add_argument("--open", action="store_true")
    arguments.add_argument("--part", choices=["validation", TEST], default="validation")
    arguments.add_argument("--beaker", type=Path)
    options = arguments.parse_args()
    steps[options.step](options)


if __name__ == "__main__":
    sys.exit(main())
