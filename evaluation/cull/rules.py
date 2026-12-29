# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "opencv-python-headless", "polars", "scipy"]
# ///
"""Question 1 of PLAN.md: which shots does `cull` throw out because the bird is not sharp?

    alias rules="uv run --with-requirements rules.py python -I rules.py"
    rules run EVAL --part shoots-dev --beaker FILE   keeps the program's answers about the shoots; of the
                                                     test also `--part shoots-test` and `--part test3`
    rules known EVAL                                 how the measures order the author's photos
    rules opinion EVAL                               the measures beside the words of ../sharpness
    rules report EVAL                                the rules on dev, and what follows by the plan
    rules limits EVAL                                what each round limit of the chosen rule does on dev
    rules own EVAL --own FOLDER                      which rule the author's own shots choose
    rules check EVAL --beaker FILE                   that `cull` throws out on dev what this script does; with
                                                     `--part test` on the test, where it only says how many differ;
                                                     with `--lines` from stored lines, which takes seconds
    rules report EVAL --part test --open             the frozen limit on the test
    rules left EVAL --beaker FILE --before FILE      what `cull` leaves of whole shoots, now and with the program
                                                     from before the test, and what the judges say about it
    rules scaled EVAL --beaker FILE                  what the limit does with copies of 1,024 px of the photos that
                                                     the judges saw; made after the test, decides nothing

Since the test the program orders by s/e and rejects nothing unless asked, so `check` and `left` pass the limit.

EVAL is the folder that holds sharpness/ and cull/, each with its photos and runs. The answers about the
photos of ../sharpness are those of its second round, `runs/merged` there. FOLDER is not published: it holds
own-answers.txt, a line `<photo> keep|unsure|delete` for each shot, and detect.jsonl, the program's answers.
"""

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from itertools import combinations, permutations
from pathlib import Path

import cv2
import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sharpness"))
import answers  # noqa: E402
import score as sharpness  # noqa: E402
import second  # noqa: E402
from score import NAN, Report, Weighted, both, pick, resample  # noqa: E402

# The first three were opened by ../sharpness.
DEV = "dev", "test1", "test2", "shoots-dev"
TEST = "test3", "shoots-test"  # sealed, see OPENED.md
SHOOTS = HERE / "shoots.parquet"
PROGRAM = "merged"
# So many of the shots of a run have to show a bird, or the run is about something else.
WITH_BIRDS = 0.5

# What the rules compare with a limit, for a head of `size` px (root of width times height of its box)
# whose edges are `width` px wide. More is better. "word" is no limit but beaker's own word.
MEASURES = {
    "1/e": lambda head: 1 / head["width"],
    "s/e": lambda head: head["size"] / head["width"],
    "√s/e": lambda head: head["size"] ** 0.5 / head["width"],
}
WORD = "blurred"
SAID = {"delete": 0, "unsure": 1, "keep": 2}
MOST_LOST = 0.05  # of the shots that both judges keep, by the estimate; twice that by its interval
LEAST_CAUGHT = 0.25  # of the shots that both delete, by the estimate; and by the start of its interval
SURELY_CAUGHT = 0.10
STEPS = {"1/e": 0.05, "s/e": 10, "√s/e": 0.5}  # limits are round numbers
LARGE = 200  # px, from which a head is large
SMALL = (
    1024  # px, the longer side of the copies that `scaled` makes, as those of Flickr
)
# What dev gave. For s/e the plan gave 160, but 150 is easier to remember, loses no more good shots and catches
# one dud in a hundred less.
FROM_DEV = {"1/e": 0.65, "s/e": 150, "√s/e": 11.5}
MOST_KEPT_LOST = 1  # shots that the author keeps, and a rule may still throw out
AHEAD = 0.05  # by so much another rule has to be better than s/e to take its place
# What the test decides about, committed before it is opened. Dev alone chose s/e, the author's own shots
# chose √s/e: see `own`.
RULE = "√s/e"
LIMIT = FROM_DEV[RULE]


# ── Photos and what beaker says about them ───────────────────


def photos(top: Path, parts=DEV) -> list[dict]:
    """The photos of birds that are here, with the program's answer. Of the shoots, the runs with birds."""
    found = []
    for part in parts:
        if part.startswith("shoots"):
            found += shoots(top, part)
            continue
        said = read(top / "sharpness/runs" / PROGRAM / part / "detect.jsonl")
        table = answers.photos(top / "sharpness", part, answers.BIRDS)
        for file in table.to_dicts():
            found.append(
                {k: file[k] for k in ("source", "truth")}
                | {"photo": f"sharpness/{file['path']}", "part": part}
                | {"group": f"{file['source']} {file['group']}", "alike": file["pair"]}
                | {"row": said[file["path"]]}
            )
    return found


def read(path: Path) -> dict[str, dict]:
    return {row["photo"]: row for row in answers.read_lines(path)}


def listed(part: str) -> pl.DataFrame:
    table = pl.read_parquet(SHOOTS).filter(part=part)
    where = pl.format("photos/{}/{}/{}.jpg", "part", "run", "id")
    return table.with_columns(path=where)


def shoots(top: Path, part: str) -> list[dict]:
    said, runs = read(top / "cull/runs" / PROGRAM / part / "detect.jsonl"), {}
    for file in listed(part).to_dicts():
        runs.setdefault(file["run"], []).append(
            {"photo": f"cull/{file['path']}", "part": part, "source": "flickr"}
            | {"truth": None, "group": f"flickr {file['who']}", "alike": file["run"]}
            | {"row": said[file["path"]]}
        )

    def has_birds(run):
        return np.mean([bool(p["row"].get("birds")) for p in run]) >= WITH_BIRDS

    return [photo for run in runs.values() if has_birds(run) for photo in run]


def judged(row: dict) -> dict:
    """What each rule goes by: the best head of the photo by that rule. `kind` is "head", "bird" if
    beaker sees birds but no head, or "none"; `at` is the bird that `cull` judges today; `same` whether
    all rules judge that one."""
    birds = [(b, sharpness.about(b)) for b in row.get("birds") or []]
    birds = [(b, about) for b, about in birds if about["found"]]
    empty = dict.fromkeys(MEASURES, NAN) | {WORD: False, "same": True, "at": None}
    empty |= {"size": NAN, "width": NAN}
    if not birds:
        return empty | {"kind": "none"}
    heads = [(b, about) for b, about in birds if about["part"] == "head"]
    if not heads:
        at, _ = min(birds, key=lambda b: b[1]["width"])
        return empty | {"kind": "bird", "at": at}
    at, about = min(heads, key=lambda b: b[1]["width"])
    best = {name: max(heads, key=lambda b: by(b[1])) for name, by in MEASURES.items()}
    return (
        {name: MEASURES[name](head) for name, (_, head) in best.items()}
        | {"kind": "head", "at": at, "size": about["size"], "width": about["width"]}
        | {WORD: second.worded(about, second.LARGE) == sharpness.VERDICTS["blurred"]}
        | {"same": all(bird is at for bird, _ in best.values())}
    )


def run(options):
    part, top = options.part, options.eval / "cull"
    if part.startswith("shoots"):
        paths = listed(part)["path"]
    else:
        top = options.eval / "sharpness"
        paths = answers.photos(top, part, answers.BIRDS)["path"]
    files = {p: top / p for p in paths}
    to = top / "runs" / PROGRAM / part / "detect.jsonl"
    to.parent.mkdir(parents=True, exist_ok=True)
    left = {name: files[name] for name in answers.todo(files, to)}
    answers.ask(options.beaker, "detect", left, to)
    print(f"{to}: {len(read(to))} photos")


# ── Metrics ──────────────────────────────────────────────────


def table_of(labels: list[dict], about: dict[str, dict]) -> dict:
    """A row for each photo that the judges were asked about; `about`: photo → what `photos` says"""
    rows = []
    for label in sharpness.asked(labels, "one"):
        photo, said = about[label["photo"]], both(label, "verdict")
        found = judged(photo["row"])
        rows.append(
            {k: photo[k] for k in ("group", "source", "truth", "part")}
            | {k: v for k, v in found.items() if k not in ("at", "same")}
            | {"photo": label["photo"], "stratum": label["stratum"]}
            | {"weight": float(label["weight"]), "said": said}
            | {f"said_{i}": SAID.get(label[f"verdict_{i}"]) for i in (1, 2)}
            | {"kept": said == "keep", "dud": said == "delete"}
        )
    return sharpness.rows_of(rows)


def thrown(table: dict, rule: str, limit: float | None = None) -> np.ndarray:
    """Which photos a rule throws out: heads below the limit. What has no head has no number, and stays."""
    if rule == WORD:
        return table[WORD]
    with np.errstate(invalid="ignore"):
        return table[rule] < limit


def share(mask: np.ndarray, among: np.ndarray, weight: np.ndarray) -> float:
    total = weight[among].sum()
    return float(weight[mask & among].sum() / total) if total else NAN


def caught_at(table: dict, rule: str, lost: np.ndarray) -> np.ndarray:
    """The most duds that a limit throws out while it loses at most the shares `lost` of the kept"""
    kept, dud, weight = table["kept"], table["dud"], table["weight"]
    value = np.where(np.isfinite(table[rule]), table[rule], np.inf)
    if not (weight[kept].sum() and weight[dud].sum()):
        return np.full(len(lost), NAN)
    good = np.argsort(value[kept])
    gone = np.cumsum(weight[kept][good]) / weight[kept].sum()
    # The limit that loses the first k kept shots lies just below the value of the next one.
    ends = np.append(value[kept][good], np.inf)
    ends = np.minimum(ends[np.searchsorted(gone, lost + 1e-9, "right")], 1e300)
    order = np.argsort(value[dud])
    below = np.append(0, np.cumsum(weight[dud][order]) / weight[dud].sum())
    return below[np.searchsorted(value[dud][order], ends, "left")]


GRID = np.linspace(0, 2 * MOST_LOST, 21)


def area(rule: str):
    """Duds thrown out, averaged over the limits that lose between none and a tenth of the kept shots"""
    return lambda table: float(np.mean(caught_at(table, rule, GRID)))


def at_most(rule: str, lost: float = MOST_LOST):
    return lambda table: float(caught_at(table, rule, np.array([lost]))[0])


def by_person(table: dict) -> dict:
    """The same table, in which each photographer weighs the same"""
    weight = np.empty(len(table["group"]))
    for name in ("kept", "dud"):
        some = table[name]
        for who in np.unique(table["group"][some]):
            mine = some & (table["group"] == who)
            weight[mine] = table["weight"][mine] / table["weight"][mine].sum()
    weight[~(table["kept"] | table["dud"])] = 0
    return table | {"weight": weight}


GROUPS = {
    "all": lambda t: np.full(len(t["group"]), True),
    f"heads under {LARGE} px": lambda t: t["size"] < LARGE,
    f"heads from {LARGE} px": lambda t: t["size"] >= LARGE,
    "inat": lambda t: t["source"] == "inat",
    "commons": lambda t: t["source"] == "commons",
    "flickr, whole shoots": lambda t: t["source"] == "flickr",
    "called blurry by the photographer": lambda t: t["truth"] == "blurry",
}


def named(rule: str, limit: float | None) -> str:
    return f"{rule} < {limit:g}" if limit else rule


def of_rules(report: Report, table: dict, limits: list[tuple[str, float | None]]):
    """What each rule throws out with its limit, for each group"""
    for what, among, bound in (
        ("kept by both judges, thrown out", "kept", ("most", 2 * MOST_LOST)),
        ("deleted by both, thrown out", "dud", None),
        ("neither, thrown out", "between", None),
    ):
        for how, rows in (("photos", table), ("photographers", by_person(table))):
            if how == "photographers" and among == "between":
                continue
            rows = rows | {"between": ~(rows["kept"] | rows["dud"])}
            rows |= {named(*rule): thrown(rows, *rule) for rule in limits}
            for name, group in GROUPS.items():
                some = pick(rows, group(rows) & rows[among])
                shares = {named(*rule): Weighted(named(*rule)) for rule in limits}
                report.add(f"1, over {how}", what, some, shares, bound, name)


def compare(report: Report, table: dict):
    """The rules at the same share of kept shots lost"""
    for how, rows in (("photos", table), ("photographers", by_person(table))):
        for name, group in GROUPS.items():
            some = pick(rows, group(rows))
            ways = {"averaged up to 10% lost": area, "at 5% lost": at_most}
            for what, metric in ways.items():
                metrics = {rule: metric(rule) for rule in MEASURES}
                title = f"duds thrown out, {what}"
                report.add(f"2, over {how}", title, some, metrics, None, name)


def limit_on(table: dict, rule: str, lost: float = 0.03) -> float:
    """The largest round limit that loses at most this share of the kept shots. Dev allows less than the
    test does, because a limit made to fit does worse on new photos."""
    step, best = STEPS[rule], 0.0
    for k in range(1, 1000):
        out = thrown(table, rule, k * step)
        if share(out, table["kept"], table["weight"]) > lost:
            break
        best = k * step
    return best


def apart(table: dict, first: str, other: str) -> tuple[float, float, float]:
    """How many more duds the first throws out, averaged over the same losses, with its interval"""
    drawn = resample(table, {rule: area(rule) for rule in (first, other)})
    low, high = sharpness.middle_95(drawn[first] - drawn[other])
    return area(first)(table) - area(other)(table), low, high


def beyond_word(table: dict, rule: str) -> tuple[float, float, float]:
    """How many more duds a limit throws out than beaker's word does, where it loses no more of the kept"""

    def gain(t):
        out, weight = thrown(t, WORD), t["weight"]
        lost = np.array([share(out, t["kept"], weight)])
        return float(caught_at(t, rule, lost)[0]) - share(out, t["dud"], weight)

    return gain(table), *sharpness.middle_95(resample(table, {"gain": gain})["gain"])


PREFERRED = "s/e", "1/e", "√s/e"  # if they are equally good


def choice(table: dict) -> str:
    """The rule by the plan: the measure that throws out clearly more duds than both others, or else the
    first of PREFERRED that the best one does not clearly beat; beaker's word if that does as well"""
    best = max(MEASURES, key=lambda rule: area(rule)(table))
    rule = next(r for r in PREFERRED if r == best or not apart(table, best, r)[1] > 0)
    return rule if beyond_word(table, rule)[1] > 0 else WORD


def outcome(lost, caught) -> str:
    """What the plan says of a rule on the test. Each is a list of (estimate, low, high), one over photos
    and one over photographers."""
    if any(value > MOST_LOST for value, _, _ in lost):
        return "fails: it loses too many good shots"
    if any(value < LEAST_CAUGHT for value, _, _ in caught):
        return "fails: it finds too few duds"
    sure = all(high <= 2 * MOST_LOST for _, _, high in lost)
    sure &= all(low >= SURELY_CAUGHT for _, low, _ in caught)
    return "passes" if sure else "not shown"


def found_of(report: Report, variant: str, what: str, group: str = "all") -> list:
    """(estimate, low, high) over photos and over photographers; nothing if there are too few"""
    return [
        (row["value"], row["low"], row["high"])
        for row in report.rows
        if row["what"].startswith(what)
        and row["subgroup"] == group
        and row.get("variant") == variant
    ]


def outcome_of(report: Report, variant: str) -> str:
    kinds = "kept by both", "deleted by both"
    return outcome(*(found_of(report, variant, what) for what in kinds))


SIZES = list(GROUPS)[1:3]  # what beaker can see of a photo before it judges it


def verdict(report: Report, table: dict) -> str:
    """What follows on the test for the frozen rule: its outcome, and that of the subgroups. Heads of a size
    that fails are left alone, and the rule has to pass without them; those numbers are added to the report."""
    rule = named(RULE, LIMIT)
    says, failed = outcome_of(report, rule), []
    for group in list(GROUPS)[1:]:
        lost = found_of(report, rule, "kept by both", group)
        if any(low > 2 * MOST_LOST for _, low, _ in lost):
            failed.append(group)
    if alone := [group for group in failed if group in SIZES]:
        value = table[RULE]
        for group in alone:
            value = np.where(GROUPS[group](table), np.inf, value)
        rest = Report()
        of_rules(rest, table | {RULE: value}, [(RULE, LIMIT)])
        without = outcome_of(rest, rule)
        ours = f"{rule}, but not for {' and '.join(alone)}"
        rows = [row for row in rest.rows if row["subgroup"] == "all"]
        report.rows += [row | {"variant": ours} for row in rows]
        if says == "passes":
            says = without if without == "passes" else "not shown"
        says += f"; {' and '.join(alone)} have to be left alone, and then: {without}"
    others = [group for group in failed if group not in SIZES]
    return says + (f"; the documents name {', '.join(others)}" if others else "")


def without_head(report: Report, table: dict):
    """What the judges would do with photos in which beaker finds no bird, or no head"""
    for kind, name in (("bird", "a bird but no head"), ("none", "no bird")):
        some = pick(table, table["kind"] == kind)
        shares = {"both keep": Weighted("kept"), "both delete": Weighted("dud")}
        report.add("3", f"beaker finds {name}", some, shares)


def judges(labels: list[dict]):
    """Whether they can be relied on, and how strict they are beside the author"""
    print("\n| Judge | " + " | ".join(name for name, _ in checks(labels, 1)) + " |")
    print("|---" * (len(checks(labels, 1)) + 1) + "|")
    for i in (1, 2):
        print(f"| {i} | " + " | ".join(value for _, value in checks(labels, i)) + " |")


def checks(labels: list[dict], i: int) -> list[tuple[str, str]]:
    said = {row["name"]: SAID[row[f"verdict_{i}"]] for row in labels}
    other = {row["name"]: SAID[row[f"verdict_{3 - i}"]] for row in labels}
    strong = [said[r["name"]] for r in labels if r["control"] == "strongly"]
    sharp = [said[r["name"]] for r in labels if r["control"] == "untouched"]
    twice = [
        said[r["name"]] == said[r["name"][:-1]] for r in labels if r["repeat"] == "1"
    ]
    once = [r["name"] for r in labels if r["repeat"] == "0" and not r["control"]]
    pairs = np.array([(said[name], other[name]) for name in once], float).T
    found = [
        ("strongly blurred, deleted", f"{strong.count(0)} of {len(strong)}"),
        ("sharp, kept", f"{sharp.count(2)} of {len(sharp)}"),
        ("the same when asked twice", f"{sum(twice)} of {len(twice)}"),
        ("kappa with the other", f"{sharpness.kappa(*pairs):.2f}"),
    ]
    own = [r for r in labels if r["stratum"] == "author" and r["repeat"] == "0"]
    by_author = [(said[r["name"]], SAID[r["extra"]]) for r in own]
    if by_author:
        bad = [mine for mine, theirs in by_author if theirs == 0]
        pairs = np.array(by_author, float).T
        found += [
            ("kappa with the author", f"{sharpness.kappa(*pairs):.2f}"),
            ("kept of what the author deletes", f"{bad.count(2)} of {len(bad)}"),
        ]
    return found


def known(options):
    """Of two photos that the author judged differently, how often is the better liked one first?"""
    said = pl.read_csv(HERE / "labels/author.csv").rows()
    row = {p["photo"]: p["row"] for p in photos(options.eval, DEV[:1])}
    judged_ = [(SAID[verdict], judged(row[photo])) for photo, verdict in said]
    pairs = [(a, b) for (x, a), (y, b) in permutations(judged_, 2) if x > y]
    print(f"{len(said)} photos, {len(pairs)} pairs")
    for rule in MEASURES:
        right = [(a[rule] > b[rule]) + (a[rule] == b[rule]) / 2 for a, b in pairs]
        print(f"{rule}: {np.mean(right):.0%}")


def opinion(options):
    """How well each measure tells the heads that both judges of ../sharpness call sharp from those that
    both call blurred, or that neither calls sharp"""
    photos_, rows = {p["photo"]: p for p in photos(options.eval, DEV[:3])}, []
    for part in DEV[:3]:
        for label in sharpness.asked(sharpness.read_labels(part), "one"):
            photo = photos_.get(f"sharpness/{label['photo']}")
            if photo is None or sharpness.both(label, "shows") != "head":
                continue
            about = sharpness.about(answers.main_bird(photo["row"]))
            words = {label["sharpness_1"], label["sharpness_2"]}
            if about.get("part") == "head" and "unsure" not in words:
                rows.append(
                    {rule: by(about) for rule, by in MEASURES.items()}
                    | {"group": photo["group"], "sharp": words == {"sharp"}}
                    | {"blurred": words == {"blurred"}, "other": "sharp" not in words}
                )
    out, table = Report(), sharpness.rows_of(rows)
    for name, other in (("both blurred", "blurred"), ("neither sharp", "other")):
        some = pick(table, table["sharp"] | table[other])
        metrics = {rule: sharpness.auc_of(rule, "sharp") for rule in MEASURES}
        out.add("opinion", f"both sharp above {name}, how often", some, metrics)
    out.print()


def labelled(options) -> tuple[list[dict], dict]:
    """The answers of the judges, and a row for each photo that stands for others: without the author's
    photos, which were drawn in another way"""
    test = options.part == "test"
    if test and not options.open:
        raise SystemExit("the test is sealed. --open shows it, once")
    labels = sharpness.read_labels("test" if test else "dev", HERE / "labels")
    if not labels:
        raise SystemExit("no labels")
    found = photos(options.eval, TEST if test else DEV)
    table = table_of(labels, {p["photo"]: p for p in found})
    return labels, pick(table, table["weight"] > 0)


def with_bird(table: dict) -> dict:
    """The rules are not about photos in which beaker finds no bird, which `cull` never keeps"""
    return pick(table, table["kind"] != "none")


def report(options):
    test = options.part == "test"
    labels, everything = labelled(options)
    judges(labels)
    asked = with_bird(everything)
    by_plan = {rule: limit_on(asked, rule) for rule in MEASURES} if not test else {}
    out = Report()
    rules = list(dict.fromkeys([(WORD, None), *by_plan.items(), *FROM_DEV.items()]))
    of_rules(out, asked, rules)
    compare(out, asked)
    without_head(out, everything)
    says = verdict(out, asked) if test else None
    out.print()
    out.save(HERE / f"results/{'test' if test else 'dev'}.csv")
    print("\n| Duds thrown out: | more than | points | 95% |\n|---|---|---|---|")
    pairs = [(a, b, apart(asked, a, b)) for a, b in combinations(MEASURES, 2)]
    pairs += [(rule, WORD, beyond_word(asked, rule)) for rule in MEASURES]
    for first, other, found in pairs:
        gain, low, high = (100 * value for value in found)
        print(f"| {first} | {other} | {gain:+.1f} | {low:.1f} to {high:.1f} |")
    if test:
        print(f"\n{named(RULE, LIMIT)}: {says}")
        return
    print(f"\nBy the plan: {choice(asked)}, limits {by_plan}")


def limits(options):
    """What each round limit of the chosen rule does on dev, and what it would without small heads"""
    asked = with_bird(labelled(options)[1])
    rules = [(RULE, LIMIT + k * STEPS[RULE]) for k in range(-7, 8)]
    out = Report()
    of_rules(out, asked, rules)
    print(
        "| Limit | Good shots lost | by photographers | Duds caught | by photographers |"
    )
    print("|---" * 5 + "|")
    for rule in rules:
        kinds = "kept by both", "deleted by both"
        cells = [c for what in kinds for c in found_of(out, named(*rule), what)]
        cells = [f"{v:.1%} ({low:.0%} to {high:.0%})" for v, low, high in cells]
        print(f"| {rule[1]} | " + " | ".join(cells) + " |")
    large = asked | {"out": thrown(asked, RULE, LIMIT) & (asked["size"] >= LARGE)}
    for what in ("kept", "dud"):
        shares = [
            share(t["out"], t[what], t["weight"]) for t in (large, by_person(large))
        ]
        print(
            f"{LIMIT}, only heads from {LARGE} px, {what}:",
            *map("{:.0%}".format, shares),
        )
    row = {p["photo"]: p["row"] for p in photos(options.eval, DEV[:1])}
    said = pl.read_csv(HERE / "labels/author.csv").rows()
    for verdict in SAID:
        own = [
            judged(row[photo])[RULE] < LIMIT for photo, word in said if word == verdict
        ]
        print(f"the author's photos, {verdict}: {sum(own)} of {len(own)} thrown out")
    whole = [judged(p["row"]) for p in photos(options.eval, DEV[3:])]
    out = [p["kind"] == "head" and p[RULE] < LIMIT for p in whole]
    print(
        f"{sum(out)} of the {len(whole)} photos of whole shoots have less than {LIMIT}"
    )


def by_own(kept_lost: dict[str, int], caught: dict[str, list[float]]) -> str | None:
    """The rule by the three steps of the plan: `kept_lost` counts the shots that the author keeps and a
    rule throws out, `caught` has the shares of duds that it finds"""
    fine = [rule for rule in kept_lost if kept_lost[rule] <= MOST_KEPT_LOST]
    if not fine:
        return None
    mean = {rule: np.mean(caught[rule]) for rule in fine}
    best = max(fine, key=mean.get)
    if "s/e" in fine and mean[best] - mean["s/e"] < AHEAD:
        return "s/e"
    return best


def own(options):
    """The choice between the rules by the author's own shots. Prints counts and nothing about a single one."""
    lines = (options.own / "own-answers.txt").read_text().splitlines()
    said = [line.split() for line in lines]
    row = {Path(n).stem: r for n, r in read(options.own / "detect.jsonl").items()}
    found = [(verdict, judged(row[photo])) for photo, verdict in said]
    heads = [(verdict, about) for verdict, about in found if about["kind"] == "head"]
    print(f"{len(said)} shots, {len(heads)} with a head")
    asked = with_bird(labelled(options)[1])
    kept_lost, caught, rows = {}, {}, []
    for rule, limit in FROM_DEV.items():
        name, out = named(rule, limit), thrown(asked, rule, limit)
        cells = {"rule": name}
        for verdict in reversed(SAID):
            own_ = [about[rule] < limit for v, about in heads if v == verdict]
            cells |= {f"{verdict}, thrown out": sum(own_), f"{verdict}, all": len(own_)}
        duds = [
            share(out, asked["dud"] & group(asked), asked["weight"])
            for group in (GROUPS[size] for size in SIZES)
        ]
        kept_lost[rule] = cells["keep, thrown out"]
        caught[rule] = [*duds, cells["delete, thrown out"] / cells["delete, all"]]
        names = "dev, small heads", "dev, large heads", "the author's shots", "mean"
        shares = [*caught[rule], np.mean(caught[rule])]
        rows.append(cells | {n: round(float(v), 4) for n, v in zip(names, shares)})
    text = pl.DataFrame(rows).write_csv()
    (HERE / "results/own.csv").write_text(text)
    print(f"{text}By the plan: {by_own(kept_lost, caught)}")


def from_lines(top: Path, program: Path, here: dict[str, dict], limit: float):
    """What `cull` says of the stored answers of `detect`, whose `detail` may be that of an earlier rule"""
    names, lines = {}, []
    for name, row in here.items():
        path = str(top / name)
        names[path], row = name, json.loads(json.dumps(row))
        for bird in row.get("birds") or []:
            about = sharpness.about(bird)
            if about["found"] and about["part"] == "head":
                bird["sharpness"]["detail"] = MEASURES[RULE](about)
        lines.append(json.dumps(row | {"photo": path}) + "\n")
    command = ["nice", program, "--threads", "1", "cull", "--json", "-"]
    command += [f"--min-detail={limit}"]
    text = "".join(lines)
    said = subprocess.run(command, input=text, capture_output=True, text=True)
    rows = [json.loads(line) for line in said.stdout.splitlines()]
    if len(rows) != len(here) or any("cull" not in row for row in rows):
        raise SystemExit(f"{program} did not answer about every photo")
    return [row | {"photo": names[row["photo"]]} for row in rows]


def alike(a: dict, b: dict) -> bool:
    """Whether two answers of `cull` say the same: boxes and measures to a ten-thousandth, and what it does.
    Which shots are in the series can differ, since photos are asked about by the hundred. `blur` does not
    count: some lines are older than the one that allows for large heads, and no rule goes by it."""

    def numbers(row):
        found = []
        for bird in row["birds"]:
            boxes = [bird["bbox"], *([bird["head"]["bbox"]] if "head" in bird else [])]
            found += [box[side] for box in boxes for side in ("x1", "y1", "x2", "y2")]
            about = bird.get("sharpness", {})
            found += [about.get(k, NAN) for k in ("pixels", "resolved", "detail")]
        return found

    first, other = numbers(a), numbers(b)
    if (
        len(first) != len(other)
        or a["cull"]["lacks_detail"] != b["cull"]["lacks_detail"]
    ):
        return False
    near = {"rtol": 1e-4, "atol": 1e-3, "equal_nan": True}
    if a["cull"]["of"] == b["cull"]["of"] and a["cull"]["keep"] != b["cull"]["keep"]:
        return False
    return bool(np.allclose(first, other, **near))


def shows(row: dict) -> float:
    """What the program orders shots by since the test: s/e of the best head, or below all of these of the
    best bird without one, or nothing"""
    found = [sharpness.about(bird) for bird in row.get("birds") or []]
    found = [(MEASURES["s/e"](a), a["part"]) for a in found if a["found"]]
    return max((v if part == "head" else v - 1e9 for v, part in found), default=-1e12)


def check(options):
    """Asks `cull` about all photos of dev, or of the test, and compares what it throws out and keeps with this
    script. From stored lines it does not look for birds again, and the detail in them is this script's. That
    says the same as from the photos if, where there are answers of both kinds, none differ."""
    wrong = 0
    for part in TEST if options.part == "test" else DEV:
        everything = photos(options.eval, [part])
        here = {p["photo"]: p["row"] for p in everything if "error" not in p["row"]}
        if broken := len(everything) - len(here):
            print(f"{part}: {broken} files are no photos that beaker can read")
        to = options.eval / "cull/runs/check" / f"{part}.jsonl"
        to.parent.mkdir(parents=True, exist_ok=True)
        if options.lines:
            whole = {row["photo"]: row for row in answers.read_lines(to)}
            to = to.with_stem(f"{part}-lines")
            rows = from_lines(options.eval, options.beaker, here, LIMIT)
            to.write_text("".join(json.dumps(row) + "\n" for row in rows))
            both_ = [r for r in answers.read_lines(to) if r["photo"] in whole]
            other = sum(not alike(row, whole[row["photo"]]) for row in both_)
            print(f"{part}: {len(both_)} also asked with the photo, {other} differ")
            wrong += other
        else:
            left = answers.todo(here, to)
            files = {name: options.eval / name for name in left}
            answers.ask(options.beaker, f"cull --min-detail={LIMIT}", files, to)
        kept, before = (
            False,
            None,
        )  # whether an earlier shot of the series was, and what it shows
        for row in answers.read_lines(to):
            ours, place = judged(here[row["photo"]]), row["cull"]
            kept = kept and place["rank"] > 1
            shown = shows(row)
            same_order = place["rank"] == 1 or before >= shown - 1e-3
            before = shown
            theirs = [b["sharpness"] for b in row["birds"] if "sharpness" in b]
            detail = max((s["detail"] for s in theirs if "detail" in s), default=NAN)
            # Of a head without edges this script says a ten-thousandth, the program 0.
            near = {"rtol": 1e-4, "atol": 1e-3, "equal_nan": True}
            same = same_order and np.isclose(ours[RULE], detail, **near)
            same &= place["lacks_detail"] == bool(ours[RULE] < LIMIT)
            keep = bool(theirs) and not place["lacks_detail"] and not kept
            # A shot without a head does not move up.
            keep &= ours["kind"] == "head" or place["rank"] == 1
            wrong += not (same and place["keep"] == keep)
            kept |= place["keep"]
        print(f"{part}: {len(here)} photos compared", flush=True)
    print(f"{wrong} differ")
    return int(wrong > 0)


def outings(top: Path, part: str) -> list[dict]:
    """The photos of whole outings from ../series, whose photographers held no shot back as far as one can tell"""
    who = pl.read_parquet(HERE.parent / "series/files.parquet").select("id", "who")
    who = dict(who.iter_rows())
    rows = read(top / f"series/runs/facts-2/{part}/flickr-detect.jsonl")
    return [
        {"photo": photo, "group": who[Path(photo).stem], "row": row}
        for photo, row in rows.items()
    ]


def timed(top: Path, part: str) -> list[dict]:
    """The photos of whole shoots whose times are those of the camera, not of an upload"""
    known = dict(listed(part).select("path", "timed").iter_rows())
    return [p for p in photos(top, [part]) if known[p["photo"].removeprefix("cull/")]]


def left(options):
    """How many photos of whole shoots `cull` leaves, and what the judges say about these. Before: by 1/e and
    without a limit. Now: by s/e. With the limit: as now, with `--min-detail`. The judges saw at most two photos
    of each person, one of a series, drawn without regard to what `cull` keeps, so each person counts about
    the same in what they say."""
    ways = {"before": (options.before, 0), "now": (options.beaker, 0)}
    ways["with the limit"] = options.beaker, LIMIT
    said = [
        row
        for name in ("dev", "test")
        for row in sharpness.asked(sharpness.read_labels(name, HERE / "labels"), "one")
    ]
    said = {row["photo"]: both(row, "verdict") for row in said}

    def counted(everything: list[dict]) -> tuple[list[dict], list[dict]]:
        """A row for each photo, and one for each series with a bird"""
        rows = {p["photo"]: p["row"] for p in everything if "error" not in p["row"]}
        found = {
            way: {row["photo"]: row["cull"] for row in answered}
            for way, (program, limit) in ways.items()
            for answered in [from_lines(options.eval, program, rows, limit)]
        }
        every, series = [], defaultdict(list)
        for p in everything:
            if (photo := p["photo"]) not in rows:
                continue
            verdict = said.get(photo)
            one = {"group": p["group"], "weight": 1.0}
            one |= {way: found[way][photo]["keep"] for way in ways}
            one |= {"delete": verdict == "delete", "keep": verdict == "keep"}
            one |= {"said": photo in said, "bird": shows(p["row"]) > -1e12}
            every.append(one)
            series[found["now"][photo]["series"]].append(one)
        some = [s for s in series.values() if any(one["bird"] for one in s)]
        lost = [
            {"group": s[0]["group"], "weight": 1.0}
            | {"none left": not any(one["with the limit"] for one in s)}
            for s in some
        ]
        return every, lost

    out, kinds = Report(), {"outings": [], "shoots": []}
    # The program needs the photos, and those of test-1 and test-2 are no longer here.
    kinds["outings"] = ["dev", "test-3"]
    kinds["shoots"] = ["shoots-dev", "shoots-test"]
    for kind, parts in kinds.items():
        load = outings if kind == "outings" else timed
        by_part = {part: counted(load(options.eval, part)) for part in parts}
        by_part["all"] = tuple(sum(rows, []) for rows in zip(*by_part.values()))
        for part, (every, lost) in by_part.items():
            table = sharpness.rows_of(every)
            shares = {way: Weighted(way) for way in ways}
            out.add(kind, "photos left", table, shares, subgroup=part)
            some = pick(table, table["bird"])
            out.add(kind, "photos with a bird left", some, shares, subgroup=part)
            title = "series with a bird of which the limit leaves nothing"
            shares = {"none left": Weighted("none left")}
            out.add(kind, title, sharpness.rows_of(lost), shares, subgroup=part)
            if kind == "outings":
                continue
            asked = {f"judged photos left, {way}": table[way] for way in ways}
            # The best shot of a series, unless another head in the photo has more detail
            only = table["now"] & ~table["with the limit"]
            asked["judged photos that only the limit rejects"] = only
            for title, among in asked.items():
                some = pick(table, table["said"] & among)
                shares = {f"both {w}": Weighted(w) for w in ("delete", "keep")}
                out.add(kind, title, some, shares, subgroup=part)
    out.print()
    out.save(HERE / "results/left.csv")


def scaled(options):
    """What the limit throws out of the photos of dev and the test that the judges saw, and of copies of them
    whose longer side has 1,024 px. The judges saw only the photos themselves."""
    to = options.eval / "cull/scaled"
    to.mkdir(parents=True, exist_ok=True)
    out = Report()
    for part in ("dev", "test"):
        asked = argparse.Namespace(eval=options.eval, part=part, open=True)
        table, files = with_bird(labelled(asked)[1]), {}
        for photo in table["photo"]:
            copy = to / f"{photo.replace('/', '_')}.jpg"
            if not copy.exists():
                pixels = cv2.imread(str(options.eval / photo))
                by = SMALL / max(pixels.shape[:2])
                if by >= 1:
                    continue
                pixels = cv2.resize(pixels, None, None, by, by, cv2.INTER_AREA)
                cv2.imwrite(str(copy), pixels, [cv2.IMWRITE_JPEG_QUALITY, 92])
            files[str(photo)] = copy
        lines = to / f"{part}.jsonl"
        left = answers.todo(files, lines)
        answers.ask(
            options.beaker, "detect", {name: files[name] for name in left}, lines
        )
        rows = read(lines)
        larger = np.array([str(photo) in rows for photo in table["photo"]])
        table = pick(table, larger)
        small = [judged(rows[str(photo)])[RULE] for photo in table["photo"]]
        table |= {"detail of the copy": np.array(small)}
        table["as it is"] = thrown(table, RULE, LIMIT)
        with np.errstate(invalid="ignore"):
            table[f"at {SMALL} px"] = table["detail of the copy"] < LIMIT
        for word, what in (("kept", "kept by both"), ("dud", "deleted by both")):
            some = pick(table, table[word])
            shares = {way: Weighted(way) for way in ("as it is", f"at {SMALL} px")}
            out.add(part, f"{what}, below {LIMIT}", some, shares)
            medians = [np.nanmedian(some[x]) for x in (RULE, "detail of the copy")]
            print(
                f"{part}, {what}: {len(some['photo'])} photos, median detail"
                f" {medians[0]:.1f}, of the copies {medians[1]:.1f}; below {LIMIT}"
                f" {some['as it is'].sum()} and {some[f'at {SMALL} px'].sum()}"
            )
    out.print()
    out.save(HERE / "results/scaled.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    steps = (run, known, opinion, report, limits, own, check, left, scaled)
    steps = {f.__name__: f for f in steps}
    parser.add_argument("step", choices=steps)
    parser.add_argument("eval", type=Path)
    parts = ["shoots-dev", "shoots-test", "test3", "test"]
    parser.add_argument("--part", choices=parts, default=parts[0])
    parser.add_argument("--beaker", type=Path)
    parser.add_argument("--before", type=Path, help="the program of commit 9326b41")
    parser.add_argument("--own", type=Path, help="the folder of the author's own shots")
    parser.add_argument("--lines", action="store_true", help="do not ask with photos")
    parser.add_argument("--open", action="store_true", help="show the sealed part")
    options = parser.parse_args()
    return steps[options.step](options)


if __name__ == "__main__":
    sys.exit(main())
