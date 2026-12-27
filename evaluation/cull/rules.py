# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "opencv-python-headless", "polars", "scipy"]
# ///
"""Question 1 of PLAN.md: which shots does `cull` throw out because the bird is not sharp?

    alias rules="uv run --with-requirements rules.py python -I rules.py"
    rules run EVAL --part shoots-dev --beaker FILE   keeps the program's answers about the shoots
    rules known EVAL                                 how the measures order the author's photos
    rules opinion EVAL                               the measures beside the words of ../sharpness
    rules report EVAL                                the rules on dev, and what follows by the plan
    rules report EVAL --part test                    the frozen limits on the test

EVAL is the folder that holds sharpness/ and cull/, each with its photos and runs. The answers about the
photos of ../sharpness are those of its second round, `runs/merged` there.
"""

import argparse
import json
import sys
from itertools import combinations, permutations
from pathlib import Path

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
# The limits that the test is asked about, set from dev and committed before it is opened
FROZEN = {}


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
    top, part = options.eval, options.part
    files = {p: top / "cull" / p for p in listed(part)["path"]}
    to = top / "cull/runs" / PROGRAM / part / "detect.jsonl"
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


def of_rules(report: Report, table: dict, limits: dict[str, float]):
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
            rows |= {f"out@{r}": thrown(rows, r, limit) for r, limit in limits.items()}
            for name, group in GROUPS.items():
                some = pick(rows, group(rows) & rows[among])
                shares = {
                    f"{r} < {limit:g}" if limit else r: Weighted(f"out@{r}")
                    for r, limit in limits.items()
                }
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


def outcome_of(report: Report, variant: str) -> str:
    def found(what):
        return [
            (row["value"], row["low"], row["high"])
            for row in report.rows
            if row["what"].startswith(what)
            and row["subgroup"] == "all"
            and row.get("variant") == variant
        ]

    return outcome(found("kept by both"), found("deleted by both"))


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
    his = [r for r in labels if r["stratum"] == "author" and r["repeat"] == "0"]
    by_author = [(said[r["name"]], SAID[r["extra"]]) for r in his]
    if by_author:
        bad = [mine for mine, theirs in by_author if theirs == 0]
        pairs = np.array(by_author, float).T
        found += [
            ("kappa with the author", f"{sharpness.kappa(*pairs):.2f}"),
            ("kept of what the author deletes", f"{bad.count(2)} of {len(bad)}"),
        ]
    return found


def known(options):
    """Of two photos that the author judged differently, how often is the one that he likes better first?"""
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


def report(options):
    test = options.part == "test"
    if test and not FROZEN:
        raise SystemExit("no limits are frozen, so the test stays closed")
    labels = sharpness.read_labels("test" if test else "dev", HERE / "labels")
    if not labels:
        raise SystemExit("no labels")
    parts = TEST if test else DEV
    table = table_of(labels, {p["photo"]: p for p in photos(options.eval, parts)})
    judges(labels)
    # Without the author's photos, which were drawn in another way; and the rules are not about photos
    # in which beaker finds no bird, which `cull` never keeps.
    everything = pick(table, table["weight"] > 0)
    asked = pick(everything, everything["kind"] != "none")
    out, limits = Report(), FROZEN or {rule: limit_on(asked, rule) for rule in MEASURES}
    of_rules(out, asked, {WORD: None} | limits)
    compare(out, asked)
    without_head(out, everything)
    out.print()
    out.save(HERE / f"results/{'test' if test else 'dev'}.csv")
    print("\n| Duds thrown out: | more than | points | 95% |\n|---|---|---|---|")
    pairs = [(a, b, apart(asked, a, b)) for a, b in combinations(MEASURES, 2)]
    pairs += [(rule, WORD, beyond_word(asked, rule)) for rule in MEASURES]
    for first, other, found in pairs:
        gain, low, high = (100 * value for value in found)
        print(f"| {first} | {other} | {gain:+.1f} | {low:.1f} to {high:.1f} |")
    print(f"\nLimits: {json.dumps(limits, ensure_ascii=False)}")
    if not test:
        print(f"By the plan: {choice(asked)}")
        return
    for rule, limit in limits.items():
        name = f"{rule} < {limit:g}" if limit else rule
        print(f"{name}: {outcome_of(out, name)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=["run", "known", "opinion", "report"])
    parser.add_argument("eval", type=Path)
    parts = ["shoots-dev", "shoots-test", "test"]
    parser.add_argument("--part", choices=parts, default=parts[0])
    parser.add_argument("--beaker", type=Path)
    options = parser.parse_args()
    steps = {f.__name__: f for f in (run, known, opinion, report)}
    steps[options.step](options)


if __name__ == "__main__":
    main()
