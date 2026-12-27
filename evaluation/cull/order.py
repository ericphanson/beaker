# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "opencv-python-headless", "pillow", "polars", "scipy"]
# ///
"""Question 2 of PLAN.md: does the shot with the narrowest edges come first, A, or that with the most of them
side by side across the head, W, which is s/e and not the `detail` of the program? The questions, the sheets
and the numbers are those of the second round of ../series, where W is called G.

    alias order="uv run --with-requirements order.py python -I order.py"
    order cases EVAL              how many cases the open parts have, what intervals to expect, and how often
                                  the program's `detail` would put another shot first than W
    order sheets EVAL             the sheets for the sealed part, and the key
    order report EVAL --open      every number, and what follows by the plan
    order now EVAL                how often the shots that people chose rank above others, with W and with A,
                                  on all three test parts; made after the opening, decides nothing

EVAL/series holds the photos and runs of ../series. Before `sheets`, there, with the frozen program:

    score run DIR --part test-3 --variant merged --beaker FILE --option=--min-detail=0 --sources SOURCES
    score facts DIR --part test-3 --facts facts-2 --beaker FILE --sources SOURCES

where SOURCES are flickr pairs commons archive. The runs keep the names of the second round, because its
scripts read them. The answers of the judges are read by

    label read DIR --part test-3 --name order --out ../cull/labels JUDGE JUDGE
"""

import argparse
import csv
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import cached_property
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "series"))
import doubles  # noqa: E402
import label  # noqa: E402
import second  # noqa: E402
from score import Report, agreement, box_area, detail_of, read_labels  # noqa: E402
from second import OWN, Choices, Second  # noqa: E402

SEALED, NAME = "test-3", "order"  # the part, and what its key and answers are called
OPEN = "dev+test-1+test-2"
SOURCES = "flickr", "pairs", "commons", "archive"
W = "G"  # in ../series


class Order(Choices):
    """What A and W keep of each series, where that is not one photo in two versions"""

    def __init__(self, folder, part, same=frozenset()):
        super().__init__(folder, part)
        self.same = same

    @cached_property
    def cases(self):
        found = []
        for source in SOURCES:
            for names in self.series(source):
                first, other = (self.kept(letter, names) for letter in ("A", W))
                if first != other and frozenset((first, other)) not in self.same:
                    found.append((W, source, first, other))
        return {"A": found}


class Asked(Second):
    """The cases, and all series of Commons, in which people marked shots"""

    def __init__(self, folder, part, same):
        super().__init__(folder, part, sealed=True)
        self.choices = Order(folder, part, same)

    def lists(self):
        two, more = defaultdict(list), defaultdict(list)
        for names in map(tuple, self.choices.series("commons")):
            if len(names) == 2:
                two["commons two"].append(names)
            else:
                more["commons"].append(names)
        for pair, source in self.choices.pairs().items():
            if pair not in two["commons two"]:
                two[f"choice {source}"].append(pair)
        return {"two": dict(two), "more": dict(more)}


# ── One photo in two versions ────────────────────────────────


def list_of(folder):
    """Of the sealed part; that of the open ones is ../series/labels/doubles.csv"""
    return folder / f"labels/doubles-{SEALED}.csv"


def find_doubles(folder):
    choices = Order(folder, SEALED)
    series = [*choices.series("commons"), *map(list, choices.pairs())]
    shots = [[doubles.shot(folder, choices.facts, n) for n in some] for some in series]
    rows = {}
    with ProcessPoolExecutor(4) as pool:
        for found in pool.map(doubles.compare, shots, chunksize=4):
            rows |= {frozenset((row["a"], row["b"])): row for row in found}
    names = "part a b one_marked matches fit whole bird".split()
    with open(list_of(folder), "w", newline="") as lines:
        out = csv.DictWriter(lines, names, lineterminator="\n")
        out.writeheader()
        out.writerows(sorted(rows.values(), key=lambda r: (r["a"], r["b"])))


def same_in(path):
    with open(path, newline="") as lines:
        rows = list(csv.DictReader(lines))
    return frozenset(
        frozenset((r["a"], r["b"]))
        for r in rows
        if float(r["bird"] or r["whole"] or 0) >= doubles.SAME
    )


# ── Steps ────────────────────────────────────────────────────


def cases(options):
    choices = Order(options.dir, OPEN, same_in(doubles.LIST))
    print("| Part | cases | people | " + " | ".join(SOURCES) + " | expected |")
    print("|---" * 8 + "|")
    for part in OPEN.split("+"):
        some = [
            (source, choices.facts.photos[first])
            for _, source, first, _ in choices.cases["A"]
            if choices.facts.photos[first]["part"] == part
        ]
        people = Counter(photo["who"] for _, photo in some)
        by = Counter(source for source, _ in some)
        cells = [part, len(some), len(people), *(by[s] for s in SOURCES)]
        cells.append(f"±{second.expected(people, share=0.35):.0f}")
        print("| " + " | ".join(map(str, cells)) + " |")
    by_detail(choices)


def by_detail(choices):
    """How often the `detail` of the program, the root of a head's size by the width of its edges, would put
    another shot first than W, which divides the size itself"""

    def most(name, root):
        found = [-1.0]
        for bird in choices.facts.found[name].get("birds", []):
            about = bird.get("sharpness")
            if about and about["part"] == "head":
                measure = detail_of(bird, about)
                root_of_size = box_area(bird["head"]) ** 0.25
                found.append(measure / root_of_size if root else measure)
        return max(found)

    series = [names for source in SOURCES for names in choices.series(source)]
    series = [s for s in series if max(most(name, False) for name in s) >= 0]
    other = sum(
        max(s, key=lambda n: most(n, False)) != max(s, key=lambda n: most(n, True))
        for s in series
    )
    print(f"`detail` puts another shot first than W in {other} of {len(series)} series")


def sheets(options):
    find_doubles(options.dir)
    asking = Asked(options.dir, SEALED, same_in(list_of(options.dir)))
    label.write_sheets(asking, asking.all(), options)


def decision(preference, spoilt, marked):
    """What PLAN.md does. `preference` is that for A, `spoilt` how much more often its shot is than that of W,
    and `marked` how much more often it puts what people marked above another shot."""
    if any(low > 0 for _, low, _ in marked):
        return "A stays: people's own choices stand clearly lower with W"
    if spoilt[2] < 0:
        return "A stays: the shot of W is clearly more often spoilt"
    if preference.high < 0.5:
        return "W replaces A"
    return "A stays: W is not clearly preferred"


def report(options):
    if not options.open:
        raise SystemExit(f"{SEALED} is sealed. --open shows it, once")
    shutil.copy(list_of(options.dir), HERE / "labels")
    same = same_in(list_of(options.dir))
    labels = {SEALED: read_labels(NAME, HERE / "labels")}
    labels[f"{OPEN}+{SEALED}"] = read_labels(OPEN) + labels[SEALED]
    out, marked = Report(), []
    for part, some in labels.items():
        out.head(f"{part}: a shot that people chose stands above another, A − W")
        choices = Order(options.dir, part, same | same_in(doubles.LIST))
        for title, without in (("as counted", None), ("without doubles", choices.same)):
            a, w = (doubles.marked_first(some, choices, x, without) for x in ("A", W))
            out.add(OWN[0], title, a.minus(w))
        marked.append(a.minus(w))
        marked.append(second.higher(some, choices, OWN[1], "A", W))
        out.add(OWN[1], "", marked[-1])
    choices = Order(options.dir, SEALED, same)
    rows = second.preferences(labels[SEALED], choices, W)
    groups = {"all": rows}
    groups |= {source: [r for r in rows if r[4] == source] for source in SOURCES}
    groups["without archive"] = [r for r in rows if r[4] != "archive"]
    for judge in label.JUDGES:
        one = second.preferences(labels[SEALED], choices, W, judges=[judge])
        groups[f"judge {judge}"] = one
    out.head(f"{SEALED}: the judges")
    for group, some in groups.items():
        if some:
            out.add("the shot of A is kept", "", second.preferred(some), "", group)
            out.add("spoilt, A − W", "", second.spoilt(some), "", group)
    out.print()
    out.save(HERE / "results/order.csv")
    agreement(labels[SEALED])
    says = decision(second.preferred(rows), second.spoilt(rows), marked)
    print(f"\nQuestion 2: {says}")


def now(options):
    parts = "test-1+test-2+test-3"
    same = same_in(list_of(options.dir)) | same_in(doubles.LIST)
    choices = Order(options.dir, parts, same)
    labels = read_labels("test-1+test-2") + read_labels(NAME, HERE / "labels")
    out = Report()
    out.head(f"{parts}: shots that people chose")
    for letter in ("A", W):
        order = choices.orders[letter][1]
        name = {"A": "A", W: "W"}[letter]
        marked = doubles.marked_first(labels, choices, letter, same)
        out.add("marked on Commons: ranked above another shot", name, marked)
        finished = second.rank_of_marked(labels, choices, "archive", letter)
        out.add("edited by the photographer: ranked above another shot", name, finished)
        rows = second.marked_series("archive", labels, choices.facts)
        own = choices.program.own
        first = second.kept_share(
            rows,
            own,
            choices.facts,
            lambda k, o, order=order: second.leader(k + o, order, choices.facts) in k,
        )
        out.add("edited by the photographer: ranked first", name, first)
    chance = second.kept_share(
        rows, own, choices.facts, lambda k, o: len(k) / len(k + o)
    )
    out.add("edited by the photographer: ranked first", "a random shot", chance)
    out.print()
    out.save(HERE / "results/order-now.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    steps = {f.__name__: f for f in (cases, sheets, report, now)}
    parser.add_argument("step", choices=steps)
    parser.add_argument("eval", type=Path)
    parser.add_argument("--open", action="store_true", help="show the sealed part")
    options = parser.parse_args()
    options.dir, options.name = options.eval / "series", NAME
    steps[options.step](options)


if __name__ == "__main__":
    main()
