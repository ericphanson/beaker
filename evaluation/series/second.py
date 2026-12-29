# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "pillow", "polars", "scipy"]
# ///
"""The second round of PLAN.md: which rule keeps the better shot, and what to expect of the merged program.

    alias second="uv run --with-requirements second.py python -I second.py"
    second known DIR SHARPNESS        what the open parts say about G, by the answers of the first round;
                                      SHARPNESS is the folder of ../sharpness
    second cases DIR --part dev       how often each alternative keeps another shot than the program
    second sheets DIR --part dev      these cases; the key is DIR/labels/keys/dev-2.csv
    second sheets DIR --part test-2   all that is asked of the sealed part
    second person DIR --part dev      a page with fewer of the questions, for a person
    second report DIR --open          every number, and what follows from it by the plan
    second after DIR                  how firm the reason is that stopped G; written after the opening, decides nothing

Before that, for each part, with the program and the one of facts.patch (see score.py):

    score run DIR --part PART --variant merged --beaker FILE --sources flickr pairs commons archive
    score facts DIR --part PART --facts facts-2 --beaker FILE --sources flickr pairs commons archive
    score check DIR --part PART --variant merged --facts facts-2 --rules RULES
"""

import argparse
import csv
import sys
from collections import Counter, defaultdict
from functools import cached_property
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import label  # noqa: E402
from label import SHEETS, Questions, again, arranged, by_hash, number  # noqa: E402
from score import (  # noqa: E402
    JUDGES,
    PARTS,
    Facts,
    Report,
    Rules,
    Share,
    Variant,
    above,
    agreement,
    apart,
    apart_by,
    asked,
    box_area,
    by_rank,
    computed,
    corners,
    groups_said,
    judged_series,
    judgement,
    kept_share,
    leader,
    letters,
    listed,
    marked_series,
    neighbours,
    note_opening,
    orders,
    over_series,
    pair_answers,
    read_labels,
    read_lines,
    side,
    together,
    wrongly,
)

FACTS, PROGRAM = "facts-2", "merged"  # the names of the runs
# The merged program, as score.py describes it.
RULES = "gap=2,zoom=0.5,turned=0,area=0,smallest=0"
ALTERNATIVES = {
    "G": "the most detail across the head",
    "B": "small heads last",
    "C": "the whole head measured",
    "D": "heads not first",
    "E": "the first shot",
    "F": "PaQ-2-PiQ",
}
CHANGES = {
    "G": "detail=1",
    "B": "smallest=32",
    "C": "judged=whole",
    "D": "head_first=0",
}
BASES = "AG"  # with which the others are compared: with G if it replaces A
SIMPLER = "DE"  # than the program
OWN = (
    "commons",
    "archive",
)  # whose series are known, so that a pause does not end them
FIRST_ROUND, NEW = "test-1", "test-2"

# Of whole outings, at most so many pairs that the program cuts; what does not fit on the sheets is
# taken from these.
CUT = {"flickr 5 to 30 s": 60, "flickr 2 to 5 s": 60, "flickr longer": 20}
LEAST = 20
CONTROLS = {
    "dev": {
        "two": {
            "the same twice": 10,
            "two people": 10,
            "blurred, of two": 10,
            "a little blurred, of two": 10,
        }
    },
    "sealed": {
        "two": {
            "the same twice": 8,
            "two people": 8,
            "blurred, of two": 6,
            "a little blurred, of two": 6,
        },
        "more": {"blurred, of more": 6, "a stranger": 6},
    },
}


# ── What each rule keeps ─────────────────────────────────────


class Choices:
    """Which shot of each series the program keeps, A, and which one the alternatives would."""

    def __init__(self, folder, part, facts=None, gap=None):
        self.facts, self.gap = facts or Facts(folder, part, FACTS), gap
        self.program = self.variant("" if gap else PROGRAM, folder, part)
        simple = orders(self.facts)

        def best_picture(name):
            nothing = not self.facts.found[name].get("birds")
            return nothing, simple["PaQ-2-PiQ"](name)

        self.orders = {"A": (by_rank(self.program.users), by_rank(self.program.own))}
        for letter, change in CHANGES.items():
            other = self.variant(change, folder, part)
            self.orders[letter] = by_rank(other.users), by_rank(other.own)
        self.orders["E"] = (simple["first shot"],) * 2
        self.orders["F"] = (best_picture,) * 2

    def variant(self, text, folder, part):
        """The program's own answers, or those of its rules with changes."""
        if self.gap:
            text = f"gap={self.gap}" + (text and f",{text}")
        return Variant(text, folder, part, self.facts, RULES)

    def by_time(self, names):
        return sorted(names, key=lambda n: (self.facts.photos[n]["when"], n))

    def series(self, source):
        """The program's series of two shots or more. Those of `commons` and `archive` are known, so there
        a pause does not end them."""
        own = source in OWN
        by = defaultdict(list)
        for name, place in (self.program.own if own else self.program.users).items():
            if self.facts.photos[name]["source"] == source:
                by[place.series].append(name)
        return [self.by_time(names) for names in by.values() if len(names) > 1]

    def kept(self, letter, names):
        own = self.facts.photos[names[0]]["source"] in OWN
        return leader(names, self.orders[letter][own], self.facts)

    def few_pixels(self, name):
        """Whether fewer than 32 pixels are measured of what the program judges in this photo"""
        birds = self.facts.found[name].get("birds", [])
        judged = [bird["sharpness"] for bird in birds if bird.get("sharpness")]
        best = min(judged, key=lambda s: (s["part"] != "head", s["blur"]), default=None)
        return best is not None and best["pixels"] < 32

    def judges_the_largest(self, letter, name):
        """Whether A or G judges the largest bird of a photo, the one that the sheets show closely"""
        birds = self.facts.found[name].get("birds", [])
        order = placed_by(letter)
        best = min(birds, key=lambda bird: order({"birds": [bird]}), default=None)
        return best is max(birds, key=box_area, default=None)

    def length_of_head(self, name):
        """In pixels, of the largest bird; 0 if none is seen"""
        birds = self.facts.found[name].get("birds", [])
        head = max(birds, key=box_area, default={}).get("head")
        x1, y1, x2, y2 = corners(head["bbox"]) if head else (0, 0, 0, 0)
        return max(x2 - x1, y2 - y1)

    @cached_property
    def cases(self):
        """A or G → (alternative, source, the shot that A or G keeps, the other's) where these differ. Of F
        only in series of two, where asking about it costs no further question."""
        found = {base: [] for base in BASES}
        for source in ("flickr", "pairs", "commons"):
            for names in self.series(source):
                for base, some in found.items():
                    first = self.kept(base, names)
                    for letter in ALTERNATIVES:
                        if letter == "F" and len(names) > 2:
                            continue
                        if (other := self.kept(letter, names)) != first:
                            some.append((letter, source, first, other))
        return found

    def pairs(self):
        """The cases as pairs of shots by time, each once, with their source"""
        return {
            tuple(self.by_time([first, other])): source
            for some in self.cases.values()
            for _, source, first, other in some
        }


def cases(options):
    for part in (FIRST_ROUND, NEW):
        # Times are no secret, so this needs no answer of the program.
        times, pairs = Times(part), []
        for source in ("flickr", "pairs"):
            pairs += neighbours(times, source)
        for most in (1, 2):
            some = [pair for pair in pairs if noted({"shots": pair}, times) <= most]
            people = Counter(times.photos[a]["who"] for a, _ in some)
            width = expected(people, share=0.1)
            print(
                f"{part}: {len(some)} pairs up to {most} s, {len(people)} people,"
                f" ±{width:.0f} points if 10% are joined wrongly"
            )
    choices = Choices(options.dir, options.part)
    who = {n: p["who"] for n, p in choices.facts.photos.items()}
    count = {s: len(choices.series(s)) for s in ("flickr", "pairs", "commons")}
    print(f"{options.part}: series of two shots or more: {count}")
    print(
        "| | another shot is kept | people | flickr | pairs | commons | expected | than G |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for letter, what in ALTERNATIVES.items():
        some, than_g = (
            [case for case in choices.cases[base] if case[0] == letter]
            for base in BASES
        )
        people = Counter(who[first] for _, _, first, _ in some)
        by = Counter(source for _, source, _, _ in some)
        print(
            f"| {letter}, {what} | {len(some)} | {len(people)} | {by['flickr']} | {by['pairs']}"
            f" | {by['commons']} | ±{expected(people):.0f} | {len(than_g)} |"
        )
    print(f"{len(choices.pairs())} pairs of shots")
    of_g = [case for case in choices.cases["A"] if case[0] == "G"]
    for letter, at in (("A", 2), ("G", 3)):
        some = sum(choices.judges_the_largest(letter, case[at]) for case in of_g)
        print(f"{letter} judges the largest bird in {some} of its {len(of_g)} shots")
    large = Counter(
        source
        for _, source, *shots in of_g
        if max(choices.length_of_head(name) for name in shots) > 200
    )
    print(f"a head is longer than 200 pixels in {dict(large)} of these cases")
    width = expected(Counter(who[first] for _, _, first, _ in of_g))
    for truth in (0.5, 0.55, 0.6):
        print(
            f"if judges prefer G in {truth:.0%}, it passes in {luck(truth, width):.0%}"
        )


# ── What is known of G already ───────────────────────────────
# From open parts and with their old labels. This is why G is asked about, and no proof of it.


def known(options):
    if not options.sharpness:
        raise SystemExit("name the folder of ../sharpness too")
    report = Report()
    for part in ("dev", FIRST_ROUND, f"dev+{FIRST_ROUND}"):
        labels, choices = read_labels(part, options.labels), Choices(options.dir, part)
        report.head(f"{part}: the shot that a judge likes best stands above another")
        for source in ("flickr", "pairs", "commons"):
            some = [favoured(labels, source, choices.facts, x) for x in "GA"]
            both_and_gap(report, source, *some)
        report.head(f"{part}: the shot that people marked or finished does")
        for source in OWN:
            some = [rank_of_marked(labels, choices, source, x) for x in "GA"]
            if some[0].rows:
                both_and_gap(report, source, *some)
    pairs = {
        part: sharpness_pairs(options.sharpness, part, run)
        for part, run in (("dev", "final"), ("test1", "repaired"))
    }
    pairs["both"] = pairs["dev"] + pairs["test1"]
    for question in ("keep", "sharper"):
        report.head(
            f"../sharpness: of two photos, G and A put first what judges {question}"
        )
        for part, rows in pairs.items():
            some = [row for row in rows if row["question"] == question]
            size = [row for row in some if row["sizes"] > 1.25]
            for what, of in (
                (part, some),
                (f"{part}, heads differ by a quarter", size),
            ):
                each, who = np.ones(len(of)), [row["who"] for row in of]
                both_and_gap(
                    report, what, *(Share([r[x] for r in of], each, who) for x in "GA")
                )
    report.print()
    report.save(options.labels / "known-of-G.csv")


def both_and_gap(report, what, new, old):
    for name, share in (("G", new), ("A", old), ("G − A", new.minus(old))):
        report.add(what, name, share)


def placed_by(letter):
    """What sorts by a rule: the answer about a photo → less is better"""
    rules = Rules.of(f"{RULES},{CHANGES.get(letter, '')}")
    return lambda row: judgement(row, rules)[0]


def favoured(labels, source, facts, letter):
    """Among the shots that a judge calls one series"""
    scores, who, of_rule = [], [], placed_by(letter)

    def order(name):
        return of_rule(facts.found[name])

    for label in asked(labels, "two") + asked(labels, "more"):
        for judge in JUDGES if label["stratum"].startswith(source) else ():
            best = letters(label.get(f"best_{judge}") or "")
            for group in groups_said(label, judge):
                if (
                    label.get(f"bird_{judge}") == "yes"
                    and best & group
                    and group - best
                ):
                    liked, others = (
                        [label["shots"][i] for i in some]
                        for some in (best & group, group - best)
                    )
                    scores.append(above(order, liked, others))
                    who.append(label["who"])
    return Share(scores, np.ones(len(scores)), who)


def sharpness_pairs(folder, part, run):
    """A row for each pair in ../sharpness about which both judges say the same: whether A and G agree"""
    there = HERE.parent / "sharpness"
    files = pl.read_parquet(there / "files.parquet")
    who = dict(zip(files["path"], files["group"]))
    found = {
        r["photo"]: r for r in read_lines(folder / f"runs/{run}/{part}/detect.jsonl")
    }
    rows = []
    with open(there / f"labels-{part}.csv", newline="") as lines:
        labels = [row for row in csv.DictReader(lines) if row["kind"] == "two"]
    for label in labels:
        if label["control"] or label["repeat"] != "0":
            continue
        photos = (("photo", "box"), ("other", "other_box"))
        birds = [bird_at(found[label[p]], label[box].split()) for p, box in photos]
        sizes = [np.sqrt(box_area(bird["head"])) for bird in birds if bird.get("head")]
        for question in ("keep", "sharper"):
            first, second = (label[f"{question}_{judge}"] for judge in JUDGES)
            if first == second and first in ("first", "second"):
                row = {"question": question, "who": who[label["photo"]]}
                row["sizes"] = max(sizes) / min(sizes) if len(sizes) == 2 else 1.0
                for letter in BASES:
                    one, two = map(placed_by(letter), ({"birds": [b]} for b in birds))
                    liked, other = (one, two) if first == "first" else (two, one)
                    row[letter] = float(liked < other)
                rows.append(row)
    return rows


def bird_at(row, box):
    """The bird that the judges were shown"""
    x1, y1, x2, y2 = map(float, box)

    def alike(bird):
        a1, b1, a2, b2 = map(float, corners(bird["bbox"]))
        wide, high = min(x2, a2) - max(x1, a1), min(y2, b2) - max(y1, b1)
        shared = max(wide, 0) * max(high, 0)
        return shared / ((x2 - x1) * (y2 - y1) + (a2 - a1) * (b2 - b1) - shared)

    best = max(row["birds"], key=alike)
    assert alike(best) > 0.5, f"another bird in {row['photo']}"
    return best


class Times:
    """The photos of a part, and nothing of what they show"""

    def __init__(self, part):
        self.photos = listed(part)


def expected(people, share=0.5, birds=0.8, alike=0.1):
    """Half of the 95% interval of a share, in points: four in five cases show birds, and those of one
    person are correlated by 0.1."""
    cases = birds * sum(people.values())
    if not cases:
        return float("nan")
    size = birds * sum(n * n for n in people.values()) / sum(people.values())
    variance = share * (1 - share) * (1 + alike * max(size - 1, 0)) / cases
    return 196 * np.sqrt(variance)


def luck(truth, width):
    """How often G is preferred on dev and the new part together and not less liked on the new part, if
    each has an interval of ± `width` points"""
    drawn = np.random.default_rng(1).normal(truth, width / 196, (100_000, 2))
    return np.mean((drawn.mean(axis=1) > 0.5) & (drawn[:, 1] >= 0.5))


# ── What is asked ────────────────────────────────────────────


class Second(Questions):
    """Of dev only the cases in which two rules differ. Of the sealed part also all pairs that the program
    joins, some that it cuts, and all series."""

    def __init__(self, folder, part, sealed=None):
        self.folder, self.part = folder, part
        self.sealed = part != "dev" if sealed is None else sealed
        self.choices = Choices(folder, part)
        self.facts = self.choices.facts
        self.photos = self.facts.photos
        self.controls_of = CONTROLS["sealed" if self.sealed else "dev"]

    def lists(self):
        two, more = defaultdict(list), defaultdict(list)
        if self.sealed:
            for source in ("flickr", "pairs"):
                for pair in neighbours(self.facts, source):
                    pause = self.pause(*pair)
                    joined = self.choices.program.joined(*pair)
                    if joined:
                        two[f"{source} to 2 s"].append(pair)
                    elif source == "flickr":
                        when = "2 to 5 s" if pause <= 5 else "5 to 30 s"
                        two["flickr " + (when if pause <= 30 else "longer")].append(
                            pair
                        )
            for names in map(tuple, self.choices.series("commons")):
                if len(names) == 2:
                    two["commons two"].append(names)
                else:
                    more["commons"].append(names)
            for names in map(tuple, self.choices.series("flickr")):
                if len(names) > 2:
                    more["flickr"].append(names)
        there = {pair for pairs in two.values() for pair in pairs}
        for pair, source in self.choices.pairs().items():
            if pair not in there:
                two[f"choice {source}"].append(pair)
        return {"two": dict(two), "more": dict(more)}

    def spare_series(self, used):
        """Three to six shots in a row, a minute apart at most, that no question shows."""
        slow = computed(self.facts, Rules.of("gap=60,zoom=1,turned=0"), own=False)
        by, found = defaultdict(list), []
        for name, photo in self.photos.items():
            if photo["source"] == "flickr" and photo["bird_word"]:
                by[slow[name].series].append(name)
        for names in by.values():
            row = []
            for name in [*self.choices.by_time(names), None]:
                if name and name not in used and self.facts.found[name].get("birds"):
                    row.append(name)
                    continue
                if len(row) > 2:
                    found.append(tuple(row[: 3 + number("spare", *row) % 4]))
                row = []
        return by_hash(found, "spare")[::-1]

    def for_control(self, control, fresh):
        """A shot that is blurred on purpose has to be sharp before."""
        if "blurred" in control:
            for name in reversed(fresh):
                if self.choices.program.users[name].sharp:
                    fresh.remove(name)
                    return name
        return fresh.pop()

    def all(self):
        lists, quotas = self.lists(), dict(CUT)
        more = [
            item
            for stratum, population in lists["more"].items()
            for item in self.drawn("more", stratum, population, len(population))
        ]
        while True:  # ever fewer of the pairs that are cut, until they fit
            two = [
                item
                for stratum, population in lists["two"].items()
                for item in self.drawn(
                    "two", stratum, population, quotas.get(stratum, len(population))
                )
            ]
            used = {name for item in more + two for name in item["shots"]}
            spare = self.spare_series(used)
            used |= {name for shots in spare for name in shots}
            items = [*more, *two, *self.controls(used, spare)]
            made = arranged(items + again(items))
            if len(made) <= SHEETS:
                break
            if max(quotas.values()) <= LEAST:
                raise SystemExit(f"{len(made)} sheets are too many")
            quotas[max(quotas, key=quotas.get)] -= 5
        for kind in lists:
            for stratum, population in sorted(lists[kind].items()):
                some = sum((i["kind"], i["stratum"]) == (kind, stratum) for i in items)
                print(f"  {kind}, {stratum}: {some} of {len(population)}")
        return made


def person(options):
    label.person(options, Second(options.dir, options.part))


def sheets(options):
    asking = Second(options.dir, options.part)
    made = asking.all()
    label.write_sheets(asking, made, options)
    places = defaultdict(list)
    for k, items in enumerate(made):
        for item in items:
            places[item["name"]].append(k)
    far = min(max(at) - min(at) for at in places.values() if len(at) > 1)
    print(f"What is asked twice lies at least {far} sheets apart.")


# ── Question 1: which shot is kept? ──────────────────────────


def known_people():
    """Those whose photos chose, in ../sharpness, that the middle of a head is measured"""
    with open(HERE / "labels/known-people.csv", newline="") as lines:
        return {row["who"] for row in csv.DictReader(lines) if row["sharpness"] == "1"}


def preferences(labels, choices, letter, base="A", judges=JUDGES):
    """A row for each judge of each case: how far the judge keeps the shot of `base` rather than the other, and
    whether the judge throws away the one or the other."""
    by_pair = {frozenset(row["shots"]): row for row in asked(labels, "two")}
    without = known_people() if letter == "C" else ()
    rows = []
    for alternative, source, first, other in choices.cases[base]:
        who = choices.facts.photos[first]["who"]
        if alternative != letter or who in without:
            continue
        row = by_pair.get(frozenset((first, other)))
        if row is None:
            raise SystemExit(f"nobody was asked about {first} and {other}")
        for judge in judges:
            best, no = (
                {row["shots"][i] for i in letters(row.get(f"{q}_{judge}") or "")}
                for q in ("best", "reject")
            )
            # Shots of `commons` may lie far apart in time; there a judge says whether they are alike.
            alike = source != "commons" or row.get(f"one_{judge}") == "yes"
            if row.get(f"bird_{judge}") == "yes" and best and alike:
                score = 0.5 * (1 + (first in best) - (other in best))
                group = False
                if letter == "B":
                    group = choices.few_pixels(other)
                elif letter + base == "GA":
                    group = choices.judges_the_largest("A", first)
                    group &= choices.judges_the_largest("G", other)
                rows.append((score, first in no, other in no, who, source, group))
    return rows


def preferred(rows):
    """The share in which the shot of A or G is kept, 50% if it makes no difference"""
    return Share([r[0] for r in rows], np.ones(len(rows)), [r[3] for r in rows])


def spoilt(rows):
    """How many more of the shots of A or G than of the other's are thrown away"""
    each, who = np.ones(len(rows)), [r[3] for r in rows]
    ours, others = (Share([r[k] for r in rows], each, who) for k in (1, 2))
    return ours.minus(others)


def decision(letter, base, both, new, spoilt_both, spoilt_new, marked, marked_new):
    """What PLAN.md does about an alternative to `base`: `both` is the preference for the shot of `base` on
    dev and the new part together, `new` that on the new part alone; `marked` says by how much more often
    the shots that people marked, and those that the photographer finished, rank higher with `base`."""
    ahead = both.low > 0.5
    behind = both.high < 0.5 and new.value <= 0.5
    dirtier = spoilt_both[1] > 0 and spoilt_new[0] >= 0
    cleaner = spoilt_both[2] < 0
    stays = f"{base} stays" + ("" if ahead or cleaner else ", undecided")
    if any(low > 0 for _, low, _ in marked):
        return f"{base} stays: people's own choices rank clearly lower"
    if letter == "B" and dirtier and not ahead:
        return f"replaces {base}: fewer spoilt shots"
    if cleaner:
        return stays
    if behind:
        return f"replaces {base}: better"
    if letter == "G" and both.value < 0.5 and new.value <= 0.5:
        return f"replaces {base}: preferred, but not clearly"
    pleases = letter != "E" or all(gap[0] <= 0 for gap in marked_new)
    if letter in SIMPLER and both.value <= 0.5 and pleases:
        return f"replaces {base}: simpler and no worse"
    return stays


def question_1(report, dev, new, marks):
    """`dev`, `new` and `marks` are (labels, choices), the last ones of dev and the new part together for
    the shots that people marked. G comes first; what remains of A and G is held against the others."""
    says, share = against(report, dev, new, marks, "G", "A", True)
    base = "G" if "replaces" in says else "A"
    print(f"Question 1, G against A: {says}")
    verdicts = {}
    for letter in ALTERNATIVES:
        for one in BASES:
            if letter != "G":
                found = against(report, dev, new, marks, letter, one, one == base)
                if one == base:
                    verdicts[letter] = found
    passed = [letter for letter, (says, _) in verdicts.items() if "replaces" in says]
    best = min(passed, key=lambda letter: verdicts[letter][1], default=base)
    print(f"Question 1: {best} chooses the shot from now on")
    return best


def against(report, dev, new, marks, letter, base, counts):
    """What the plan does about `letter`, and the preference for `base`. Only if it `counts` is it shown
    beside the numbers."""
    report.head(f"1. {base} against {letter}, {ALTERNATIVES[letter]}")
    rows = {
        part: preferences(*of, letter, base) for part, of in (("dev", dev), (NEW, new))
    }
    rows["both"] = rows["dev"] + rows[NEW]
    shares = {part: preferred(some) for part, some in rows.items()}
    spoilts = {part: spoilt(some) for part, some in rows.items()}
    marked, marked_new = (
        [higher(*of, source, base, letter) for source in OWN] for of in (marks, new)
    )
    says = decision(
        letter,
        base,
        shares["both"],
        shares[NEW],
        spoilts["both"],
        spoilts[NEW],
        marked,
        marked_new,
    )
    kept = f"the shot of {base} is kept"
    for part in ("both", "dev", NEW):
        note = says if part == "both" and counts else ""
        report.add(kept, part, shares[part], note)
        report.add(f"spoilt, {base} − {letter}", part, spoilts[part])
    for gaps, part in ((marked, "both"), (marked_new, NEW)):
        for source, gap in zip(OWN, gaps):
            what = f"{source}: stands above another, {base} − {letter}"
            report.add(what, part, gap)
    groups = {
        source: [row for row in rows["both"] if row[4] == source]
        for source in ("flickr", "pairs", "commons")
    }
    split = {
        "BA": ("both of few pixels", "only that of A"),  # which always has few
        "GA": ("both judge the largest bird", "one judges another"),
    }
    for group, names in enumerate(split.get(letter + base, ())):
        groups[names] = [row for row in rows["both"] if row[5] != bool(group)]
    for judge in JUDGES:
        groups[f"judge {judge}"] = [
            row
            for labels, choices in (dev, new)
            for row in preferences(labels, choices, letter, base, [judge])
        ]
    for group, some in groups.items():
        report.add(kept, "both", preferred(some), "", group)
    return says, shares["both"].value


def higher(labels, choices, source, base, letter):
    """By how much more often a marked or finished shot stands above another with `base`"""
    first, other = (rank_of_marked(labels, choices, source, x) for x in (base, letter))
    return first.minus(other)


def rank_of_marked(labels, choices, source, letter):
    """How often a shot that people marked or finished stands above another"""
    order = choices.orders[letter][1]
    return kept_share(
        marked_series(source, labels, choices.facts),
        choices.program.own,
        choices.facts,
        lambda kept, others: above(order, kept, others),
    )


def after(options):
    """By how much more often a shot that people marked or finished stands above another with A than with
    G, in each open part, and without the people whose photos ../sharpness used"""
    out, known = Report(), known_people()
    every = f"dev+{FIRST_ROUND}+{NEW}"
    for part in ("dev", FIRST_ROUND, NEW, f"dev+{NEW}", every):
        out.head(f"{part}: A − G")
        labels, choices = read_labels(part, options.labels), Choices(options.dir, part)
        fewer = [row for row in labels if row["who"] not in known]
        for people, some in (("all", labels), ("not known to ../sharpness", fewer)):
            out.add(f"{OWN[0]}, A", people, rank_of_marked(some, choices, OWN[0], "A"))
            out.add(OWN[0], people, higher(some, choices, OWN[0], "A", "G"))
        if any(p["source"] == OWN[1] for p in choices.facts.photos.values()):
            out.add(OWN[1], "all", higher(labels, choices, OWN[1], "A", "G"))
    out.print()
    out.save(options.labels / f"after-{NEW}.csv")


# ── Question 2: how long may a pause be? ─────────────────────


def question_2(report, labels, facts, variants):
    """`variants`: seconds → the program with that pause"""
    report.head(f"2. The pause, {FIRST_ROUND} and {NEW}")
    rows = pair_answers(labels, ("flickr", "pairs"))
    passed = []
    for seconds, variant in sorted(variants.items()):
        name = f"{seconds} s"
        joined, _ = wrongly(rows, variant)
        parts = {
            source: wrongly(
                [r for r in rows if r["stratum"].startswith(source)], variant
            )
            for source in ("flickr", "pairs")
        }
        gap = apart_by(*(parts[source][0] for source in ("flickr", "pairs")))
        differ = gap[1] > 0 or gap[2] < 0
        decides = parts["flickr"][0] if differ else joined
        says = side(decides.low, decides.high, 0.10, False)
        if says == "passes":
            passed.append(seconds)
        report.add("wrongly joined", name, joined, "" if differ else says)
        for source, (share, _) in parts.items():
            note = says if differ and source == "flickr" else ""
            report.add("wrongly joined", name, share, note, source)
        report.add("wrongly joined, flickr − pairs", name, gap)
        for part in (FIRST_ROUND, NEW):
            some = [r for r in rows if facts.photos[r["shots"][0]]["part"] == part]
            report.add("wrongly joined", name, wrongly(some, variant)[0], "", part)
        # These photos have whole seconds. Of pauses noted as 2 s, half are longer than 2 s.
        exact = [
            r | {"weight": r["weight"] * (0.5 if noted(r, facts) == seconds else 1.0)}
            for r in rows
        ]
        share = wrongly(exact, variant)[0]
        report.add("wrongly joined, reckoned for exact times", name, share)
    for pause in range(6):
        some = [r for r in rows if noted(r, facts) == pause]
        report.add("one does not do for both", f"noted as {pause} s", apart(some))
    print(
        f"Question 2: {max(passed)} s"
        if passed
        else "Question 2: none passes, 2 s stays"
    )
    return max(passed, default=2)


def noted(row, facts):
    first, second = (facts.photos[name]["when"] for name in row["shots"])
    return (second - first).total_seconds()


# ── Questions 3 and 4: what to expect ────────────────────────


def spoilt_series(labels, places):
    """(shots of one of the program's series, those that a judge throws away), weight, who. A series of two
    comes from the questions about two shots, a longer one from those about more, so that none counts twice."""
    rows = []
    for (shots, no, _, kind), weight, who, *_ in judged_series(labels):
        if places[shots[0]].series[0] == "archive":
            continue
        some = [
            (names, no & set(names))
            for names in together(shots, places)
            if len(names) > 1 and (places[names[0]].of > 2) == (kind == "more")
        ]
        rows.append(((some,), weight, who))
    return rows


def question_3(report, title, labels, choices):
    facts, program = choices.facts, choices.program
    report.head(f"3. The kept shot, {title}")
    rows = spoilt_series(labels, program.users)

    def keeps(letter, only_mixed):
        def scores_of(some):
            return [
                float(choices.kept(letter, names) in no and len(no) < len(names))
                for names, no in some
                if not only_mixed or 0 < len(no) < len(names)
            ]

        return over_series(rows, scores_of)

    mixed, every = "of series with a spoilt and a good shot", "of all series"
    for letter in ("A", *ALTERNATIVES):
        for group in (mixed, every):
            share = keeps(letter, group == mixed)
            report.add(f"a spoilt shot is kept, {group}", letter, share)
    share = over_series(
        rows, lambda some: [float(0 < len(no) < len(names)) for names, no in some]
    )
    report.add("a series has a spoilt and a good shot", "labels", share)
    for source in OWN:
        marked = marked_series(source, labels, facts)
        for letter in ("A", *ALTERNATIVES):
            order = choices.orders[letter][1]
            share = rank_of_marked(labels, choices, source, letter)
            says = side(share.low, share.high, 0.5, True) if letter == "A" else ""
            report.add(f"{source}: stands above another", letter, share, says)
            share = kept_share(
                marked,
                program.own,
                facts,
                lambda k, o, order=order: leader(k + o, order, facts) in k,
            )
            report.add(f"{source}: comes first", letter, share)
        share = kept_share(marked, program.own, facts, lambda k, o: len(k) / len(k + o))
        report.add(f"{source}: comes first", "a random shot", share)


def question_4(report, title, labels, facts, variants):
    report.head(f"4. Whole outings, {title}")
    names = [n for n, photo in facts.photos.items() if photo["source"] == "flickr"]
    who = [facts.photos[n]["who"] for n in names]
    for seconds, variant in sorted(variants.items(), reverse=True):
        firsts = [variant.users[n].rank == 1 for n in names]
        left = Share(firsts, np.ones(len(names)), who)
        joined, cut = wrongly(pair_answers(labels, ("flickr",)), variant)
        for what, share in {
            "photos left, one of each series": left,
            "wrongly joined": joined,
            "wrongly cut": cut,
        }.items():
            report.add(what, f"{seconds} s", share)


def report(options):
    if not options.open:
        raise SystemExit(f"{NEW} is sealed. --open shows it, once")
    out, folder, parts = Report(), options.dir, f"{FIRST_ROUND}+{NEW}"
    # Which marked shots of dev are one series, the judges of the first round said.
    marks = f"dev+{NEW}"
    labels = {
        part: read_labels(name, options.labels)
        for part, name in {"dev": "dev-2", NEW: NEW, parts: parts, marks: marks}.items()
    }
    choices = {part: Choices(folder, part) for part in labels}
    options.part, options.variants = NEW, [PROGRAM]
    note_opening(NEW, options)
    question_1(out, *((labels[part], choices[part]) for part in ("dev", NEW, marks)))
    shorter = {
        part: Choices(folder, part, choices[part].facts, gap=1) for part in (NEW, parts)
    }
    pauses = {
        part: {2: choices[part].program, 1: shorter[part].program} for part in shorter
    }
    pause = question_2(out, labels[parts], choices[parts].facts, pauses[parts])
    for part, by_pause in pauses.items():
        title = part.replace("+", " and ")
        question_3(out, title, labels[part], choices[part])
        if pause == 1:
            question_3(out, f"{title}, 1 s", labels[part], shorter[part])
        question_4(out, title, labels[part], choices[part].facts, by_pause)
    for part in ("dev", NEW):
        print(f"\n## The judges on {part}")
        agreement(labels[part])
    out.print()
    out.save(options.labels / f"results-{NEW}-{PROGRAM}.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    steps = {f.__name__: f for f in (known, cases, sheets, person, report, after)}
    parser.add_argument("step", choices=steps)
    parser.add_argument("dir", type=Path)
    parser.add_argument("sharpness", type=Path, nargs="?", help="for `known`")
    parser.add_argument("--part", choices=PARTS, default=NEW)
    parser.add_argument("--labels", type=Path, default=HERE / "labels")
    parser.add_argument("--open", action="store_true", help="show the sealed part")
    options = parser.parse_args()
    options.name = "dev-2" if options.part == "dev" else options.part
    return steps[options.step](options)


if __name__ == "__main__":
    sys.exit(main())
