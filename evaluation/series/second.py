# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "pillow", "polars", "scipy"]
# ///
"""The second round of PLAN.md: which rule keeps the better shot, and what to expect of the merged program.

    alias second="uv run --with-requirements second.py python -I second.py"
    second cases DIR --part dev       how often each alternative keeps another shot than the program
    second sheets DIR --part dev      these cases; the key is DIR/labels/keys/dev-2.csv
    second sheets DIR --part test-2   all that is asked of the sealed part
    second person DIR --part dev      a page with fewer of the questions, for a person
    second report DIR --open          every number, and what follows from it by the plan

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
    by_rank,
    computed,
    judged_series,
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
    side,
    together,
    wrongly,
)

FACTS, PROGRAM = "facts-2", "merged"  # the names of the runs
# The merged program, as score.py describes it.
RULES = "gap=2,zoom=0.5,turned=0,area=0,smallest=0"
ALTERNATIVES = {
    "B": "small heads last",
    "C": "the whole head measured",
    "D": "heads not first",
    "E": "the first shot",
    "F": "PaQ-2-PiQ",
}
CHANGES = {"B": "smallest=32", "C": "judged=whole", "D": "head_first=0"}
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

    @cached_property
    def cases(self):
        """(alternative, source, the shot that the program keeps, the other's) where these differ. Of F
        only in series of two, where asking about it costs no further question."""
        found = []
        for source in ("flickr", "pairs", "commons"):
            for names in self.series(source):
                first = self.kept("A", names)
                for letter in ALTERNATIVES:
                    if letter == "F" and len(names) > 2:
                        continue
                    if (other := self.kept(letter, names)) != first:
                        found.append((letter, source, first, other))
        return found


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
    print("| | another shot is kept | people | flickr | pairs | commons | expected |")
    print("|---|---|---|---|---|---|---|")
    for letter, what in ALTERNATIVES.items():
        some = [case for case in choices.cases if case[0] == letter]
        people = Counter(who[first] for _, _, first, _ in some)
        by = Counter(source for _, source, _, _ in some)
        print(
            f"| {letter}, {what} | {len(some)} | {len(people)} | {by['flickr']} | {by['pairs']}"
            f" | {by['commons']} | ±{expected(people):.0f} |"
        )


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
        for _, source, first, other in self.choices.cases:
            pair = tuple(self.choices.by_time([first, other]))
            if pair not in there:
                two[f"choice {source}"].append(pair)
                there.add(pair)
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


def preferences(labels, choices, letter, judges=JUDGES):
    """A row for each judge of each case: how far he keeps the program's shot rather than the other, and
    whether he throws away the one or the other."""
    by_pair = {frozenset(row["shots"]): row for row in asked(labels, "two")}
    without = known_people() if letter == "C" else ()
    rows = []
    for alternative, source, first, other in choices.cases:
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
                few = choices.few_pixels(other)
                rows.append((score, first in no, other in no, who, source, few))
    return rows


def preferred(rows):
    """The share in which the program's shot is kept, 50% if it makes no difference"""
    return Share([r[0] for r in rows], np.ones(len(rows)), [r[3] for r in rows])


def spoilt(rows):
    """How many more of the program's shots than of the other's are thrown away"""
    each, who = np.ones(len(rows)), [r[3] for r in rows]
    ours, others = (Share([r[k] for r in rows], each, who) for k in (1, 2))
    return ours.minus(others)


def decision(letter, both, new, spoilt_both, spoilt_new, marked=()):
    """What PLAN.md does about an alternative: `both` is the preference for the program's shot on dev and the
    new part together, `new` that on the new part alone, `marked` by how much more often the shots that
    people marked or finished rank higher with the program."""
    ahead = both.low > 0.5
    behind = both.high < 0.5 and new.value <= 0.5
    dirtier = spoilt_both[1] > 0 and spoilt_new[0] >= 0
    cleaner = spoilt_both[2] < 0
    if letter == "B" and dirtier and not ahead:
        return "replaces A: fewer spoilt shots"
    if behind and not cleaner:
        return "replaces A: better"
    pleases = letter != "E" or all(gap <= 0 for gap in marked)
    if letter in SIMPLER and both.value <= 0.5 and not cleaner and pleases:
        return "replaces A: simpler and no worse"
    return "A stays" + ("" if ahead or cleaner else ", undecided")


def question_1(report, dev, new):
    """`dev` and `new` are (labels, choices)."""
    verdicts = {}
    for letter, what in ALTERNATIVES.items():
        report.head(f"1. The program against {letter}, {what}")
        rows = {"dev": preferences(*dev, letter), NEW: preferences(*new, letter)}
        rows["both"] = rows["dev"] + rows[NEW]
        shares = {part: preferred(some) for part, some in rows.items()}
        spoilts = {part: spoilt(some) for part, some in rows.items()}
        marked = [stands(*new, s, "A") - stands(*new, s, letter) for s in OWN]
        says = decision(
            letter, shares["both"], shares[NEW], spoilts["both"], spoilts[NEW], marked
        )
        verdicts[letter] = says, shares["both"].value
        for part in ("both", "dev", NEW):
            note = says if part == "both" else ""
            report.add("the program's shot is kept", part, shares[part], note)
            report.add("spoilt, program − other", part, spoilts[part])
        for source in ("flickr", "pairs", "commons"):
            some = [row for row in rows["both"] if row[4] == source]
            report.add(
                "the program's shot is kept", "both", preferred(some), "", source
            )
        if letter == "B":
            few = [row[5] for row in rows["both"]]
            groups = {"both of few pixels": True, "only the program's": False}
            for group, both_few in groups.items():
                some = [r for r, few in zip(rows["both"], few) if few == both_few]
                share = preferred(some)
                report.add("the program's shot is kept", "both", share, "", group)
        for judge in JUDGES:
            some = [
                row
                for labels, choices in (dev, new)
                for row in preferences(labels, choices, letter, [judge])
            ]
            group = f"judge {judge}"
            report.add("the program's shot is kept", "both", preferred(some), "", group)
    passed = [letter for letter, (says, _) in verdicts.items() if "replaces" in says]
    best = min(passed, key=lambda letter: verdicts[letter][1], default="A")
    print(f"Question 1: {best} chooses the shot from now on")


def rank_of_marked(labels, choices, source, letter):
    """How often a shot that people marked or finished stands above another"""
    order = choices.orders[letter][1]
    return kept_share(
        marked_series(source, labels, choices.facts),
        choices.program.own,
        choices.facts,
        lambda kept, others: above(order, kept, others),
    )


def stands(labels, choices, source, letter):
    return rank_of_marked(labels, choices, source, letter).value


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
    labels = {
        part: read_labels(name, options.labels)
        for part, name in {"dev": "dev-2", NEW: NEW, parts: parts}.items()
    }
    choices = {part: Choices(folder, part) for part in labels}
    options.part, options.variants = NEW, [PROGRAM]
    note_opening(NEW, options)
    question_1(out, *((labels[part], choices[part]) for part in ("dev", NEW)))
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
    steps = {f.__name__: f for f in (cases, sheets, person, report)}
    parser.add_argument("step", choices=steps)
    parser.add_argument("dir", type=Path)
    parser.add_argument("--part", choices=PARTS, default=NEW)
    parser.add_argument("--labels", type=Path, default=HERE / "labels")
    parser.add_argument("--open", action="store_true", help="show the sealed part")
    options = parser.parse_args()
    options.name = "dev-2" if options.part == "dev" else options.part
    return steps[options.step](options)


if __name__ == "__main__":
    sys.exit(main())
