# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "pillow", "polars", "scipy"]
# ///
"""Every number of PLAN.md: beaker's series, order and stars against the labels, with 95% intervals.

    alias score="uv run --with-requirements score.py python -I score.py"
    score run DIR --part dev --variant now --beaker FILE   ask the program; goes on where it stopped
    score facts DIR --part dev --beaker FILE               what its rules know of each photo, from a
                                                           program built with facts.patch
    score run DIR ... --facts facts-2 --lines              the same from stored facts, which takes seconds
    score check DIR --part dev                             the rules below against the program's answers
    score fit DIR                                          thresholds of the alternatives, on dev
    score constants DIR --variant now [--rules RULES]      each constant off, halved, doubled, on dev
    score report DIR --part dev --variants now gap=10 [--rules RULES] [--open]
    score expect DIR --part dev                            how wide the intervals will be

The program of `facts` is built from the commit that facts.patch names: git apply facts.patch, cargo build. The
facts are kept in DIR/runs/FACTS/PART, by default of the first round; second.py is the second round. The program of today
follows --rules gap=2,zoom=0.5,turned=0,area=0,smallest=0,detail=1.
DIR holds photos/ from fetch.py. The program's answers are kept in DIR/runs/VARIANT/PART, so that metrics
can change without asking again. A variant is the name of a run, or changes to the rules, such as
"gap=10,zoom=0.2", which are computed from the facts. --rules says by which rules the first variant works,
if not by those of the program that the evaluation began with; the alternatives differ from these in one
thing each. `report` compares the others with the first, photo by photo. It shows a sealed part only with
--open, and the first time adds a line to OPENED.md.
"""

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass, fields, replace
from functools import partial
from pathlib import Path
from statistics import median

import numpy as np
import polars as pl
from PIL import Image, ImageStat
from scipy.stats import beta

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fetch import PARTS, dhash  # noqa: E402

TIMES = 4000  # resamples
# As users have them, one folder per outing, and with a folder for each series that is known already.
AS_USERS = ["flickr", "pairs", "framing", "zebras", "archive"]
OF_ITS_OWN = ["commons", "archive"]
NO_PAUSE = 1_000_000
JUDGES = ["1", "2"]
PERSON = "person"
FEW = 30  # people; fewer give no verdict
NAN = float("nan")


# ── Asking the program ───────────────────────────────────────


def listed(part):
    """The photos of a part by name, each with its time, in the order of their names within a set.
    `dev+test-1` are two parts at once, here and wherever a part is named."""
    rows = pl.read_parquet(HERE / "files.parquet")
    rows = rows.filter(pl.col("part").is_in(part.split("+"))).to_dicts()
    for row in rows:
        row["when"] = dt.datetime.fromisoformat(row["taken"])
    return {row["id"]: row for row in rows}


def read_lines(path):
    with open(path) as lines:
        rows = [json.loads(line) for line in lines]
    for row in rows:
        if "series" in row:  # the program before docs/guide/json.md
            row["cull"] = {k: row.pop(k) for k in ("series", "rank", "of", "keep")}
            judged = row.pop("sharpness", None)
            row["birds"] = [{"sharpness": judged}] if judged else []
    return rows


def ask(options, arguments, where, out):
    """Keeps the program's answers about the photos below `where` in `out`, which is there only once all
    have been answered. Four programs of one thread each do more than one with four, and say the same."""
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    folders, asked = sorted(map(str, where.iterdir())), []
    for k in range(options.workers):
        some = folders[k :: options.workers]
        if some:
            command = [
                "nice",
                str(options.beaker),
                *arguments,
                *some,
                "--json",
                "--permissive",
            ]
            command += ["--threads", "1", "--device", "cpu"]
            answers = open(out.with_suffix(f".{k}"), "w+")
            asked.append((subprocess.Popen(command, stdout=answers), answers))
    failed = [program.wait() for program, _ in asked]
    if any(failed):
        raise SystemExit(f"{options.beaker} failed: {failed}")
    unfinished = out.with_suffix(".unfinished")
    with open(unfinished, "w") as all_answers:
        for k, (_, answers) in enumerate(asked):
            answers.seek(0)
            all_answers.write(answers.read())
            out.with_suffix(f".{k}").unlink()
    rows = read_lines(unfinished)
    print(
        f"{out}: {len(rows)} photos, {sum('error' in r for r in rows)} failed",
        flush=True,
    )
    unfinished.rename(out)


def ask_again(options, arguments, known, where, out):
    """The program's answers from the stored ones of `detect`, as if the photos were below `where`"""
    if out.exists():
        return
    files = {path.stem: str(path) for path in sorted(where.glob("*/*.jpg"))}
    rows = [
        row | {"photo": files[Path(row["photo"]).stem]} for row in read_lines(known)
    ]
    # As the program reads them: by the arguments, which are the folders, then by name
    rows.sort(key=lambda row: row["photo"])
    command = ["nice", str(options.beaker), *arguments, "--json", "--threads", "1", "-"]
    text = "".join(json.dumps(row) + "\n" for row in rows)
    told = subprocess.run(command, input=text, capture_output=True, text=True)
    if len(told.stdout.splitlines()) != len(rows):
        raise SystemExit(f"{options.beaker} failed: {told.stderr[-300:]}")
    out.write_text(told.stdout)
    print(f"{out}: {len(rows)} photos", flush=True)


def own_folders(folder, part, source, photos):
    """The same files again, with a folder for each series; links that take no space."""
    top = folder / "links" / part / source
    for name, photo in photos.items():
        if photo["source"] == source:
            one = top / (photo["series"] or photo["set"]) / f"{name}.jpg"
            one.parent.mkdir(parents=True, exist_ok=True)
            if not one.exists():
                os.link(
                    folder / f"photos/{part}/{source}/{photo['set']}/{name}.jpg", one
                )
    return top


def run(options):
    folder, part = options.dir.resolve(), options.part
    photos = listed(part)
    out = folder / "runs" / options.variant / part
    out.mkdir(parents=True, exist_ok=True)
    program = hashlib.sha256(options.beaker.read_bytes()).hexdigest()
    about = {
        "program": program,
        "commit": commit("beaker", "beaker-cli"),
        "options": options.option,
    }
    note = out / "run.json"
    if note.exists() and json.loads(note.read_text())["program"] != program:
        raise SystemExit(f"{out} holds the answers of another program; delete it first")
    note.write_text(json.dumps(about) + "\n")
    sources = sources_of(photos, options)
    ways = [("", AS_USERS, []), ("-own", OF_ITS_OWN, ["--gap", str(NO_PAUSE)])]
    for suffix, some, gap in ways:
        for source in (source for source in some if source in sources):
            where = folder / "photos" / part / source
            if suffix:
                where = own_folders(folder, part, source, photos)
            arguments = ["cull", *options.option, *gap]
            to = out / f"{source}{suffix}.jsonl"
            if options.lines:
                known = (
                    folder / "runs" / options.facts / part / f"{source}-detect.jsonl"
                )
                ask_again(options, arguments, known, where, to)
            else:
                ask(options, arguments, where, to)


def sources_of(photos, options):
    there = {photo["source"] for photo in photos.values()}
    return there & set(options.sources or there)


def facts(options):
    folder, part = options.dir.resolve(), options.part
    photos = listed(part)
    out = folder / "runs" / options.facts / part
    for source in sorted(sources_of(photos, options)):
        where = folder / "photos" / part / source
        ask(options, ["detect"], where, out / f"{source}-detect.jsonl")
        if source not in ("framing", "zebras"):  # which nobody chooses from
            ask(options, ["quality"], where, out / f"{source}-quality.jsonl")
    looks = out / "looks.jsonl"
    if not looks.exists():
        with open(looks.with_suffix(".unfinished"), "w") as lines:
            for name, p in photos.items():
                path = folder / f"photos/{part}/{p['source']}/{p['set']}/{name}.jpg"
                with Image.open(path) as image:
                    image.draft("L", (160, 160))
                    light = ImageStat.Stat(image.convert("L")).mean[0]
                look = {"id": name, "hash": dhash(path).hex(), "light": light}
                lines.write(json.dumps(look) + "\n")
        looks.with_suffix(".unfinished").rename(looks)


def commit(*paths):
    """The last one that changed any of `paths`"""
    command = ["git", "-C", HERE.parents[1], "log", "-1", "--format=%h", "--"]
    told = subprocess.run([*command, *paths], capture_output=True, text=True)
    return told.stdout.strip()


# ── The rules once more ──────────────────────────────────────
# Written after beaker/src/series.rs and cull.rs, to try variants without running the detector again.
# `check` compares them with the program on every photo. The final numbers come from the program.


@dataclass(frozen=True)
class Rules:
    """By default those of the program that the evaluation began with, and that the questions were
    drawn by."""

    gap: float = 5.0  # seconds; below 0 nothing is joined
    zoom: float = 0.1
    turned: bool = True
    head_first: bool = True
    smallest: int = 32
    area: float = 0.25
    # What the program measures, or "whole", the whole box of the head; "eye", "eye3" or "body". A head
    # stands in for an eye that is not found, a bird for its head.
    judged: str = "head"
    rhythm: float = (
        0.0  # ends a series above so many times the median of the ten pauses before it
    )
    alike: int = 256  # bits in which the pictures may differ
    # The most detail across the head is best, not the least blur: how many widths of an edge its box is
    # long and high.
    detail: bool = False

    @staticmethod
    def of(text):
        """`gap=10,zoom=0.2` as rules, or None if it is something else, such as the name of a run."""
        if "=" not in text:
            return None
        kinds = {f.name: type(f.default) for f in fields(Rules)}
        changes = dict(change.split("=") for change in text.split(",") if change)
        try:
            return Rules(
                **{
                    k: v in ("1", "True") if kinds[k] is bool else kinds[k](v)
                    for k, v in changes.items()
                }
            )
        except (KeyError, ValueError) as error:
            raise SystemExit(f"{text} does not name rules: {error}") from error


class Facts:
    """What the rules know of each photo of one part."""

    def __init__(self, folder, part, made="facts"):
        """`made` names the run of the program that says what is in the photos."""
        self.photos = listed(part)
        self.found, self.quality, self.looks = {}, {}, {}
        for one in part.split("+"):
            where = folder / "runs" / made / one
            for path in sorted(where.glob("*-detect.jsonl")):
                self.found |= {Path(r["photo"]).stem: r for r in read_lines(path)}
            for path in sorted(where.glob("*-quality.jsonl")):
                self.quality |= {Path(r["photo"]).stem: r for r in read_lines(path)}
            for look in read_lines(where / "looks.jsonl"):
                self.looks[look["id"]] = look | {"hash": int(look["hash"], 16)}

        # A round may do without a source, but not without a photo.
        def source(photo):
            return photo["part"], photo["source"]

        asked = {source(self.photos[name]) for name in self.found}
        self.photos = {n: p for n, p in self.photos.items() if source(p) in asked}
        if set(self.found) != set(self.photos):
            raise SystemExit(f"there are not facts of every photo in {part}")

    def alike(self, a, b):
        return (self.looks[a]["hash"] ^ self.looks[b]["hash"]).bit_count()

    def largest(self, name):
        """The share of the picture that its largest bird fills, 0 without a bird."""
        row = self.found[name]
        areas = [box_area(bird) for bird in row.get("birds", [])]
        return max(areas, default=0.0) / (row["width"] * row["height"])


def box_area(bird):
    x1, y1, x2, y2 = corners(bird["bbox"])
    return np.float32((x2 - x1) * (y2 - y1))


def corners(box):
    return [np.float32(box[k]) for k in ("x1", "y1", "x2", "y2")]


def detail_of(bird, judged):
    """How many widths of an edge fit across the head, or across a bird without one: the root of the area
    of its box by the width of its edges"""
    whole = bird["head"] if judged["part"] == "head" else bird
    return float(np.sqrt(box_area(whole)) * judged["resolved"] / judged["pixels"])


def judgement(row, rules):
    """What the rules make of a photo: something that sorts the better photo first, and whether its bird
    is sharp; None for the latter if there is nothing to judge."""
    birds = row.get("birds", [])
    largest = max((box_area(b) for b in birds), default=0)
    best = (3, 0.0), None
    for bird in birds:
        if box_area(bird) < largest * np.float32(rules.area):
            continue
        judged = bird.get("sharpness")
        if rules.judged in ("body", "whole"):
            judged = bird.get(f"{rules.judged}_sharpness")
        elif rules.judged != "head":
            eyes = [
                e for e in bird.get(f"{rules.judged}_sharpness") or [] if e is not None
            ]
            eyes = [e for e in eyes if e["pixels"] >= rules.smallest]
            judged = min(eyes, key=lambda e: e["blur"], default=judged)
        if judged is None:
            continue
        if judged["pixels"] < rules.smallest:
            place = (2, -judged["pixels"])
        else:
            bare = rules.head_first and judged["part"] == "bird"
            place = (
                int(bare),
                -detail_of(bird, judged) if rules.detail else judged["blur"],
            )
        if best[1] is None or place < best[0]:
            best = place, judged["verdict"] == "sharp"
    return best


def follows(a, b, pauses, facts, rules):
    """Whether shot `b`, the next in time, goes on with the series of `a`."""
    pause = (facts.photos[b]["when"] - facts.photos[a]["when"]).total_seconds()
    limit = rules.gap
    if rules.rhythm and pauses:
        # Many cameras note whole seconds only.
        limit = rules.rhythm * max(median(pauses[-10:]), 1.0)
    first, second = facts.found[a], facts.found[b]
    zooms = first.get("focal_mm"), second.get("focal_mm")
    if all(zooms):
        one, other = map(np.float32, zooms)
        if abs(one - other) > np.float32(rules.zoom) * max(one, other):
            return False
    upright = [r["height"] > r["width"] for r in (first, second)]
    if rules.turned and upright[0] != upright[1]:
        return False
    return pause <= limit and (rules.alike >= 256 or facts.alike(a, b) <= rules.alike)


def computed(facts, rules, own):
    """The program's answers as the rules above give them: photo → its place."""
    folders = defaultdict(list)
    for name in facts.found:  # in the order in which the program reads them
        photo = facts.photos[name]
        if photo["source"] in (OF_ITS_OWN if own else AS_USERS):
            one = photo["set"]
            if own:
                one = photo["series"] or one
            folders[photo["source"], one].append(name)
    if own and rules.gap >= 0:
        rules = replace(rules, gap=NO_PAUSE, rhythm=0.0, alike=256)
    places = {}
    for key, names in folders.items():
        names.sort(key=lambda name: facts.photos[name]["when"])
        series, pauses = [[names[0]]], []
        for a, b in zip(names, names[1:]):
            if follows(a, b, pauses, facts, rules):
                series[-1].append(b)
            else:
                series.append([b])
            whens = [facts.photos[n]["when"] for n in (a, b)]
            pauses.append((whens[1] - whens[0]).total_seconds())
        for one in series:
            judged = {name: judgement(facts.found[name], rules) for name in one}
            order = sorted(one, key=lambda name: judged[name][0])
            for k, name in enumerate(order):
                sharp = judged[name][1]
                stars = None if sharp is None else 1 if k else 5
                places[name] = Place((*key, one[0]), k + 1, len(one), stars, sharp)
    return places


# ── Answers ──────────────────────────────────────────────────


@dataclass(frozen=True)
class Place:
    series: tuple
    rank: int
    of: int
    stars: int | None  # 5 for a shot to keep, 1 for the rest, none without a bird
    sharp: bool | None  # whether the bird is


def read_run(folder, name, part, own, detail=False):
    """`detail` tells by what the program orders heads: how many edge widths fit across them, as it does
    today, or the width of their edges, as it did in both rounds"""

    def worse(bird):
        judged = bird["sharpness"]
        width = judged["pixels"] / judged["resolved"] if judged["resolved"] else 1e6
        return judged["part"] != "head", -detail_of(bird, judged) if detail else width

    places = {}
    for source in OF_ITS_OWN if own else AS_USERS:
        for one in part.split("+"):
            file = f"{source}{'-own' if own else ''}.jsonl"
            path = folder / "runs" / name / one / file
            for row in read_lines(path) if path.exists() else []:
                if "error" in row:
                    raise SystemExit(f"{name} failed on {row['photo']}: {row['error']}")
                birds = [bird for bird in row["birds"] if "sharpness" in bird]
                judged = [bird["sharpness"] for bird in sorted(birds, key=worse)]
                photo, cull = Path(row["photo"]), row["cull"]
                places[photo.stem] = Place(
                    # Several programs answered, and each counted its series from 1.
                    (source, one, photo.parent, cull["series"]),
                    cull["rank"],
                    cull["of"],
                    (5 if cull["keep"] else 1) if judged else None,
                    judged[0]["verdict"] == "sharp" if judged else None,
                )
    return places


class Variant:
    """The answers of the program, or of changed rules: `users` with a folder for each outing, `own` with
    one for each series that is known already."""

    def __init__(self, text, folder, part, facts, base=""):
        """Changes count from the rules `base`."""
        self.name = text
        rules = Rules.of(text) and Rules.of(f"{base},{text}")
        if rules:
            self.users, self.own = (
                computed(facts, rules, own) for own in (False, True)
            )
        else:
            self.users, self.own = (
                read_run(folder, text, part, own) for own in (False, True)
            )
        if not self.users:
            raise SystemExit(f"{text} was not run on {part}")

    def joined(self, a, b):
        return self.users[a].series == self.users[b].series


def check(options):
    """Compares series, order and stars of the rules above with those of the program."""
    facts = Facts(options.dir, options.part, options.facts)
    wrong = 0
    for own in (False, True):
        rules = Rules.of(options.rules) or Rules()
        ours = computed(facts, rules, own)
        theirs = read_run(options.dir, options.variant, options.part, own, rules.detail)

        def partition(places):
            by = defaultdict(set)
            for name, place in places.items():
                by[place.series].add(name)
            return {name: by[place.series] for name, place in places.items()}

        a, b = partition(ours), partition(theirs)
        ours = {name: place for name, place in ours.items() if name in theirs}
        assert set(ours) == set(theirs), "not the same photos"
        for name in ours:
            same = a[name] == b[name] and all(
                getattr(ours[name], what) == getattr(theirs[name], what)
                for what in ("rank", "stars", "sharp")
            )
            wrong += not same
        print(
            f"{'a folder per series' if own else 'as users'}: {len(ours)} photos in"
            f" {len({p.series for p in theirs.values()})} series"
        )
    print(f"{wrong} photos have another place")
    return int(wrong > 0)


# ── Labels ───────────────────────────────────────────────────


def read_labels(part, where=HERE / "labels"):
    """What label.py wrote: a row for each question, with the answers of each judge. Letters stand for
    the shots in the order of `shots`."""
    rows = []
    for one in part.split("+"):
        path = where / f"labels-{one}.csv"
        if not path.exists():
            raise SystemExit(f"{path.name} is missing; label.py writes it")
        with open(path, newline="") as lines:
            rows += csv.DictReader(lines)
    for row in rows:
        row["shots"] = row["shots"].split()
        row["weight"] = float(row["weight"] or 1)
    return rows


def asked(labels, kind):
    """No controls, and not the second time that something was asked."""
    return [
        r
        for r in labels
        if r["kind"] == kind and not r["control"] and r["repeat"] == "0"
    ]


def letters(text):
    return {ord(c) - ord("a") for c in text if c.isalpha()}


# ── Shares and their intervals ───────────────────────────────
# Every metric is a share: a sum over rows divided by another. `wins` and `tries` hold a number for each
# row, `who` whom the row belongs to. Whole people are drawn, the same ones for each variant.


def exact(share, count):
    """Clopper and Pearson's. Resampling cannot tell none in ten from none in a thousand."""
    hits = round(share * count)
    low = beta.ppf(0.025, hits, count - hits + 1) if hits else 0.0
    high = beta.ppf(0.975, hits + 1, count - hits) if hits < count else 1.0
    return float(low), float(high)


class Share:
    def __init__(self, wins, tries, who):
        wins, tries = np.asarray(wins, float), np.asarray(tries, float)
        self.rows = int((tries > 0).sum())
        names, index = np.unique(np.asarray(who, str), return_inverse=True)
        self.people = len(np.unique(index[tries > 0]))
        self.value = wins.sum() / tries.sum() if tries.sum() else NAN
        self.draws = np.full(TIMES, NAN)
        if not self.people:
            self.low = self.high = NAN
            return
        by_who = [np.bincount(index, v, len(names)) for v in (wins, tries)]
        rng = np.random.default_rng(
            1
        )  # so that shares of the same rows get the same draws
        drawn = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), TIMES)
        total = drawn @ by_who[1]
        np.divide(drawn @ by_who[0], total, out=self.draws, where=total > 0)
        self.low, self.high = np.nanpercentile(self.draws, [2.5, 97.5])
        if self.value in (0.0, 1.0):
            self.low, self.high = exact(self.value, self.people)

    def minus(self, other):
        gap = self.draws - other.draws
        gap = gap[np.isfinite(gap)]
        low, high = np.percentile(gap, [2.5, 97.5]) if len(gap) else (NAN, NAN)
        return self.value - other.value, low, high


class Report:
    def __init__(self):
        self.rows = []

    def head(self, text):
        self.rows.append({"head": text})

    def add(self, what, name, share, verdict="", group="all"):
        if isinstance(share, tuple):
            value, low, high = share
            rows = people = ""
        else:
            value, low, high = share.value, share.low, share.high
            rows, people = share.rows, share.people
            if group != "all" and people < FEW:
                verdict = "few people"
        about = {"what": what, "group": group, "variant": name, "value": value}
        about |= {"low": low, "high": high, "rows": rows, "people": people}
        self.rows.append(about | {"verdict": verdict})

    def print(self):
        def number(x):
            return "–" if not np.isfinite(x) else f"{100 * x:.1f}"

        for row in self.rows:
            if "head" in row:
                print(f"\n### {row['head']}\n")
                print("| | group | variant | % | 95% | answers | people | |")
                print("|---|---|---|---|---|---|---|---|")
                continue
            span = f"{number(row['low'])} to {number(row['high'])}"
            cells = [
                row["what"],
                row["group"],
                row["variant"],
                number(row["value"]),
                span,
            ]
            print(
                "| "
                + " | ".join(
                    map(str, [*cells, row["rows"], row["people"], row["verdict"]])
                )
                + " |"
            )

    def save(self, path):
        names = "question what group variant value low high rows people verdict".split()
        question = ""
        with open(path, "w", newline="") as lines:
            out = csv.DictWriter(lines, names, lineterminator="\n", restval="")
            out.writeheader()
            for row in self.rows:
                if "head" in row:
                    question = row["head"]
                    continue
                numbers = {k: f"{row[k]:.4f}" for k in ("value", "low", "high")}
                out.writerow(row | numbers | {"question": question})


def side(low, high, limit, above):
    """For a share that must stay below a limit, or with `above` stay above it: all of the interval
    decides."""
    if not np.isfinite([low, high]).all():
        return "no data"
    if low > limit:
        return "passes" if above else "fails"
    if high < limit:
        return "fails" if above else "passes"
    return "undecided"


# ── Groups of photos ─────────────────────────────────────────

PHONE = re.compile(
    r"iphone|ipad|ipod|galaxy|\bSM-|\bGT-|\bSCH-|\bSGH-|\bSPH-|nexus|pixel|\bhtc|nokia|lumia|motorola|\bmoto\b"
    r"|\bXT\d{3,4}|droid|xperia|\bpalm\b|blackberry|\bLG-|huawei|oneplus|\bmi \d|redmi|hero|desire",
    re.I,
)
CHANGEABLE = re.compile(
    r"\bEOS\b|digital rebel|kiss digital|\bNIKON D\d|\bNIKON Z|\bNIKON 1\b|\*ist|PENTAX K|\bK-?(?:[1357]\d?|x|r|m|100D|110D|10D|20D|200D|2000)\b"
    r"|DSLR|\bSLT-|\bILCE-|\bILCA-|\bNEX-|\bE-(?:\d{1,3}|M\d+|P\w*)\b|\bDMC-(?:G|L1|L10)|\bDC-(?:G|S)"
    r"|\bX-(?:T|E|Pro|H|M|A)\w*|FinePix ?S[1235] ?Pro|\bNX\d+|SIGMA SD|LEICA M|\bOM-|MAXXUM|DYNAX",
    re.I,
)


def camera(photo):
    name = photo["camera"] or ""
    if not name.strip():
        return "unknown"
    if CHANGEABLE.search(name):
        return "changeable lens"
    return "phone" if PHONE.search(name) else "compact"


DARK = 120  # mean brightness, of 255; the median of dev


def pause_group(seconds):
    if seconds <= 1:
        return "up to 1 s"
    return "to 5 s" if seconds <= 5 else "to 30 s" if seconds <= 30 else "longer"


def groups_of(names, facts):
    """The subgroups to which a pair or a series belongs."""
    photos = [facts.photos[n] for n in names]
    size = max(facts.largest(n) for n in names)
    birds = max(len(facts.found[n].get("birds", [])) for n in names)
    pauses = [
        (b["when"] - a["when"]).total_seconds() for a, b in zip(photos, photos[1:])
    ]
    light = np.mean([facts.looks[n]["light"] for n in names])
    long = (
        "2 shots" if len(names) == 2 else "3 to 5" if len(names) <= 5 else "more shots"
    )
    return [
        photos[0]["source"],
        "pause " + pause_group(max(pauses)),
        "no bird found"
        if not size
        else "bird below 2%"
        if size < 0.02
        else "bird above 2%",
        *(["one bird"] if birds == 1 else ["several birds"] if birds else []),
        camera(photos[0]),
        "dark" if light < DARK else "bright",
        long,
    ]


# ── Question 1: do series match what a person would call one? ──


def pair_answers(labels, strata, only_birds=True, judges=JUDGES):
    """A row for each judge who could tell, so that each counts half where they differ."""
    rows = []
    for label in asked(labels, "two"):
        if not label["stratum"].startswith(strata):
            continue
        for judge in judges:
            one, bird = label.get(f"one_{judge}"), label.get(f"bird_{judge}")
            if one not in ("yes", "no") or only_birds and bird != "yes":
                continue
            row = {k: label[k] for k in ("shots", "who", "stratum")}
            weight = label["weight"] / len(JUDGES)
            rows.append(row | {"one": one == "yes", "weight": weight})
    return rows


def apart(rows):
    """The share of pairs of which one shot does not do for both."""
    weight = np.array([row["weight"] for row in rows])
    no = np.array([not row["one"] for row in rows])
    return Share(weight * no, weight, [row["who"] for row in rows])


def wrongly(rows, variant):
    """Shares of joined pairs that should be apart, and of pairs that belong together but are cut."""
    joined = np.array([variant.joined(*row["shots"]) for row in rows], bool)
    one = np.array([row["one"] for row in rows], bool)
    weight = np.array([row["weight"] for row in rows], float)
    who = [row["who"] for row in rows]
    return (
        Share(weight * (joined & ~one), weight * joined, who),
        Share(weight * (~joined & one), weight * one, who),
    )


def question_1(report, labels, facts, variants):
    first = variants[0]
    joins(report, "1. Series", labels, facts, variants)
    rows = pair_answers(labels, ("flickr", "pairs"))
    for judge in JUDGES:
        some = pair_answers(labels, ("flickr", "pairs"), judges=[judge])
        joined, cut = wrongly(some, first)
        report.add("wrongly joined", first.name, joined, "", f"judge {judge}")
        report.add("wrongly cut", first.name, cut, "", f"judge {judge}")
    for group, some in subgroups(rows, facts):
        if group not in ("flickr", "pairs", "2 shots"):
            joined, cut = wrongly(some, first)
            report.add("wrongly joined", first.name, joined, "", group)
            report.add("wrongly cut", first.name, cut, "", group)
    by_pause = defaultdict(list)
    for row in rows:
        a, b = (facts.photos[name]["when"] for name in row["shots"])
        seconds = (b - a).total_seconds()
        by_pause[next(s for s in PAUSES if seconds <= s)].append(row)
    for seconds, some in sorted(by_pause.items()):
        group = f"pause to {seconds} s" if seconds < NO_PAUSE else "pause longer"
        report.add("one does not do for both", "labels", apart(some), "", group)
    drift = apart(pair_answers(labels, ("drift",)))
    report.add("first and last of five or more: one does not do", "labels", drift)

    reasons(report, "1. Zoom and turned camera", labels, facts, first)

    report.head("1. Zebras and giraffes, labelled by people")
    pairs = neighbours(facts, "zebras")
    animals = [[set(facts.photos[n]["animals"] or []) for n in pair] for pair in pairs]
    who = [facts.photos[a]["who"] for a, _ in pairs]
    same = np.array([bool(a & b) for a, b in animals])
    other = np.array([bool(a and b and not a & b) for a, b in animals])
    for variant in variants:
        joined = np.array([variant.joined(*pair) for pair in pairs])
        report.add(
            "same animal, but cut", variant.name, Share(same & ~joined, same, who)
        )
        report.add(
            "no animal shared, but joined",
            variant.name,
            Share(other & joined, other, who),
        )


PAUSES = [1, 2, 3, 5, 10, 30, NO_PAUSE]


def joins(report, title, labels, facts, variants):
    """How often shots are joined and cut wrongly, and whether an alternative does better."""
    first = variants[0]
    report.head(title)
    rows = pair_answers(labels, ("flickr", "pairs"))
    shares = {v.name: wrongly(rows, v) for v in variants}
    joined, cut = shares[first.name]
    report.add(
        "wrongly joined", first.name, joined, side(joined.low, joined.high, 0.10, False)
    )
    report.add("wrongly cut", first.name, cut)
    by_source = {}
    for source in ("flickr", "pairs"):
        some = [r for r in rows if r["stratum"].startswith(source)]
        by_source[source] = wrongly(some, first)
        joined = by_source[source][0]
        says = side(joined.low, joined.high, 0.10, False)
        report.add("wrongly joined", first.name, joined, says, source)
        report.add("wrongly cut", first.name, by_source[source][1], "", source)
    gap = apart_by(by_source["flickr"][0], by_source["pairs"][0])
    if np.isfinite(gap[1]):
        differ = "flickr decides" if gap[1] > 0 or gap[2] < 0 else "both decide"
        report.add("wrongly joined, flickr − pairs", first.name, gap, differ)
    for other in variants[1:]:
        joined, cut = shares[other.name]
        report.add("wrongly joined", other.name, joined)
        report.add(
            "wrongly joined",
            f"{other.name} − {first.name}",
            joined.minus(shares[first.name][0]),
        )
        report.add("wrongly cut", other.name, cut)
        gain = shares[first.name][1].minus(cut)
        worse = joined.value > shares[first.name][0].value + 0.02
        says = "better" if gain[0] >= 0.05 and gain[1] > 0 and not worse else ""
        report.add("wrongly cut", f"{first.name} − {other.name}", gain, says)
        some = [r for r in rows if r["stratum"].startswith("flickr")]
        joined, cut = wrongly(some, other)
        says = side(joined.low, joined.high, 0.10, False)
        report.add("wrongly joined", other.name, joined, says, "flickr")
        report.add("wrongly cut", other.name, cut, "", "flickr")
    # Of whole outings, from which no shot was held back.
    names = [n for n, photo in facts.photos.items() if photo["source"] == "flickr"]
    who = [facts.photos[n]["who"] for n in names]
    for variant in variants:
        firsts = [variant.users[n].rank == 1 for n in names]
        left = Share(firsts, np.ones(len(names)), who)
        report.add("photos left, one of each series", variant.name, left, "", "flickr")


def apart_by(a, b):
    """The difference between shares of different people, whose draws are independent."""
    draws = [
        np.random.default_rng(k).permutation(s.draws) for k, s in enumerate((a, b))
    ]
    gap = draws[0] - draws[1]
    if not np.isfinite(gap).any():
        return NAN, NAN, NAN
    return a.value - b.value, *np.nanpercentile(gap, [2.5, 97.5])


def reasons(report, title, labels, facts, first):
    """Zoom and turned camera, on pairs of any subject at most 5 s apart: does each shot show something
    that one would miss, and does it more often than in the pairs that the program joins?"""
    report.head(title)
    rows = pair_answers(labels, ("framing",), only_birds=False)
    usual, _ = wrongly(
        pair_answers(labels, ("flickr", "pairs"), only_birds=False), first
    )
    turned = [r for r in rows if "turned" in r["stratum"]]
    groups = {
        "zoom by more than 10%": [r for r in rows if "zoom" in r["stratum"]],
        "zoom by more than 2 times": [r for r in rows if zoom_of(r, facts) > 2],
        "camera turned": turned,
        "camera turned, zoom less than 2 times": [
            r for r in turned if zoom_of(r, facts) <= 2
        ],
    }
    for what, some in groups.items():
        share = apart(some)
        says = side(share.low, share.high, 0.5, True)
        report.add(f"{what}: one does not do for both", "labels", share, says)
    report.add("pairs of any subject, wrongly joined", first.name, usual)
    for what, some in groups.items():
        gap = apart_by(apart(some), usual)
        says = "more often" if gap[1] > 0 else ""
        report.add(f"{what} − pairs that are joined", "labels", gap, says)
    still = [r for r in rows if r not in turned and zoom_of(r, facts) <= 2]
    for low, high in [(1, 1.25), (1.25, 1.5), (1.5, 2)]:
        some = [r for r in still if low < zoom_of(r, facts) <= high]
        group = f"zoom {low} to {high} times"
        report.add("one does not do for both", "labels", apart(some), "", group)
    report.add("zoom by 10% to 2 times, not turned", "labels", apart(still))
    turned_birds = [
        r
        for r in pair_answers(labels, ("flickr", "pairs"))
        if not follows(*r["shots"], [], facts, Rules(gap=NO_PAUSE, zoom=1))
        and follows(*r["shots"], [], facts, Rules(turned=False, zoom=1))
    ]
    share = apart(turned_birds)
    report.add("birds, camera turned within 5 s: one does not do", "labels", share)


def zoom_of(row, facts):
    """How many times longer the one focal length is than the other; 1 if they are not known."""
    zooms = [facts.found[name].get("focal_mm") for name in row["shots"]]
    return max(zooms) / min(zooms) if all(zooms) else 1.0


def neighbours(facts, source):
    """Two shots in a row of one outing."""
    by = defaultdict(list)
    for name, photo in facts.photos.items():
        if photo["source"] == source:
            by[photo["set"]].append(name)
    pairs = []
    for names in by.values():
        names.sort(key=lambda n: (facts.photos[n]["when"], n))
        pairs += zip(names, names[1:])
    return pairs


def subgroups(rows, facts):
    by = defaultdict(list)
    for row in rows:
        for group in groups_of(row["shots"], facts):
            by[group].append(row)
    return sorted(by.items())


# ── Question 2: is the kept shot the one a person would keep? ──
# An order gives each photo a number, the least to the best. Simple orders sort within the series that the
# program made.


def orders(facts):
    """Simple choices to compare with."""

    def whole_blur(name):
        return (facts.quality[name].get("sharpness") or {}).get("blur", 100.0)

    return {
        "first shot": lambda name: facts.photos[name]["when"].timestamp(),
        "largest file": lambda name: -facts.photos[name]["bytes"],
        "PaQ-2-PiQ": lambda name: -facts.quality[name]["quality"],
        "least blur of the photo": whole_blur,
    }


def by_rank(places):
    return lambda name: places[name].rank


def above(order, kept, others):
    """How often a kept shot comes before another; a tie is half."""
    pairs = [(order(k), order(o)) for k in kept for o in others]
    return float(np.mean([1.0 if a < b else 0.5 * (a == b) for a, b in pairs]))


def leader(names, order, facts):
    """The first of an order, or the middle one by time, the earlier of two, if there is no order."""
    names = sorted(names, key=lambda n: (facts.photos[n]["when"], n))
    return min(names, key=order) if order else names[(len(names) - 1) // 2]


def together(names, places):
    """Those of the shots that the program put in one series, for each of its series."""
    by = defaultdict(list)
    for name in names:
        by[places[name].series].append(name)
    return by.values()


def over_series(rows, scores_of):
    """A share over series. `scores_of` gives a number for each series that the program made of the shots of
    a row. Rows without any stay, so that every variant gets the same draws of people."""
    scores = [scores_of(*row) for row, _, _ in rows]
    weight = np.array([weight for _, weight, _ in rows])
    wins = weight * [sum(some) for some in scores]
    return Share(
        wins, weight * [len(some) for some in scores], [who for _, _, who in rows]
    )


def marked_series(source, labels, facts):
    """((shots,), weight, who) of each series of which people kept some; in `commons` a judge says whether
    there is a bird, and which shots are one series."""
    if source == "archive":
        by = defaultdict(list)
        for name, photo in facts.photos.items():
            if photo["source"] == source and photo["kept"] is not None:
                by[photo["series"]].append(name)
        return [((names,), 1.0, series) for series, names in by.items()]
    return [
        (
            ([label["shots"][i] for i in sorted(group)],),
            label["weight"] / len(JUDGES),
            label["who"],
        )
        for label in asked(labels, "two") + asked(labels, "more")
        if label["stratum"].startswith(source)
        for judge in JUDGES
        if label.get(f"bird_{judge}") == "yes"
        for group in groups_said(label, judge)
    ]


def groups_said(label, judge):
    """The shots that a judge put in one series, as sets of numbers."""
    if label["kind"] == "two":
        return [{0, 1}] if label.get(f"one_{judge}") == "yes" else []
    said = label.get(f"groups_{judge}") or ""
    return [letters(word) for word in said.split() if len(letters(word)) > 1]


def kept_share(rows, places, facts, score):
    """`score(kept, others)` over the series that have both."""

    def scores_of(names):
        found = []
        for shots in together(names, places):
            kept = [n for n in shots if facts.photos[n]["kept"]]
            others = [n for n in shots if n not in kept]
            if kept and others:
                found.append(score(kept, others))
        return found

    return over_series(rows, scores_of)


def judged_series(labels):
    """((shots, rejected ones, best ones, kind), weight, who, label, judge) of what a judge saw of a series
    of birds."""
    for label in asked(labels, "two") + asked(labels, "more"):
        if not label["stratum"].startswith(("flickr", "pairs", "archive")):
            continue
        for judge in JUDGES:
            if label.get(f"bird_{judge}") == "yes" and label.get(f"best_{judge}"):
                no, best = (
                    {label["shots"][i] for i in letters(label[f"{q}_{judge}"])}
                    for q in ("reject", "best")
                )
                saw = label["shots"], no, best, label["kind"]
                yield saw, label["weight"] / len(JUDGES), who_of(label), label, judge


def whole_series(shots, places, kind):
    """The program's series among the shots of a question. Two shots of a longer series do not count: they
    were asked about to see whether they belong together."""
    for names in together(shots, places):
        if len(names) > 1 and (kind == "more" or places[names[0]].of == 2):
            yield names


def reject_share(rows, places, score):
    """`score(shots, rejects)` over the series in which a judge rejects one shot and not another."""

    def scores_of(shots, no, _, kind):
        some = [(names, no & set(names)) for names in whole_series(shots, places, kind)]
        return [score(names, no) for names, no in some if 0 < len(no) < len(names)]

    return over_series(rows, scores_of)


def best_share(rows, places, score):
    """`score(shots, best ones)` over the series in which a judge would keep one shot rather than another."""

    def scores_of(shots, _, best, kind):
        some = [
            (names, best & set(names)) for names in whole_series(shots, places, kind)
        ]
        return [
            score(names, best) for names, best in some if 0 < len(best) < len(names)
        ]

    return over_series(rows, scores_of)


def in_groups(rows, facts):
    """The rows of each subgroup."""
    by = defaultdict(list)
    for row in rows:
        names = sorted(row[0][0], key=lambda n: facts.photos[n]["when"])
        for group in groups_of(names, facts):
            by[group].append(row)
    return sorted(by.items())


def question_2(report, labels, facts, variants):
    first = variants[0]
    simple = orders(facts)
    for source in OF_ITS_OWN:
        rows = marked_series(source, labels, facts)
        if not rows:
            continue
        report.head(f"2. The kept shot, {source}")

        def chance(rows, places, order):
            return kept_share(rows, places, facts, lambda k, o: above(order, k, o))

        def is_first(places, order):
            return kept_share(
                rows, places, facts, lambda k, o: leader(k + o, order, facts) in k
            )

        mine = chance(rows, first.own, by_rank(first.own))
        report.add("chance", first.name, mine, side(mine.low, mine.high, 0.5, True))
        others = {v.name: (v.own, by_rank(v.own)) for v in variants[1:]}
        others |= {name: (first.own, order) for name, order in simple.items()}
        for name, (places, order) in others.items():
            share = chance(rows, places, order)
            report.add("chance", name, share)
            report.add("chance", f"{first.name} − {name}", mine.minus(share))
        own = {first.name: (first.own, by_rank(first.own))}
        for name, (places, order) in (
            own | others | {"middle shot": (first.own, None)}
        ).items():
            report.add("first", name, is_first(places, order))
        random = kept_share(rows, first.own, facts, lambda k, o: len(k) / len(k + o))
        report.add("first", "a random shot", random)
        for group, some in in_groups(rows, facts):
            if group != source:
                share = chance(some, first.own, by_rank(first.own))
                report.add("chance", first.name, share, "", group)

    report.head("2. Rejects")
    rows = [row[:3] for row in judged_series(labels)]

    def keeps_reject(rows, places, order):
        return reject_share(
            rows, places, lambda names, no: leader(names, order, facts) in no
        )

    mine = keeps_reject(rows, first.users, by_rank(first.users))
    start = keeps_reject(rows, first.users, simple["first shot"])
    bad = mine.value > 0.20 or mine.value >= start.value
    report.add("a reject is kept", first.name, mine, "fails" if bad else "passes")
    others = {
        v.name: keeps_reject(rows, v.users, by_rank(v.users)) for v in variants[1:]
    }
    for name, order in (simple | {"middle shot": None}).items():
        others[name] = keeps_reject(rows, first.users, order)
    others["a random shot"] = reject_share(
        rows, first.users, lambda names, no: len(no) / len(names)
    )
    for name, share in others.items():
        report.add("a reject is kept", name, share)
        report.add("a reject is kept", f"{first.name} − {name}", mine.minus(share))
    for group, some in in_groups(rows, facts):
        share = keeps_reject(some, first.users, by_rank(first.users))
        report.add("a reject is kept", first.name, share, "", group)

    report.head("2. The shot that a judge would keep")

    def keeps_best(places, order):
        return best_share(
            rows, places, lambda names, best: leader(names, order, facts) in best
        )

    mine = keeps_best(first.users, by_rank(first.users))
    report.add("is kept", first.name, mine)
    others = {v.name: keeps_best(v.users, by_rank(v.users)) for v in variants[1:]}
    for name, order in (simple | {"middle shot": None}).items():
        others[name] = keeps_best(first.users, order)
    others["a random shot"] = best_share(
        rows, first.users, lambda names, best: len(best) / len(names)
    )
    for name, share in others.items():
        report.add("is kept", name, share)
        report.add("is kept", f"{first.name} − {name}", mine.minus(share))


def who_of(label):
    """All of `archive` is by one person, so there its series are drawn."""
    return label["name"] if label["stratum"].startswith("archive") else label["who"]


# ── Question 3: do the stars mean something? ─────────────────


def question_3(report, labels, facts, variants):
    report.head("3. Stars")
    for variant in variants:
        places = variant.users
        both, kept = defaultdict(list), []
        for (shots, no, best, kind), weight, who, label, _ in judged_series(labels):
            for names in whole_series(shots, places, kind):
                top = min(names, key=by_rank(places))
                one_star = {n for n in names if places[n].stars == 1} - {top}
                both[label["name"], tuple(names)].append(
                    (bool(best & one_star) and top in no, weight, who)
                )
                if places[top].stars:
                    kept.append((places[top].sharp, top in no, weight, who))
        said = [answers for answers in both.values() if len(answers) == len(JUDGES)]
        weight = np.array([answers[0][1] for answers in said])
        regret = [all(regret for regret, _, _ in answers) for answers in said]
        share = Share(weight * regret, weight, [answers[0][2] for answers in said])
        says = side(share.low, share.high, 0.10, False)
        report.add(
            "both keep a one-star shot and reject the kept one",
            variant.name,
            share,
            says,
        )
        sharp, no, weight = (np.array([row[i] for row in kept]) for i in range(3))
        who = [row[3] for row in kept]
        soft, sharp = (
            Share(weight * (no & (sharp == s)), weight * (sharp == s), who)
            for s in (False, True)
        )
        report.add("kept, not called sharp: rejected", variant.name, soft)
        report.add("kept, called sharp: rejected", variant.name, sharp)
        gap = soft.minus(sharp)
        says = "passes" if gap[1] > 0 else "fails"
        report.add("not sharp − sharp", variant.name, gap, says)


# ── How far the judges agree ─────────────────────────────────


def kappa(pairs):
    """Cohen's, for two answers to each question."""
    if not pairs:
        return NAN
    a, b = zip(*pairs)
    same = np.mean([x == y for x, y in pairs])
    chance = sum(a.count(v) * b.count(v) for v in set(a)) / len(a) ** 2
    return (same - chance) / (1 - chance) if chance < 1 else NAN


def said(row, judge):
    """(question, answer) of one judge, as far as the judge could tell. A pair also says which two of a series
    belong together, and a series which two shots do."""
    if row["kind"] == "two":
        for question in ("bird", "one"):
            if row.get(f"{question}_{judge}") in ("yes", "no"):
                yield (question, 0), row[f"{question}_{judge}"]
    elif row.get(f"groups_{judge}"):
        groups = [letters(word) for word in row[f"groups_{judge}"].split()]
        for i in range(1, len(row["shots"])):
            yield (
                ("same series as the shot before", i),
                any({i - 1, i} <= g for g in groups),
            )
    if row.get(f"best_{judge}"):
        for i in range(len(row["shots"])):
            yield ("reject", i), i in letters(row[f"reject_{judge}"])
        yield ("best", 0), row[f"best_{judge}"]


def agreement(labels):
    """Cohen's kappa between the judges, with the person, and of each judge asked twice, without the
    controls, on which it is easy to agree; and how many of these each got right."""
    print(
        "\n### Agreement\n\n| | question | same | kappa | answers |\n|---|---|---|---|---|"
    )
    first_time = {
        (r["name"], j): dict(said(r, j))
        for r in asked(labels, "two") + asked(labels, "more")
        for j in (*JUDGES, PERSON)
    }
    comparisons = {
        "1 and 2": [],
        "1 and the person": [],
        "2 and the person": [],
        "1 twice": [],
        "2 twice": [],
    }
    for (name, judge), answers in first_time.items():
        if judge == "1":
            comparisons["1 and 2"].append((answers, first_time[name, "2"]))
        if judge in JUDGES:
            comparisons[f"{judge} and the person"].append(
                (answers, first_time[name, PERSON])
            )
    for row in labels:
        if row["repeat"] == "1":
            for judge in JUDGES:
                again = dict(said(row, judge))
                comparisons[f"{judge} twice"].append(
                    (first_time[row["name"], judge], again)
                )
    for who, compared in comparisons.items():
        by = defaultdict(list)
        for a, b in compared:
            for key in a.keys() & b.keys():
                by[key[0]].append((a[key], b[key]))
        for question, pairs in sorted(by.items()):
            if question == "best":  # ties are allowed, so any shot in common counts
                same = np.mean([bool(letters(a) & letters(b)) for a, b in pairs])
                print(
                    f"| {who} | a best shot in common | {same:.2f} | | {len(pairs)} |"
                )
            else:
                same = np.mean([a == b for a, b in pairs])
                print(
                    f"| {who} | {question} | {same:.2f} | {kappa(pairs):.2f} | {len(pairs)} |"
                )
    print("\n| judge | control | right | of |\n|---|---|---|---|")
    for judge in JUDGES:
        right = defaultdict(list)
        for row in labels:
            if row["control"]:
                right[row["control"]].append(is_right(row, judge))
        for control, hits in sorted(right.items()):
            print(f"| {judge} | {control} | {sum(hits)} | {len(hits)} |")
    unsure = {
        j: np.mean(
            [r.get(f"one_{j}") == "unsure" for r in asked(labels, "two")] or [NAN]
        )
        for j in JUDGES
    }
    print(
        "\nCannot tell whether one will do: "
        + ", ".join(f"{j} {v:.1%}" for j, v in unsure.items())
    )


def is_right(row, judge):
    """Whether a judge saw what is known of a control. `truth` holds the letter of the odd shot."""
    control, odd = row["control"], letters(row["truth"])
    best, no = (letters(row.get(f"{q}_{judge}") or "") for q in ("best", "reject"))
    if control == "the same twice":
        return row[f"one_{judge}"] == "yes"
    if control == "two people":
        return row[f"one_{judge}"] == "no"
    if control.startswith("a little blurred"):  # which need not spoil it
        return bool(best) and not best & odd
    if control.startswith("blurred"):
        return bool(best) and not best & odd and odd <= no
    groups = [letters(word) for word in (row.get(f"groups_{judge}") or "").split()]
    return bool(groups) and not any(odd < group for group in groups)


# ── Commands ─────────────────────────────────────────────────

# PLAN.md names these. `T` is set by `fit`.
SIMPLE = ["gap=-1", "gap=1", "gap=2", "gap=10", "gap=30", "rhythm=3"]
SIMPLE += ["zoom=1", "turned=0"]
FREE = ["gap=1000000,alike=T", "gap=30,alike=T"]
OF_SERIES = [
    "pause",
    "zoom",
    "turned camera",
]  # the others only choose among the shots of one
CONSTANTS = {
    "pause": ["gap=1000000", "gap=2.5", "gap=10"],
    "zoom": ["zoom=1", "zoom=0.05", "zoom=0.2", "zoom=0.25", "zoom=0.5"],
    "turned camera": ["turned=0"],
    "head first": ["head_first=0"],
    "pixels": ["smallest=0", "smallest=16", "smallest=64"],
    "area": ["area=0", "area=0.125", "area=0.5", "area=1"],
    "judged": ["judged=body", "judged=eye", "judged=eye3"],
}


def loosest(rows, facts, text, most):
    """The highest threshold with which no larger share of the joined pairs is wrong than `most`."""
    best = -1  # joins nothing
    for bits in range(0, 257, 4):
        rules = Rules.of(text.replace("T", str(bits)))
        variant = PairsOnly(facts, rules)
        joined, _ = wrongly(rows, variant)
        if not joined.rows or joined.value <= most + 1e-9:
            best = bits
    return best


class PairsOnly:
    """Answers whether two neighbours are joined, without making all series."""

    def __init__(self, facts, rules):
        self.facts, self.rules = facts, rules

    def joined(self, a, b):
        return follows(a, b, [], self.facts, self.rules)


def fit(options):
    facts = Facts(options.dir, "dev")
    rows = pair_answers(read_labels("dev", options.labels), ("flickr", "pairs"))
    now, _ = wrongly(rows, PairsOnly(facts, Rules()))
    fitted = {t: t.replace("T", str(loosest(rows, facts, t, now.value))) for t in FREE}
    (options.labels / "fitted.json").write_text(json.dumps(fitted, indent=1) + "\n")
    print(
        f"beaker joins {now.value:.1%} wrongly; alternatives that join no more so: {fitted}"
    )


def alternatives(options):
    """The simple ways to group shots, and those with thresholds that `fit` set."""
    fitted = options.labels / "fitted.json"
    if not fitted.exists():
        raise SystemExit(f"{fitted} is missing; `score.py fit` writes it")
    return SIMPLE + list(json.loads(fitted.read_text()).values())


def constants(options):
    """What each constant changes, on dev."""
    facts, labels = Facts(options.dir, "dev"), read_labels("dev", options.labels)
    pairs = pair_answers(labels, ("flickr", "pairs"))
    framing = pair_answers(labels, ("framing",), only_birds=False)
    marked = marked_series("commons", labels, facts)
    judged = [row[:3] for row in judged_series(labels)]

    def metrics(variant):
        joined, cut = wrongly(pairs, variant)
        own, users = by_rank(variant.own), by_rank(variant.users)
        return {
            "wrongly joined": joined,
            "wrongly cut": cut,
            "chance, commons": kept_share(
                marked, variant.own, facts, lambda k, o: above(own, k, o)
            ),
            "a reject is kept": reject_share(
                judged,
                variant.users,
                lambda names, no: leader(names, users, facts) in no,
            ),
            "a judge's best is kept": best_share(
                judged,
                variant.users,
                lambda names, best: leader(names, users, facts) in best,
            ),
        }

    base, rules = (
        Variant(options.variant, options.dir, "dev", facts),
        Rules.of(options.rules) or Rules(),
    )
    report, now = Report(), metrics(base)
    report.head("As it is")
    for what, share in now.items():
        report.add(what, base.name, share)
    series = [n for n, p in base.users.items() if p.stars and p.rank == 1 and p.of > 1]
    for constant, changes in CONSTANTS.items():
        report.head(constant)
        for change in changes:
            if Rules.of(f"{options.rules},{change}") == rules:
                continue
            variant = Variant(change, options.dir, "dev", facts, options.rules)
            for what, share in metrics(variant).items():
                if what.startswith("wrongly") and constant not in OF_SERIES:
                    continue
                gap = share.minus(now[what])
                moved = gap[1] > 0 or gap[2] < 0
                report.add(
                    what, f"{change} − {base.name}", gap, "differs" if moved else ""
                )
            if constant not in OF_SERIES:
                other = [variant.users[name].rank > 1 for name in series]
                who = [facts.photos[name]["who"] for name in series]
                share = Share(other, np.ones(len(series)), who)
                report.add("another shot is kept", change, share)
            if constant in (
                "zoom",
                "turned camera",
            ):  # as it is, none of these pairs is joined
                report.add(
                    "wrongly joined, framing", change, wrongly(framing, variant)[0]
                )
    report.print()
    report.save(options.labels / f"constants-{options.variant}.csv")


def report(options):
    part = options.part
    if part != "dev" and not options.open:
        raise SystemExit(
            f"{part} is sealed. --open shows it, once, and says so in OPENED.md"
        )
    out, names = Report(), options.variants

    def all_of(part):
        facts, labels = Facts(options.dir, part), read_labels(part, options.labels)
        make = partial(Variant, folder=options.dir, part=part, facts=facts)
        variants = [make(name, base=options.rules) for name in names]
        others = [make(name, base=options.rules) for name in alternatives(options)]
        grouping = variants + [v for v in others if v.name not in names]
        return labels, facts, variants, grouping

    labels, facts, variants, grouping = all_of(part)
    if part != "dev":
        together = all_of(f"dev+{part}")
        note_opening(part, options)
    question_1(out, labels, facts, grouping)
    question_2(out, labels, facts, variants)
    question_3(out, labels, facts, variants)
    print(f"# {part}: {', '.join(names)}")
    agreement(labels)
    if part != "dev":
        both_labels, both_facts, _, both = together
        joins(out, f"1. Series, dev and {part}", both_labels, both_facts, both)
        title = f"1. Zoom and turned camera, dev and {part}"
        reasons(out, title, both_labels, both_facts, both[0])
    out.print()
    out.save(options.labels / f"results-{part}-{names[0]}.csv")


def note_opening(part, options):
    run_of = options.dir / "runs" / options.variants[0] / part / "run.json"
    program = json.loads(run_of.read_text())["commit"] if run_of.exists() else "?"
    row = [
        dt.date.today().isoformat(),
        part,
        program,
        commit("evaluation/series/PLAN.md"),
        ", ".join(options.variants),
        f"labels/results-{part}-{options.variants[0]}.csv",
    ]
    path = HERE / "OPENED.md"
    text = path.read_text()
    if f"| {part} |" in text:
        print(f"{part} was opened before, so nothing here can be a test")
        return
    table, after = re.fullmatch(r"(.*\n\|[^\n]*\n)(.*)", text, re.S).groups()
    path.write_text(f"{table}| {' | '.join(row)} |\n{after}")


def expect(options):
    """How wide the 95% intervals will be: the questions of a part answered at random many times over,
    three quarters of them about birds, answers of one person correlated by 0.1."""
    with open(options.dir / f"labels/keys/{options.part}.csv", newline="") as lines:
        key = [
            r for r in csv.DictReader(lines) if not r["control"] and r["repeat"] == "0"
        ]
    rng, facts = np.random.default_rng(3), listed(options.part)

    def width(rows, truth, birds=0.75, alike=0.1):
        people, who = np.unique([r["who"] for r in rows], return_inverse=True)
        weight = np.array([float(r["weight"]) for r in rows])
        found = []
        for _ in range(TIMES):
            own = rng.beta(
                truth * (1 / alike - 1), (1 - truth) * (1 / alike - 1), len(people)
            )
            is_bird = weight * (rng.random(len(rows)) < birds)
            if is_bird.sum():
                found.append(
                    (is_bird * (rng.random(len(rows)) < own[who])).sum() / is_bird.sum()
                )
        return 196 * np.std(found)

    # What is asked, the strata by the words in their names, the true share, and the share of birds (of
    # those that belong together, for the second).
    for name, words, truth, birds in [
        ("wrongly joined", ("to 5 s", "pairs"), 0.1, 0.75),
        ("wrongly joined, flickr alone", ("flickr to 5 s",), 0.1, 0.75),
        ("wrongly cut", ("flickr", "pairs"), 0.5, 0.4),
        ("zoom", ("zoom",), 0.6, 1.0),
        ("turned camera", ("turned",), 0.6, 1.0),
    ]:
        rows = [
            r
            for r in key
            if r["kind"] == "two" and any(w in r["stratum"] for w in words)
        ]
        print(
            f"| {name}, at {truth:.0%} | {len(rows)} pairs | ±{width(rows, truth, birds):.0f} |"
        )
    for source in OF_ITS_OWN:
        by = defaultdict(list)
        for photo in facts.values():
            if photo["source"] == source and photo["kept"] is not None:
                by[photo["series"] or photo["set"]].append(photo["kept"])
        shown = [n for n in by.values() if any(n) and not all(n)]
        if not shown:
            continue
        found = []
        for _ in range(TIMES):
            each = []
            for kept in shown:
                order, kept = rng.random(len(kept)), np.array(kept)
                each.append(np.mean(order[kept][:, None] < order[~kept][None]))
            found.append(np.mean(each))
        width_of = 196 * np.std(found)
        print(f"| chance, {source} | {len(shown)} series | ±{width_of:.0f} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    steps = {f.__name__: f for f in (run, facts, check, fit, constants, report, expect)}
    parser.add_argument("step", choices=steps)
    parser.add_argument("dir", type=Path)
    parser.add_argument("--part", choices=PARTS, default="dev")
    parser.add_argument("--beaker", type=Path, help="the program")
    parser.add_argument("--workers", type=int, default=4, help="programs at a time")
    parser.add_argument("--sources", nargs="+", help="for `run` and `facts`; all")
    parser.add_argument("--variant", default="now", help="the name of a run")
    parser.add_argument(
        "--variants", nargs="+", default=["now"], help="names of runs, or rules"
    )
    parser.add_argument("--option", action="append", default=[], help="for the program")
    parser.add_argument("--rules", default="", help="those of the first variant")
    parser.add_argument("--facts", default="facts", help="the name of their run")
    parser.add_argument(
        "--labels",
        type=Path,
        default=HERE / "labels",
        help="folder of labels-PART.csv and results",
    )
    parser.add_argument("--lines", action="store_true", help="`run` from stored facts")
    parser.add_argument("--open", action="store_true", help="show a sealed part")
    options = parser.parse_args()
    return steps[options.step](options)


if __name__ == "__main__":
    sys.exit(main())
