# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "opencv-python-headless", "pillow", "polars", "scipy"]
# ///
"""Which two files of a Commons series are one photo, and what the comparison of A with G says without them.

    alias doubles="uv run --with-requirements doubles.py python -I doubles.py"
    doubles find DIR      labels/doubles.csv, from the photos of dev, test-1 and test-2
    doubles effect DIR    labels/without-doubles.csv, from that list; needs no photo

People upload a photo and then a crop or an edit of it. Beaker sees two shots at the same time, one of
them marked, but nobody chose between two shots there. Written after test-2 was open; it decides nothing.
"""

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import second  # noqa: E402
from score import Report, above, kept_share, marked_series, read_labels  # noqa: E402
from second import FIRST_ROUND, NEW, Choices, asked  # noqa: E402

LIST = HERE / "labels/doubles.csv"
PARTS = "dev", FIRST_ROUND, NEW
# From this correlation on, two files are one photo. Set by looking at pairs on both sides of it, before
# the effect on any number was known. Few pairs are near: 6 of 403 lie between 0.94 and 0.97.
SAME = 0.97
OTHER_BORDERS = 0.9, 0.99  # only to show how much hangs on it
SIDE = 700  # px, the longer one, at which photos are compared
cv2.setNumThreads(1)


# ── Finding them ─────────────────────────────────────────────


def fitted(first, second_):
    """How the first photo has to be turned, scaled and moved to lie on the second, with the share and the
    number of matching points that agree; None if too few do."""
    (_, (points, about)), (_, (others, about_others)) = first, second_
    if any(a is None or len(a) < 10 for a in (about, about_others)):
        return None
    near = [
        m for m in cv2.BFMatcher().knnMatch(about, about_others, k=2) if len(m) == 2
    ]
    near = [a for a, b in near if a.distance < 0.75 * b.distance]
    if len(near) < 8:
        return None
    here = np.float32([points[m.queryIdx].pt for m in near])
    there = np.float32([others[m.trainIdx].pt for m in near])
    move, agree = cv2.estimateAffinePartial2D(here, there, ransacReprojThreshold=2)
    if move is None or agree.sum() < 20:
        return None
    return move, float(agree.mean()), len(near)


def alike(first, second_, bird):
    """The correlation of the two photos where they overlap, and that of the bird alone, because the tree
    behind a bird that moved fits too"""
    if not (fit := fitted(first, second_)):
        return None
    (one, _), (other, _), (move, share, count) = first, second_, fit
    size = other.shape[::-1]
    laid = cv2.warpAffine(one, move, size)
    there = cv2.warpAffine(np.ones_like(one), move, size) > 0

    def correlation(mask):
        if mask.sum() <= 150:
            return None
        return float(np.corrcoef(laid[mask], other[mask])[0, 1])

    of_bird = None
    if bird:
        box = np.zeros_like(one)
        x1, y1, x2, y2 = (np.array(bird) * np.tile(one.shape[::-1], 2)).astype(int)
        box[max(y1, 0) : y2, max(x1, 0) : x2] = 1
        of_bird = correlation(there & (cv2.warpAffine(box, move, size) > 0))
    return {
        "matches": count,
        "fit": share,
        "whole": correlation(there),
        "bird": of_bird,
    }


def compare(series):
    """A row for each two shots of a series that fit onto each other"""
    sift, seen, rows = cv2.SIFT_create(1200), {}, []
    for shot in series:
        grey = cv2.imread(shot["path"], cv2.IMREAD_GRAYSCALE)
        share = SIDE / max(grey.shape)
        grey = cv2.resize(grey, None, fx=share, fy=share, interpolation=cv2.INTER_AREA)
        seen[shot["name"]] = grey, sift.detectAndCompute(grey, None)
    for a, b in combinations(series, 2):
        if found := alike(seen[a["name"]], seen[b["name"]], a["bird"]):
            one_marked = int(a["marked"] != b["marked"])
            names = {"part": a["part"], "a": a["name"], "b": b["name"]}
            rows.append(names | {"one_marked": one_marked} | found)
    return rows


def series_of(folder):
    """The series of Commons that judges were asked about, or of which two rules keep different shots"""
    for part in PARTS:
        choices, seen = Choices(folder, part), set()
        labels = read_labels(part)
        some = [row["shots"] for row in asked(labels, "two") + asked(labels, "more")
                if row["stratum"].startswith("commons")]  # fmt: skip
        some += [
            list(pair)
            for pair, source in choices.pairs().items()
            if source == "commons"
        ]
        for names in some:
            if frozenset(names) not in seen:
                seen.add(frozenset(names))
                yield [shot(folder, choices.facts, name) for name in names]


def shot(folder, facts, name):
    photo, row = facts.photos[name], facts.found[name]
    where = (
        folder / f"photos/{photo['part']}/{photo['source']}/{photo['set']}/{name}.jpg"
    )
    size, bird = np.array([row["width"], row["height"]] * 2), None
    if birds := row.get("birds"):
        largest = max(birds, key=second.box_area)
        bird = [float(v) for v in np.array(second.corners(largest["bbox"])) / size]
    about = {"name": name, "part": photo["part"], "marked": bool(photo["kept"])}
    return about | {"path": str(where), "bird": bird}


def find(options):
    series = list(series_of(options.dir))
    rows = {}
    with ProcessPoolExecutor(4) as pool:
        for found in pool.map(compare, series, chunksize=4):
            rows |= {frozenset((row["a"], row["b"])): row for row in found}
    names = "part a b one_marked matches fit whole bird double".split()
    with open(LIST, "w", newline="") as lines:
        out = csv.DictWriter(lines, names, lineterminator="\n")
        out.writeheader()
        for row in sorted(rows.values(), key=lambda r: (r["part"], r["a"], r["b"])):
            row["double"] = int(likeness(row) >= SAME)
            out.writerow(
                {k: f"{v:.3f}" if isinstance(v, float) else v for k, v in row.items()}
            )
    print(
        f"{len(series)} series, {len(rows)} pairs that fit, {sum(r['double'] for r in rows.values())} doubles"
    )


def likeness(row):
    return row["bird"] if row["bird"] is not None else row["whole"] or 0


# ── What changes without them ────────────────────────────────


def doubles(border=SAME):
    with open(LIST, newline="") as lines:
        return {
            frozenset((r["a"], r["b"])): r
            for r in csv.DictReader(lines)
            if float(r["bird"] or r["whole"] or 0) >= border
        }


def marked_first(labels, choices, letter, without):
    """As second.rank_of_marked, but a marked shot is not compared with another version of itself"""
    order = choices.orders[letter][1]

    def judge(kept, others):
        return above(order, kept, others)

    rows = marked_series("commons", labels, choices.facts)
    if not without:
        return kept_share(rows, choices.program.own, choices.facts, judge)
    fewer = []
    for (shots,), weight, who in rows:
        kept = [n for n in shots if choices.facts.photos[n]["kept"]]
        left = [
            n
            for n in shots
            if n in kept or not any(frozenset((n, k)) in without for k in kept)
        ]
        fewer.append(((left,), weight, who))
    return kept_share(fewer, choices.program.own, choices.facts, judge)


def effect(options):
    report, known, both = Report(), second.known_people(), doubles()
    count = sum(row["one_marked"] == "1" for row in both.values())
    print(f"{count} doubles of a marked and an unmarked file, {len(both)} in all")
    decided = f"dev+{NEW}"
    for part in (*PARTS, decided, "+".join(PARTS)):
        report.head(f"{part}: a marked shot stands above another, A − G")
        labels, choices = read_labels(part), Choices(options.dir, part)
        fewer = [row for row in labels if row["who"] not in known]
        for people, some in (("all", labels), ("not known to ../sharpness", fewer)):
            for title, without in (("as counted", None), ("without doubles", both)):
                a, g = (marked_first(some, choices, x, without) for x in "AG")
                report.add(title, people, a.minus(g))
        for border in OTHER_BORDERS if part == decided else ():
            a, g = (marked_first(labels, choices, x, doubles(border)) for x in "AG")
            report.add(f"without doubles from {border}", "all", a.minus(g))
    report.head(f"{decided}: the judges keep the shot of A, not of G")
    for title, without in (("as counted", ()), ("without doubles", both)):
        rows = []
        for part, name in (("dev", "dev-2"), (NEW, NEW)):
            choices = Choices(options.dir, part)
            cases = [c for c in choices.cases["A"] if frozenset(c[2:]) not in without]
            choices.cases["A"] = cases
            rows += second.preferences(read_labels(name), choices, "G")
        report.add(title, "all", second.preferred(rows))
        commons = [row for row in rows if row[4] == "commons"]
        report.add(title, "commons", second.preferred(commons))
    report.print()
    report.save(HERE / "labels/without-doubles.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=["find", "effect"])
    parser.add_argument("dir", type=Path)
    options = parser.parse_args()
    {"find": find, "effect": effect}[options.step](options)


if __name__ == "__main__":
    main()
