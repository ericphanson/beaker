# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "opencv-python-headless", "polars", "scipy"]
# ///
"""A blind labelling job: would a photographer keep or delete these shots, by how sharp the bird is?

    alias sheets="uv run --with-requirements sheets.py python -I sheets.py"
    sheets draw EVAL              the sheets, the examples and the key; all steps take --part test
    sheets look EVAL OUT          all photos that were drawn, small, to find those that must be left out
    sheets expect EVAL            how wide the intervals will be, from the key and numbers only; those of
                                  the test from the answers about dev and the list of its photos
    sheets page EVAL OUT          of the test, 30 photos for the author, as a JSON file
    sheets read EVAL JUDGE JUDGE  the answers of two judges, a CSV file or a folder each

`draw` writes EVAL/cull/labels/sheets/<a neutral name>/*.png, the examples and INSTRUCTIONS.md beside
them, and EVAL/cull/labels/keys/<part>.csv, which the judges do not get. `read` writes
labels/labels-<part>.csv.
"""

import argparse
import collections
import csv
import json
import shutil
import string
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import binom

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rules  # noqa: E402  (which finds ../sharpness)
from rules import (  # noqa: E402
    LIMIT,
    MEASURES,
    RULE,
    SAID,
    answers,
    judged,
    photos,
    sharpness,
)
from label import answers_of, as_saved, number, prepared  # noqa: E402

PARTS = {"dev": rules.DEV, "test": rules.TEST}
# Of the folder with the sheets: a judge who reads it learns nothing.
NAMES = {"dev": "linden", "test": "rowan"}
SHEETS = 130  # at most
ROWS = 3  # photos on a sheet
SIDE = (
    1800  # pixels of a sheet each way: more would be made smaller on its way to a judge
)
HIGH = SIDE // ROWS
STRIP = 34  # above each picture, for its number and scale
GAP = 10  # between pictures
LARGEST = 3  # times that a small head is enlarged
AROUND = 3  # a head gets a third of the room, as on the page on which the author judged
ROUND_IT = 1.1  # of a head that does not fit, so much is shown at least
MOST_EACH = 2  # photos of one photographer
# So many of the author's answers are shown to the judges. They are asked about the rest.
EXAMPLES = {"keep": 1, "unsure": 3, "delete": 6}
QUESTIONS = {
    "verdict": tuple(SAID),
    "sharpness": ("sharp", "soft", "blurred", "unsure"),
    "shows": ("head", "body", "none"),
}
# Between these values of √s/e lies the author's line: the lowest that the author keeps is 13, the highest
# but one that the author deletes 8.6. The strata take in a good part of either side.
PLAUSIBLE = 6.5, 18
HALFWAY = (
    10.7  # between those two answers: from here on, a photo is likely to be a good shot
)
# How many photos of each stratum are drawn; of those that are not named, all. Likely good shots weigh about
# the same, 2 to 4, since the share of them that is lost has to be known best.
QUOTAS = {
    ("commons", "above"): 14,
    ("commons", "near, high"): 16,
    ("commons", "disagree, high"): 34,
    ("commons", "disagree, low"): 5,
    ("commons", "near, low"): 1,
    ("commons", "no bird"): 2,
    ("inat", "above"): 8,
    ("inat", "near, high"): 32,
    ("inat", "disagree, high"): 46,
    ("inat", "disagree, low"): 46,
    ("inat", "near, low"): 14,
    ("inat", "below"): 10,
    ("inat", "no head"): 8,
    ("inat", "no bird"): 6,
}
# The sample of the test and the author's page were drawn by the rule that was frozen then. The weights make the
# sample stand for the pool whatever the rule.
DRAWN_BY = "s/e", 150
# Nearly all photos above that limit are asked about, because the share of good shots that are lost hangs on
# their number, and most of those from half of it on, where a good shot may be thrown out. Of these at most so
# many; if the sheets are too many, fewer of the largest.
OF_TEST = {
    ("commons", "far above"): 110,
    ("inat", "below"): 110,
    ("inat", "far below"): 20,
    ("inat", "no head"): 8,
    ("inat", "no bird"): 6,
}
# For the author: how many photos of which s/e, two thirds of them near that limit
PAGE = {
    (0, 50): 2,
    (50, 100): 3,
    (100, 125): 5,
    (125, 150): 5,
    (150, 175): 5,
    (175, 225): 5,
    (225, 300): 3,
    (300, 1e9): 2,
}
# The sigma of a control's blur in sizes of the head, and how many there are of each, and as many
# of the same photos untouched
BLURS = {"strongly": 1 / 40, "weakly": 1 / 120}
CONTROLS = 6
KEY = """name sheet item repeat control truth extra stratum weight photo group shown""".split()


# ── What is asked ────────────────────────────────────────────


def table(name: str) -> list[dict]:
    with (HERE / "labels" / name).open(newline="") as lines:
        return list(csv.DictReader(lines))


def author() -> dict[str, str]:
    """photo → what beaker's author said of it"""
    return {row["photo"]: row["verdict"] for row in table("author.csv")}


def left_out() -> set[str]:
    """Photos that must not be shown, with the reason in the table"""
    return {row["photo"] for row in table("left-out.csv")}


def examples(said: dict[str, str]) -> list[str]:
    """Ten of the author's photos, drawn by hash, for the instructions"""
    chosen = []
    for verdict, count in EXAMPLES.items():
        some = [photo for photo, word in said.items() if word == verdict]
        chosen += sorted(some, key=lambda p: number("example", p))[:count]
    return sorted(chosen, key=lambda p: number("example order", p))


class Pool:
    """At most two photos of each photographer, none of them alike, drawn by hash before anything was
    said about them. Every share counts these photos."""

    def __init__(self, top: Path, part: str):
        self.part = part
        self.dev = {p["photo"]: p | judged(p["row"]) for p in photos(top)}
        known = {self.dev[photo]["group"] for photo in author()}
        self.all = self.dev
        if part != "dev":
            here = photos(top, PARTS[part])
            self.all = {p["photo"]: p | judged(p["row"]) for p in here}
        skip, taken = left_out(), collections.Counter()
        self.photos, self.other_bird = [], 0
        for name in sorted(self.all, key=lambda p: number("pool", p)):
            photo = self.all[name]
            alike = photo["alike"] and f"alike {photo['alike']}"
            if photo["group"] in known or name in skip:
                continue
            if taken[photo["group"]] >= MOST_EACH or (alike and taken[alike]):
                continue
            # The sheet shows one bird closely, so all rules must judge that one.
            if not photo["same"]:
                self.other_bird += 1
                continue
            taken.update([photo["group"], *filter(None, [alike])])
            self.photos.append(photo)
        heads = [p for p in self.photos if p["kind"] == "head"]
        self.values = {rule: np.sort([p[rule] for p in heads]) for rule in MEASURES}
        self.ends = self.place("√s/e", np.array(PLAUSIBLE))

    def place(self, rule: str, value):
        """The share of the heads in the pool that a limit at `value` throws out"""
        return np.searchsorted(self.values[rule], value) / len(self.values[rule])

    def stratum(self, photo: dict) -> str:
        """Whether limits that throw out the same share of all heads can disagree about this one, for any
        share between those at the ends of PLAUSIBLE; and on which side of HALFWAY it lies"""
        if photo["kind"] != "head":
            return {"bird": "no head", "none": "no bird"}[photo["kind"]]
        if self.part == "test":
            rule, limit = DRAWN_BY
            value = photo[rule] / limit
            far = "far " if value < 0.5 or value >= 2 else ""
            return far + ("below" if value < 1 else "above")
        low, high = self.ends
        places = [self.place(rule, photo[rule]) for rule in MEASURES]
        if max(places) < low:
            return "below"
        if min(places) > high:
            return "above"
        within = np.clip(places, low, high)
        half = "high" if photo["√s/e"] >= HALFWAY else "low"
        return f"{'disagree' if np.ptp(within) > 0.1 else 'near'}, {half}"

    def strata(self) -> dict[tuple, list[dict]]:
        found = collections.defaultdict(list)
        for photo in sorted(self.photos, key=lambda p: number("take", p["photo"])):
            found[photo["source"], self.stratum(photo)].append(photo)
        return dict(sorted(found.items()))


def item(photo: dict, **more) -> dict:
    about = {"kind": "one", "width": 1} | {k: photo[k] for k in ("photo", "group")}
    return about | {"about": photo, "pictures": None} | more


def quotas_of_test(there: dict[tuple, float]) -> dict:
    """OF_TEST, or less if so many photos of each stratum do not fit on the sheets"""
    quotas = dict(OF_TEST)
    while True:
        asked = sum(min(n, quotas.get(kind, n)) for kind, n in there.items())
        if asked * 1.1 + 2 * len(BLURS) * CONTROLS + 1 <= SHEETS * ROWS:
            return quotas
        quotas[max(quotas, key=quotas.get)] -= 1


def drawn(pool: Pool) -> list[dict]:
    items, strata, quotas = [], pool.strata(), QUOTAS
    if pool.part == "test":
        quotas = quotas_of_test({kind: len(some) for kind, some in strata.items()})
    for (source, kind), some in strata.items():
        quota = quotas.get((source, kind), len(some))
        weight = len(some) / max(min(quota, len(some)), 1)
        print(f"  {source}, {kind}: {min(quota, len(some))} of {len(some)}")
        for photo in some[:quota]:
            items.append(item(photo, stratum=f"{source}, {kind}", weight=weight))
    if pool.part == "dev":
        said, shown = author(), examples(author())
        for photo in said:
            if photo not in shown:
                # Drawn in another way, so they stand for nothing in the shares.
                more = {"stratum": "author", "weight": 0, "extra": said[photo]}
                items.append(item(pool.dev[photo], **more))
    return items


def controls(pool: Pool, items: list[dict]) -> list[dict]:
    """Heads that both judges of ../sharpness called sharp, as they are and blurred by a known amount; for
    the test others than for dev"""
    asked = {i["group"] for i in items}
    if pool.part == "test":
        asked |= {r["group"] for r in table("labels-dev.csv") if r["control"]}
    sharp = []
    for part in rules.DEV[:3]:
        for row in sharpness.asked(sharpness.read_labels(part), "one"):
            photo = pool.dev.get(f"sharpness/{row['photo']}")
            if not photo or photo["kind"] != "head" or photo["group"] in asked:
                continue
            said = [sharpness.both(row, q) for q in ("sharpness", "shows")]
            good = photo["same"] and photo["√s/e"] > PLAUSIBLE[1]
            if good and said == ["sharp", "head"]:
                sharp.append(photo)
    sharp.sort(key=lambda p: number("control", pool.part, p["photo"]))
    sharp = {p["group"]: p for p in sharp}
    sharp = iter([p for p in sharp.values() if p["photo"] not in left_out()])
    made = []
    for blur in BLURS:
        for photo in (next(sharp) for _ in range(CONTROLS)):
            for control in (blur, "untouched"):
                truth = {"strongly": "delete", "untouched": "sharp"}.get(control, "")
                made.append(item(photo, control=control, truth=truth, extra=blur))
    return made


def in_order(items: list[dict], made: list[dict]) -> list[dict]:
    """All items and a tenth of them again, half a set later; so are the two versions of a control"""
    everything = prepared([*items, *made])
    first = {}
    for one in everything:
        if one.get("control"):
            pair = first.setdefault((one["photo"], one["extra"]), one)
            if pair is not one:
                one["at"] = (pair["at"] + 0.5) % 1
    return sorted(everything, key=lambda i: i["at"])


# ── Drawing ──────────────────────────────────────────────────


def fitting(pixels: np.ndarray, wide: int, high: int) -> tuple[np.ndarray, float]:
    """Made smaller, if it has to be, never larger"""
    share = min(wide / pixels.shape[1], high / pixels.shape[0], 1)
    if share == 1:
        return pixels, 1
    size = [max(1, round(side * share)) for side in pixels.shape[1::-1]]
    return cv2.resize(pixels, size, interpolation=cv2.INTER_AREA), share


def cut(pixels: np.ndarray, middle, wide: int, high: int) -> np.ndarray:
    """A piece of this size round the middle, moved so that it lies within the photo"""
    height, width = pixels.shape[:2]
    left = int(np.clip(middle[0] - wide / 2, 0, max(width - wide, 0)))
    top = int(np.clip(middle[1] - high / 2, 0, max(height - high, 0)))
    return pixels[top : top + high, left : left + wide]


def scale(share: float) -> str:
    if share >= 1:
        return f"enlarged {share:.0f} times" if share > 1 else "at its own size"
    return f"made {1 / share:.1f} times smaller"


def views(pixels: np.ndarray, about: dict) -> list[tuple[str, np.ndarray]]:
    """The whole photo; its head, or the bird if beaker sees no head, enlarged by repeating pixels; and if
    that is too large to be shown at its own size, a piece of it at that size."""
    high = HIGH - STRIP - GAP
    if about["at"] is None:
        whole, _ = fitting(pixels, SIDE - 2 * GAP, high)
        return [("the photo", whole)]
    name = "head" if "head" in about["at"] else "bird"
    box = answers.corners((about["at"].get("head") or about["at"])["bbox"])
    middle, (w, h) = (box[:2] + box[2:]) / 2, (box[2:] - box[:2])
    half = SIDE // 2 - 2 * GAP
    if w * ROUND_IT <= half and h * ROUND_IT <= high:
        times = int(np.clip(round(min(half / w, high / h) / AROUND), 1, LARGEST))
        near = cut(pixels, middle, half // times, high // times)
        near = near.repeat(times, 0).repeat(times, 1)
        whole, _ = fitting(pixels, half, high)
        return [("the photo", whole), (f"the {name}, {scale(times)}", near)]
    third = SIDE // 3 - 2 * GAP
    if eyes := about["at"].get("eyes"):
        eye = answers.corners(max(eyes, key=lambda e: e["confidence"])["bbox"])
        closest = (eye[:2] + eye[2:]) / 2
    else:
        closest = middle
    side = max(w, h) * ROUND_IT
    near, share = fitting(cut(pixels, middle, round(side), round(side)), third, high)
    whole, _ = fitting(pixels, third, high)
    part = cut(pixels, closest, third, high)
    return [
        ("the photo", whole),
        (f"the {name}, {scale(share)}", near),
        (f"a piece of the {name}, {scale(1)}", part),
    ]


def blurred(pixels: np.ndarray, about: dict, control: str) -> np.ndarray:
    if control not in BLURS:
        return pixels
    return as_saved(cv2.GaussianBlur(pixels, (0, 0), BLURS[control] * about["size"]))


def write(sheet: np.ndarray, x: int, y: int, text: str, size=0.62, thick=1):
    cv2.putText(sheet, text, (x, y), 0, size, (0, 0, 0), thick, cv2.LINE_AA)


def draw_sheet(top: Path, items: list[dict], captions=()) -> np.ndarray:
    sheet = np.full((SIDE, SIDE, 3), 160, np.uint8)
    for k, one in enumerate(items):
        pixels = answers.read_photo(top / one["photo"])
        about = one["about"]
        if pixels.shape[:2] != (about["row"]["height"], about["row"]["width"]):
            raise ValueError(f"{one['photo']} is turned otherwise than beaker sees it")
        shown = views(blurred(pixels, about, one.get("control", "")), about)
        one["shown"] = "; ".join(name for name, _ in shown[1:])
        for i, (name, picture) in enumerate(shown):
            if one.get("repeat"):
                picture = picture[:, ::-1]
            x, y = GAP + i * SIDE // len(shown), k * HIGH + STRIP
            height, width = picture.shape[:2]
            sheet[y : y + height, x : x + width] = picture
            write(sheet, x + (60 if i == 0 else 0), y - 10, name)
        write(sheet, GAP, (k * HIGH) + STRIP - 8, str(k + 1), 0.95, 2)
        if captions:
            write(sheet, 230, k * HIGH + STRIP - 9, captions[k], 0.75, 2)
        if k:
            sheet[k * HIGH - 2 : k * HIGH + 1] = 255
    return sheet


def code_of(sheet: str) -> str:
    """Letters in the corner of a sheet, so small that only who sees it at full size can read them"""
    letters = [c for c in string.ascii_uppercase if c not in "IOQJ"]
    return "".join(letters[number("code", sheet, i) % len(letters)] for i in range(4))


def draw(options):
    top, part = options.eval, options.part
    pool = Pool(top, part)
    print(f"{len(pool.photos)} photos to draw from")
    print(f"{pool.other_bird} left out, as the rules judge different birds")
    items = drawn(pool)
    everything = in_order(items, controls(pool, items))
    out = top / "cull/labels/sheets" / NAMES[part]
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.png"):
        old.unlink()
    count = -(-len(everything) // ROWS)
    print(f"{len(everything)} items on {count} sheets")
    if count > SHEETS:
        raise SystemExit("too many")
    rows = []
    for k in range(count):
        name, some = f"sheet-{k + 1:03}", everything[k * ROWS : (k + 1) * ROWS]
        sheet = draw_sheet(top, some)
        sheet[SIDE - 18 :, SIDE - 46 :] = 235
        write(sheet, SIDE - 40, SIDE - 6, code_of(name), 0.32)
        cv2.imwrite(str(out / f"{name}.png"), sheet)
        rows += [one | {"sheet": name, "item": i} for i, one in enumerate(some, 1)]
    keep(top / f"cull/labels/keys/{part}.csv", rows)
    shutil.copy(HERE / "INSTRUCTIONS.md", out)
    said, shown = author(), examples(author())
    for k in range(0, len(shown), ROWS):
        some = [item(pool.dev[photo]) for photo in shown[k : k + ROWS]]
        captions = [f"THE PHOTOGRAPHER: {said[one['photo']]}" for one in some]
        sheet = draw_sheet(top, some, captions)[: len(some) * HIGH]
        cv2.imwrite(str(out / f"example-{k // ROWS + 1}.png"), sheet)
    kinds = collections.Counter(
        (r.get("control") or r["stratum"], "again" if r["repeat"] else "") for r in rows
    )
    for (kind, again), n in sorted(kinds.items()):
        print(f"  {kind}{', again' if again else ''}: {n}")
    places = collections.defaultdict(list)
    for row in rows:
        places[row["photo"]].append(int(row["sheet"][-3:]))
    far = min(max(at) - min(at) for at in places.values() if len(at) > 1)
    print(f"What comes twice lies at least {far} sheets apart.")


def keep(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    how = {"restval": "", "extrasaction": "ignore", "lineterminator": "\n"}
    with path.open("w", newline="") as lines:
        out = csv.DictWriter(lines, KEY, **how)
        out.writeheader()
        for row in rows:
            out.writerow(row | {"weight": f"{row.get('weight', 0):.4f}"})


def key_of(options) -> list[dict]:
    path = options.eval / f"cull/labels/keys/{options.part}.csv"
    with path.open(newline="") as lines:
        return list(csv.DictReader(lines))


def look(options):
    """Contact sheets of what was drawn, each photo with its number in the table that is printed"""
    pool = Pool(options.eval, options.part)
    items = drawn(pool)
    items += controls(pool, items)[1::2]
    items += [item(pool.dev[photo]) for photo in examples(author())]
    options.out.mkdir(parents=True, exist_ok=True)
    each, cell = 30, 300
    for k in range(0, len(items), each):
        sheet = np.zeros((5 * cell, 6 * cell, 3), np.uint8)
        for i, one in enumerate(items[k : k + each]):
            pixels = answers.read_photo(options.eval / one["photo"])
            small, _ = fitting(pixels, cell - 6, cell - 26)
            x, y, white = i % 6 * cell, i // 6 * cell + 22, (255, 255, 255)
            sheet[y : y + small.shape[0], x : x + small.shape[1]] = small
            cv2.putText(sheet, str(k + i), (x, y - 5), 0, 0.6, white, 1, cv2.LINE_AA)
        cv2.imwrite(str(options.out / f"look-{k // each + 1:02}.jpg"), sheet)
    with (options.out / "look.csv").open("w") as lines:
        lines.writelines(f"{i},{one['photo']}\n" for i, one in enumerate(items))
    print(f"{len(items)} photos in {options.out}")


def page(options):
    """30 photos of iNaturalist from the sheets for the author, one of each photographer"""
    options.part = "test"
    pool = Pool(options.eval, options.part)
    shown = {
        row["photo"] for row in key_of(options) if row["stratum"].startswith("inat")
    }
    some = [p for p in pool.photos if p["photo"] in shown and p["kind"] == "head"]
    some.sort(key=lambda p: number("page", p["photo"]))
    files = rules.pl.read_parquet(HERE.parent / "sharpness/files.parquet")
    licence = {f"sharpness/{f['path']}": f["license"] for f in files.to_dicts()}
    chosen = {}
    for (low, high), count in PAGE.items():
        found = [p for p in some if low <= p[DRAWN_BY[0]] < high]
        found = [p for p in found if p["group"] not in chosen]
        found = list({p["group"]: p for p in reversed(found)}.values())
        found.sort(key=lambda p: number("page", p["photo"]))
        if len(found) < count:
            raise SystemExit(f"fewer than {count} from {low} to {high}")
        chosen |= {p["group"]: p for p in found[:count]}
    rows = [
        {"id": Path(p["photo"]).stem, "photo": str(options.eval / p["photo"])}
        | {"head": p["at"]["head"]["bbox"], "detail": p[RULE]}
        | {"thrown_out": bool(p[RULE] < LIMIT), "licence": licence[p["photo"]]}
        for p in sorted(chosen.values(), key=lambda p: number("page order", p["photo"]))
    ]
    options.out.write_text(json.dumps(rows, indent=1) + "\n")
    print(f"{len(rows)} photos in {options.out}")


# ── Answers ──────────────────────────────────────────────────


def read(options):
    given = {str(i): answers_of(judge) for i, judge in enumerate(options.judges, 1)}
    if len(given) != 2:
        raise SystemExit("name the answers of two judges")
    rows, missing, odd = key_of(options), collections.Counter(), collections.Counter()
    for row in rows:
        for i, judge in given.items():
            said = judge.get((row["sheet"], row["item"]))
            missing[i] += said is None
            code = code_of(row["sheet"]).lower()
            odd[i, "code"] += said is not None and said.get("code") != code
            for question, allowed in QUESTIONS.items():
                word = (said or {}).get(question, "")
                if said is not None and word not in allowed:
                    odd[i, question] += 1
                    word = ""
                row[f"{question}_{i}"] = word
        row["kind"] = "one"
    print(f"{len(rows)} items; not answered: {dict(missing)}")
    odd = {k: n for k, n in odd.items() if n}
    print("not allowed, or a wrong code:", odd or "none")
    wrong = sum(n for (_, question), n in odd.items() if question != "code")
    if (sum(missing.values()) or wrong) and not options.incomplete:
        raise SystemExit("not written; --incomplete writes what there is")
    names = [n for n in rows[0] if n not in ("sheet", "item")]
    with (HERE / f"labels/labels-{options.part}.csv").open("w", newline="") as lines:
        out = csv.DictWriter(lines, names, extrasaction="ignore", lineterminator="\n")
        out.writeheader()
        out.writerows(sorted(rows, key=lambda r: r["name"]))


def expect_of_test(options):
    """The same for the test, before beaker has run on it: its photographers give as many photos as the lists
    say, and of these as many are of each stratum, and good or duds, as on dev"""
    kept, dud, pool = [], [], Pool(options.eval, "dev")
    pool.part = "test"  # for its strata
    strata = pool.strata()
    said = {r["photo"]: r for r in table("labels-dev.csv") if r["repeat"] == "0"}
    files = rules.pl.read_parquet(HERE.parent / "sharpness/files.parquet")
    files = files.filter(rules.pl.col("source").is_in(answers.BIRDS))
    here = rules.pl.Series(
        [(options.eval / "sharpness" / p).exists() for p in files["path"]]
    )

    def most(some):
        return some.group_by("group").len()["len"].clip(upper_bound=MOST_EACH).sum()

    shoots = rules.pl.read_parquet(rules.SHOOTS)
    people = [
        shoots.filter(part=p)["who"].n_unique() for p in ("shoots-test", "shoots-dev")
    ]
    times = {"flickr": people[0] / people[1]}
    for source in answers.BIRDS:
        dev = files.filter(
            here & (files["source"] == source) & (files["split"] != "test3")
        )
        times[source] = most(files.filter(source=source, split="test3")) / most(dev)
    there_are = {kind: len(some) * times[kind[0]] for kind, some in strata.items()}
    quotas = quotas_of_test(there_are)
    for (source, kind), some in strata.items():
        there = there_are[source, kind]
        asked = min(there, quotas.get((source, kind), there))
        known = [said[p["photo"]] for p in some if p["photo"] in said]
        both = [
            sharpness.both(row, "verdict") for row in known if row["weight"] != "0.0000"
        ]
        shares = [both.count(word) / max(len(both), 1) for word in ("keep", "delete")]
        print(
            f"  {source}, {kind}: {asked:.0f} of {there:.0f}; good {shares[0]:.0%}, duds {shares[1]:.0%}"
        )
        if kind != "no bird":
            kept.append((asked * shares[0], there / asked))
            dud.append((asked * shares[1], there / asked))
    for name, some, shares in (
        ("good", kept, (0.02, 0.03, 0.036, 0.04, 0.048)),
        ("duds", dud, (0.8,)),
    ):
        count, weight = np.array(some).T
        many = (count @ weight) ** 2 / (count @ weight**2)
        print(f"{name}: {count.sum():.0f}, as good as {many:.0f}", end="")
        for share in shares:
            low, high = sharpness.exact_95(share, many)
            print(f"; {100 * share:g}% gets {low:.0%} to {high:.0%}", end="")
            if name == "good":
                # As if all weighed the same
                most = int(rules.MOST_LOST * count.sum())
                passes = binom.cdf(most, round(count.sum()), share)
                print(f" and passes in {passes:.0%}", end="")
        print()


def expect(options):
    """What the intervals will be if the judges draw the line where the author does: kept from √s/e of
    13, deleted under 8.6, and one in ten otherwise"""
    if options.part == "test":
        return expect_of_test(options)
    here = photos(options.eval, PARTS[options.part])
    about = {p["photo"]: judged(p["row"]) for p in here}
    asked = [r for r in key_of(options) if r["repeat"] == "0"]
    asked = [r for r in asked if r["stratum"] not in ("", "author")]
    value = np.array([about[r["photo"]]["√s/e"] for r in asked])
    weight = np.array([float(r["weight"]) for r in asked])
    source = np.array([r["stratum"].split(",")[0] for r in asked])
    for name, mask, wanted in (
        ("kept", value >= 13, 0.04),
        ("deleted", value < 8.6, 0.6),
    ):
        for where in ("all", *np.unique(source)):
            some = weight[mask & ((where == "all") | (source == where))] * 0.9
            if len(some):
                many = 0.9 * some.sum() ** 2 / (some**2).sum()
                low, high = sharpness.exact_95(wanted, round(many))
                print(f"{name}, {where}: {len(some)}, as good as {many:.0f}", end="; ")
                print(f"{wanted:.0%} gets {low:.0%} to {high:.0%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    steps = {f.__name__: f for f in (draw, look, expect, page, read)}
    parser.add_argument("step", choices=steps)
    parser.add_argument("eval", type=Path)
    parser.add_argument("judges", type=Path, nargs="*")
    parser.add_argument("--part", choices=PARTS, default="dev")
    parser.add_argument("--incomplete", action="store_true")
    options = parser.parse_args()
    if options.step in ("look", "page"):
        (options.out,) = options.judges
    steps[options.step](options)


if __name__ == "__main__":
    main()
