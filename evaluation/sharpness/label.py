# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "opencv-python-headless", "polars", "scipy"]
# ///
"""A blind labelling job: sheets of crops without source, label or beaker's answer.

    uv run label.py sheets FOLDER --part dev         # after score.py run
    uv run label.py sheets FOLDER --part dev --more  # Commons photos that were downloaded since
    uv run label.py read FOLDER --part dev labels/dev-A.csv labels/dev-B.csv
    uv run label.py person FOLDER --part dev         # the same questions for a person

`sheets` draws the crops that beaker judges and writes FOLDER/labels/sheets/<a neutral name>/*.png,
and the key to FOLDER/labels/keys/<part>.csv, which the judges do not get. Mixed in are controls whose
answer is known, and a tenth of the items a second time. INSTRUCTIONS.md, copied to FOLDER/labels,
tells the judges what to do. Their answers are in labels/, and `read` writes labels-<part>.csv.

`person` writes data/<part>-person.html, a page that works without a network, with 150 of the crops and
100 of the pairs. It saves <part>-person.csv, which belongs in labels/. After another `read`, `score.py
report` says how far the judges and beaker agree with the person.
"""

import argparse
import base64
import collections
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

import answers
from answers import corners, main_bird, pixels_of, read_lines, read_photo

HERE = Path(__file__).parent
SHEETS = 130  # at most, for one part
MORE = 30  # at most, for photos that arrive later
MOST_PAIRS = 120  # so that half of the sheets are left for single crops
WIDE, HIGH = 400, 450  # of a cell; a sheet has three by two
PICTURE = 384  # pixels of the longer side of a picture
STRIP = 40  # above each picture, for its number
LARGEST = 3  # times that a small crop is enlarged
MARGIN = 0.1  # round the box, in lengths of the box
# More items than chance gives, for questions about rare ones. score.py keeps them out of the rest.
SMALL = {(24, 32): 20, (32, 48): 10}  # short sides in pixels
HEADLESS = 30
# How many controls of each kind. dpdd and realblur are squares of which physics says which is sharper.
CONTROLS = {"made sharp": 10, "made blurred": 10}
FOR_PERSON = {"one": 150, "two": 100}
PAIRS = {"dpdd": 8, "realblur": 8, "blurred on purpose": 8, "the same twice": 4}
# Not "dev" and "test1": a judge who reads the folder's name learns nothing.
NAMES = {"dev": "oak", "test1": "elm", "test2": "ash", "test3": "fir"}
QUESTIONS = {
    "one": {
        "shows": ("head", "body", "none"),
        "sharpness": ("sharp", "soft", "blurred", "unsure"),
        "cause": ("none", "focus", "motion", "other"),
        "grain": ("none", "some", "strong"),
        "plumage": ("plain", "patterned", "unsure"),
        "elsewhere": ("yes", "no"),
    },
    "two": {"sharper": ("a", "b", "same", "unsure"), "keep": ("a", "b", "same")},
}


def number(*what) -> int:
    text = "|".join(["beaker-label", *map(str, what)])
    return int(hashlib.sha256(text.encode()).hexdigest()[:12], 16)


# Pictures ---------------------------------------------------------------------------------------------


def shown(folder: Path, name: str, bird: dict, part: str) -> tuple[np.ndarray, tuple]:
    """The crop of a head or bird, with a margin, and its middle: the eye, if one was found."""
    pixels = read_photo(folder / name)
    box = corners(bird[part]["bbox"] if part == "head" else bird["bbox"])
    more = MARGIN * max(box[2:] - box[:2])
    x, y, w, h = pixels_of(box + (-more, -more, more, more), *pixels.shape[1::-1])
    eyes = bird.get("eyes") if part == "head" else None
    centre = corners(eyes[0]["bbox"]) if eyes else box
    middle = (centre[:2] + centre[2:]) / 2 - (x, y)
    return pixels[y : y + h, x : x + w], tuple(middle)


def reduced(pixels: np.ndarray, times: int) -> np.ndarray:
    height, width = (n // times * times for n in pixels.shape[:2])
    size = (width // times, height // times)
    return cv2.resize(pixels[:height, :width], size, interpolation=cv2.INTER_AREA)


def as_saved(pixels: np.ndarray) -> np.ndarray:
    """After it was a JPEG, like the others"""
    data = np.frombuffer(answers.as_jpeg(pixels, 92), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def views(
    pictures: list[tuple[np.ndarray, tuple]],
) -> list[list[tuple[str, np.ndarray]]]:
    """What is drawn of each picture, at the same scale for all. Pixels are repeated, not smoothed. Of
    a large picture there are two views: all of it, made smaller, and a part at full size."""
    longest = max(max(pixels.shape[:2]) for pixels, _ in pictures)
    drawn = []
    for pixels, (x, y) in pictures:
        if longest <= PICTURE:
            times = min(PICTURE // longest, LARGEST)
            larger = pixels.repeat(times, 0).repeat(times, 1)
            drawn.append([(f"x{times}", larger)])
            continue
        times = -(-longest // PICTURE)
        height, width = pixels.shape[:2]
        left = int(np.clip(x - PICTURE / 2, 0, max(width - PICTURE, 0)))
        top = int(np.clip(y - PICTURE / 2, 0, max(height - PICTURE, 0)))
        part = pixels[top : top + PICTURE, left : left + PICTURE]
        drawn.append([(f"all, 1/{times}", reduced(pixels, times)), ("part, x1", part)])
    return drawn


def draw(sheet: np.ndarray, column: int, row: int, label: str, parts):
    for i, (scale, pixels) in enumerate(parts):
        x, y = (column + i) * WIDE + 8, row * HIGH
        text = label if i == 0 else ""
        cv2.putText(sheet, text, (x, y + 30), 0, 0.95, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(sheet, scale, (x + 90, y + 29), 0, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        height, width = pixels.shape[:2]
        sheet[y + STRIP : y + STRIP + height, x : x + width] = pixels


# What is asked ------------------------------------------------------------------------------------------


class Crops:
    """Items made of the birds that beaker found in one part. An item is a dictionary for the key, with
    `pictures`, a function that makes them."""

    def __init__(self, folder: Path, part: str, run: str = "now"):
        self.folder, self.part = folder, part
        self.files = {
            r["path"]: r for r in answers.photos(folder, part, answers.BIRDS).to_dicts()
        }
        found = read_lines(folder / "runs" / run / part / "detect.jsonl")
        self.rows = {row["photo"]: row for row in found if row.get("birds")}
        self.birds = {name: main_bird(row) for name, row in self.rows.items()}

    def order(self, names, why: str) -> list[str]:
        return sorted(names, key=lambda name: number(why, name))

    def box(self, name: str) -> str:
        return " ".join(f"{v:.1f}" for v in corners(self.birds[name]["bbox"]))

    def side(self, name: str) -> int:
        """Short side of what beaker judges, in pixels"""
        return self.birds[name].get("sharpness", {}).get("pixels", 0)

    def part_of(self, *names) -> str:
        """A head is compared with a head, or else the birds are."""
        return "head" if all("head" in self.birds[n] for n in names) else "bird"

    def one(self, name: str, extra: str = "") -> dict:
        part = self.part_of(name)
        return {
            "kind": "one",
            "photo": name,
            "box": self.box(name),
            "extra": extra,
            "pictures": lambda: [shown(self.folder, name, self.birds[name], part)],
        }

    def two(self, first: str, second: str, extra: str = "") -> dict:
        part = self.part_of(first, second)
        return {
            "kind": "two",
            "photo": first,
            "other": second,
            "extra": extra,
            "box": self.box(first),
            "other_box": self.box(second),
            "pictures": lambda: [
                shown(self.folder, n, self.birds[n], part) for n in (first, second)
            ],
        }

    def singles(self) -> list[dict]:
        """In turn from each source and label, so that any number of them from the start is balanced."""
        lists = collections.defaultdict(list)
        for name in self.order(self.birds, "take"):
            file = self.files[name]
            if file["truth"]:
                lists[file["source"], file["truth"]].append(name)
        ranks = [
            (i, number(*kind), n)
            for kind, of in lists.items()
            for i, n in enumerate(of)
        ]
        return [self.one(name) for _, _, name in sorted(ranks)]

    def pairs(self) -> list[dict]:
        """With several birds it is not clear which two to compare, so there must be one in each."""
        photos = collections.defaultdict(list)
        for name in self.order(self.files, "side"):
            if self.files[name]["pair"]:
                photos[self.files[name]["pair"]].append(name)
        one_bird = [
            pair
            for pair in photos.values()
            if all(len(self.rows.get(name, {}).get("birds", [])) == 1 for name in pair)
        ]
        # Those with one head are rare, so all of them are asked about.
        heads = [sum("head" in self.birds[name] for name in pair) for pair in one_bird]
        rest = zip(one_bird[MOST_PAIRS:], heads[MOST_PAIRS:])
        print(f"{len(one_bird)} pairs with one bird in each photo")
        return [
            *(self.two(*pair) for pair in one_bird[:MOST_PAIRS]),
            *(self.two(*pair, "one head") for pair, count in rest if count == 1),
        ]

    def rare(self, taken: set[str]) -> list[dict]:
        """Small crops, and birds without a head"""
        names = [n for n in self.order(self.birds, "rare") if n not in taken]
        groups = [
            ("small", most, [n for n in names if low <= self.side(n) < high])
            for (low, high), most in SMALL.items()
        ]
        headless = [
            n for n in names if "head" not in self.birds[n] and self.side(n) >= 48
        ]
        groups.append(("headless", HEADLESS, headless))
        return [self.one(n, extra) for extra, most, of in groups for n in of[:most]]

    def large(self, taken: set[str]) -> list[tuple["Crops", str]]:
        """Photos to make controls of, the best last"""
        large = [
            name
            for name in self.order(self.birds, "control")
            if self.files[name]["truth"] not in ("blurry", "not sharp")
            and self.side(name) >= 180
        ]
        # Popped from the end: a photo that is asked about only if there are no others.
        large.sort(key=lambda name: name not in taken)
        return [(self, name) for name in large]

    def controls(self, large: list[tuple["Crops", str]], counts: dict) -> list[dict]:
        """From large crops, made smaller, which makes them sharper."""
        large = list(large)
        wanted = [k for k, n in counts.items() for _ in range(n)]
        squares = {
            source: self.order(
                {
                    s["pair"]: s["photo"]
                    for s in answers.true_blurs(self.folder, self.part)
                    if s["source"] == source
                    and s["sigma"] >= 2
                    and s["explained"] > 0.7
                }.values(),
                "control",
            )
            for source in answers.SQUARES
        }
        twice = {
            p["pair"]: p["paths"] for p in answers.taken_twice(self.folder, self.part)
        }
        made = []
        for i, control in enumerate(wanted):
            if control in answers.SQUARES:
                if not squares[control]:
                    continue
                photo = squares[control].pop()
                pair, _, place = photo.rpartition("/")
                pictures = self.square(twice[pair], place)
                about = {
                    "kind": "two",
                    "photo": f"{photo}/sharp",
                    "other": f"{photo}/blurred",
                }
                truth = "first"
            else:
                if not large:
                    continue
                crops, photo = large.pop()
                pictures = crops.changed(photo, control)
                truth = {"made sharp": "sharp", "made blurred": "blurred"}.get(control)
                about = {"kind": "one" if truth else "two", "photo": photo}
                if truth is None:
                    about["other"] = photo
                    truth = "same" if control == "the same twice" else "first"
            made.append(
                about | {"control": control, "truth": truth, "pictures": pictures}
            )
        return made

    def square(self, paths: list[str], place: str):
        def pictures():
            sharp, blurred = (read_photo(self.folder / path) for path in paths)
            cut = next(
                (a, b) for p, a, b in answers.squares(sharp, blurred) if p == place
            )
            return [(pixels, (0, 0)) for pixels in cut]

        return pictures

    def changed(self, name: str, how: str):
        def pictures():
            bird = self.birds[name]
            crop, middle = shown(self.folder, name, bird, self.part_of(name))
            if how == "blurred at full size":  # 1 px becomes 2.2 px
                made = [crop, cv2.GaussianBlur(crop, (0, 0), 2)]
                return [(as_saved(p), middle) for p in made]
            least, side = (3, 120) if how == "made sharp" else (2, 190)
            small = reduced(crop, max(least, -(-max(crop.shape[:2]) // side)))
            blurred = cv2.GaussianBlur(small, (0, 0), 4 if how == "made blurred" else 2)
            made = {
                "made sharp": [small],
                "made blurred": [blurred],
                "blurred on purpose": [small, blurred],
                "the same twice": [small, small],
            }[how]
            return [(as_saved(p), (0, 0)) for p in made]

        return pictures


# Sheets -------------------------------------------------------------------------------------------------


def arrange(items: list[dict]) -> list[list[dict]]:
    """Each item gets the first free place in the order given. An item is one or two cells wide, and a
    pair is two high."""
    sheets, free = [], {}
    for item in items:
        kind, width = item["kind"], item["width"]
        rows = 2 if kind == "one" else 1
        spots = [
            (s, row)
            for (s, row), left in free.items()
            if left >= width and sheets[s][0]["kind"] == kind and s >= len(sheets) - 4
        ]
        if not spots:
            sheets.append([])
            for row in range(rows):
                free[len(sheets) - 1, row] = 3
            spots = [(len(sheets) - 1, 0)]
        s, row = min(spots)
        # A copy, because the same items are arranged again and again
        sheets[s].append(item | {"row": row, "column": 3 - free[s, row]})
        free[s, row] -= width
    return sheets


def prepared(items: list[dict]) -> list[dict]:
    """Adds names, the second time that a tenth is asked, and the order."""
    for item in items:
        what = [
            item["kind"],
            item.get("control", ""),
            item["photo"],
            item.get("other", ""),
        ]
        item["name"] = f"{number('name', *what):012x}"
        item |= {"repeat": 0, "swapped": bool(number("swap", item["name"]) % 2)}
        item["at"] = number("at", item["name"]) / 16**12
        if "width" not in item:
            longest = max(max(pixels.shape[:2]) for pixels, _ in item["pictures"]())
            item["width"] = 1 + (longest > PICTURE)
    asked = [item for item in items if not item.get("control")]
    second = []
    for kind in ("one", "two"):
        chosen = sorted(
            (i for i in asked if i["kind"] == kind),
            key=lambda i: number("again", i["name"]),
        )
        for item in chosen[: round(len(chosen) / 10)]:
            # Half a set away from the first time, and a pair the other way round
            second.append(
                item
                | {
                    "name": item["name"] + "+",
                    "repeat": 1,
                    "at": (item["at"] + 0.5) % 1,
                }
                | {"swapped": not item["swapped"]}
            )
    return sorted([*items, *second], key=lambda i: (i["kind"], i["at"]))


KEY = (
    "name kind sheet item repeat swapped control truth extra photo other box other_box"
)


def sheets(options):
    crops = Crops(options.folder, options.part)
    out = options.folder / "labels/sheets" / NAMES[options.part]
    key = options.folder / "labels/keys" / f"{options.part}.csv"
    singles = crops.singles()
    if options.more:
        with key.open(newline="") as f:
            old = list(csv.DictReader(f))
        asked = {row["photo"] for row in old}
        singles = [
            i for i in singles if "/commons/" in i["photo"] and i["photo"] not in asked
        ]
        best, count = fitting(singles, [], MORE)
        first = max(int(row["sheet"][-3:]) for row in old if row["kind"] == "one") + 1
        write(best, out.with_name(out.name + "-more"), key, old, first)
        print(f"{count} of {len(singles)} more single crops")
        return
    pairs = crops.pairs()
    taken = {i["photo"] for i in singles[: SHEETS * 3]} | {
        i[side] for i in pairs for side in ("photo", "other")
    }
    more = crops.rare(taken)
    large = crops.large(taken | {i["photo"] for i in more})
    controls = crops.controls(large, CONTROLS | PAIRS)
    # Single crops that may be needed for something rare are not drawn twice.
    rare = {i["photo"] for i in more}
    singles = [i for i in singles if i["photo"] not in rare]
    best, count = fitting(singles, [*pairs, *more, *controls], SHEETS)
    write(best, out, key, [], 1)
    print(f"{count} of {len(singles)} single crops")


def fitting(singles: list[dict], others: list[dict], most: int) -> tuple[list, int]:
    """Sheets with the `others` and as many single crops as there is room for, and how many"""
    few, many, best = 0, len(singles), ([], 0)
    while few <= many:
        half = (few + many) // 2
        made = arrange(prepared([*singles[:half], *others]))
        if len(made) <= most:
            few, best = half + 1, (made, half)
        else:
            many = half - 1
    return best


def write(sheets, out: Path, key: Path, rows: list[dict], first: int, also=()):
    """The sheets, numbered from `first`, and the key, with `rows` that were there before and the columns
    `also`. An item with `mirror` is the other way round the second time."""
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.png"):
        old.unlink()
    made, numbers = [], collections.Counter()
    for items in sheets:
        kind = items[0]["kind"]
        name = f"{kind}-{numbers[kind] + first:03}"
        numbers[kind] += 1
        sheet = np.full((2 * HIGH, 3 * WIDE, 3), 128, np.uint8)
        places = sorted(items, key=lambda i: (i["row"], i["column"]))
        for i, item in enumerate(places, 1):
            pictures = item["pictures"]()
            if item["swapped"]:
                pictures.reverse()
            for k, parts in enumerate(views(pictures)):
                if item["repeat"] and item.get("mirror"):
                    parts = [(scale, pixels[:, ::-1]) for scale, pixels in parts]
                label = str(i) if kind == "one" else f"{i}{'AB'[k]}"
                row = item["row"] if kind == "one" else k
                draw(sheet, item["column"], row, label, parts)
            made.append(item | {"sheet": name, "item": i})
        cv2.imwrite(str(out / f"{name}.png"), sheet)
    shutil.copy(HERE / "INSTRUCTIONS.md", out.parents[1])
    key.parent.mkdir(parents=True, exist_ok=True)
    with key.open("w", newline="") as f:
        names = [*KEY.split(), *also]
        table = csv.DictWriter(f, names, extrasaction="ignore", restval="")
        table.writeheader()
        table.writerows([*rows, *made])
    print(f"{len(sheets)} sheets in {out}")
    kinds = collections.Counter(
        (i["kind"], i.get("control") or i.get("extra") or "asked", i["repeat"])
        for i in made
    )
    for (kind, what, repeat), n in sorted(kinds.items()):
        print(f"  {kind}, {what}{', again' if repeat else ''}: {n}")
    return made


def person(options):
    """Crops and pairs that the judges had too, without the rare ones, the controls and the repeats"""
    crops = Crops(options.folder, options.part)
    with (options.folder / "labels/keys" / f"{options.part}.csv").open(newline="") as f:
        key = [
            r
            for r in csv.DictReader(f)
            if r["repeat"] == "0" and not r["control"] and not r["extra"]
        ]
    items = []
    for kind, most in FOR_PERSON.items():
        rows = [r for r in key if r["kind"] == kind]
        for row in sorted(rows, key=lambda r: number("person", r["name"]))[:most]:
            names = [row["photo"], *filter(None, [row["other"]])]
            pictures = crops.two(*names) if kind == "two" else crops.one(*names)
            pictures = pictures["pictures"]()
            if row["swapped"] == "True":
                pictures.reverse()
            drawn = [
                [as_data(scale, pixels) for scale, pixels in parts]
                for parts in views(pictures)
            ]
            items.append(
                {k: row[k] for k in ("kind", "sheet", "item")} | {"pictures": drawn}
            )
    out = HERE / "data" / f"{options.part}-person.html"  # which Git ignores
    out.parent.mkdir(exist_ok=True)
    page = (HERE / "person.html").read_text()
    page = page.replace("{{items}}", json.dumps(items)).replace(
        "{{part}}", options.part
    )
    out.write_text(page)
    print(f"{out}: {len(items)} questions, {out.stat().st_size / 1e6:.0f} MB")


def as_data(scale: str, pixels: np.ndarray) -> dict:
    """A picture for the page, which repeats the pixels itself"""
    height, width = pixels.shape[:2]
    times = int(scale[1:]) if scale[0] == "x" else 1
    png = cv2.imencode(".png", pixels[::times, ::times])[1]
    source = "data:image/png;base64," + base64.b64encode(png).decode()
    return {"scale": scale, "width": width, "height": height, "src": source}


# Answers ------------------------------------------------------------------------------------------------


def answers_of(judge: Path) -> dict:
    """(sheet, item) → answers, from a CSV file or from all of those in a folder"""
    given = {}
    for path in sorted(judge.glob("*.csv")) if judge.is_dir() else [judge]:
        with path.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f, skipinitialspace=True):
                row = {k: (v or "").strip().lower() for k, v in row.items() if k}
                sheet = row.get("sheet", "").removesuffix(".png")
                given[sheet, row.get("item", "")] = row
    return given


def read(options):
    if len(options.judges) != 2:
        raise SystemExit("name the answers of two judges")
    given = {str(i): answers_of(judge) for i, judge in enumerate(options.judges, 1)}
    # A person answers fewer questions, about some of the items.
    person = HERE / "labels" / f"{options.part}-person.csv"
    if person.exists():
        given["person"] = answers_of(person)
    missing, odd, table = collections.Counter(), collections.Counter(), []
    with (options.folder / "labels/keys" / f"{options.part}.csv").open(newline="") as f:
        key = list(csv.DictReader(f))
    for row in key:
        for i, judge in given.items():
            said = judge.get((row["sheet"], row["item"]))
            missing[i] += said is None
            for question, allowed in QUESTIONS[row["kind"]].items():
                if i == "person" and question not in ("sharpness", "sharper"):
                    continue
                word = (said or {}).get(question, "")
                if said is not None and word not in allowed:
                    odd[i, question] += 1
                    word = ""
                if row["kind"] == "two" and word in ("a", "b"):
                    word = ("first", "second")[
                        (word == "b") != (row["swapped"] == "True")
                    ]
                row[f"{question}_{i}"] = word
        table.append(
            {k: v for k, v in row.items() if k not in ("sheet", "item", "swapped")}
        )
    print(f"{len(table)} items; not answered: {dict(missing)}")
    del missing["person"]
    print("answers that are not allowed:", dict(odd) or "none")
    if any(missing.values()) and not options.incomplete:
        raise SystemExit("not written; --incomplete writes what there is")
    names = list({name: None for row in table for name in row})
    with (HERE / f"labels-{options.part}.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, names, restval="", lineterminator="\n")
        out.writeheader()
        out.writerows(sorted(table, key=lambda r: (r["kind"], r["name"])))


def main():
    arguments = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    arguments.add_argument("step", choices=["sheets", "read", "person"])
    arguments.add_argument("folder", type=Path)
    arguments.add_argument(
        "judges", type=Path, nargs="*", help="a CSV file each, or a folder of them"
    )
    arguments.add_argument("--part", required=True, choices=list(NAMES))
    arguments.add_argument("--more", action="store_true")
    arguments.add_argument("--incomplete", action="store_true")
    options = arguments.parse_args()
    {"sheets": sheets, "read": read, "person": person}[options.step](options)


if __name__ == "__main__":
    sys.exit(main())
