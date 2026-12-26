# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "opencv-python-headless", "polars", "scipy"]
# ///
"""A blind labelling job: sheets of crops without source, label or beaker's answer.

    uv run label.py sheets FOLDER --part dev         # after score.py run
    uv run label.py read FOLDER --part dev JUDGE-1 JUDGE-2

`sheets` draws the crops that beaker judges and writes FOLDER/labels/sheets/<a neutral name>/*.png,
and the key to FOLDER/labels/keys/<part>.csv, which the judges do not get. Mixed in are controls whose
answer is known, and a tenth of the items a second time. INSTRUCTIONS.md, copied to FOLDER/labels,
tells the judges what to do. Each hands in a folder with CSV files. `read` writes labels-<part>.csv.
"""

import argparse
import collections
import csv
import hashlib
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

import answers
from answers import corners, main_bird, pixels_of, read_lines, read_photo

HERE = Path(__file__).parent
SHEETS = 130  # at most, for one part
MOST_PAIRS = 120  # so that half of the sheets are left for single crops
WIDE, HIGH = 400, 450  # of a cell; a sheet has three by two
PICTURE = 384  # pixels of the longer side of a picture
STRIP = 40  # above each picture, for its number
LARGEST = 3  # times that a small crop is enlarged
MARGIN = 0.1  # round the box, in lengths of the box
SMALL = 20  # more crops of each size that beaker may call too small
# How many controls of each kind. dpdd and realblur are squares of which physics says which is sharper.
CONTROLS = {"made sharp": 10, "made blurred": 10}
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

    def __init__(self, folder: Path, part: str):
        self.folder, self.part = folder, part
        self.files = {
            r["path"]: r for r in answers.photos(folder, part, answers.BIRDS).to_dicts()
        }
        found = read_lines(folder / "runs/now" / part / "detect.jsonl")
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

    def two(self, first: str, second: str) -> dict:
        part = self.part_of(first, second)
        return {
            "kind": "two",
            "photo": first,
            "other": second,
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
        return [self.two(*pair) for pair in one_bird]

    def small(self, taken: set[str]) -> list[dict]:
        names = [n for n in self.order(self.birds, "small") if n not in taken]
        return [
            self.one(name, "small")
            for low, high in ((24, 32), (32, 48), (48, 64))
            for name in [n for n in names if low <= self.side(n) < high][:SMALL]
        ]

    def controls(self, taken: set[str]) -> list[dict]:
        """From large crops, made smaller, which makes them sharper."""
        large = [
            name
            for name in self.order(self.birds, "control")
            if self.files[name]["truth"] not in ("blurry", "not sharp")
            and self.side(name) >= 180
        ]
        # Popped from the end: a photo that is asked about only if there are no others.
        large.sort(key=lambda name: name not in taken)
        wanted = [k for k, n in (CONTROLS | PAIRS).items() for _ in range(n)]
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
                photo = large.pop()
                pictures = self.changed(photo, control)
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
            crop, _ = shown(self.folder, name, bird, self.part_of(name))
            times = max(2, -(-max(crop.shape[:2]) // 190))
            small = reduced(crop, times * 2 if how == "made sharp" else times)
            sigma = max(3, 0.04 * min(small.shape[:2]))
            blurred = cv2.GaussianBlur(small, (0, 0), sigma)
            made = {
                "made sharp": [small],
                "made blurred": [blurred],
                "blurred on purpose": [small, blurred],
                "the same twice": [small, small],
            }[how]
            # Saved as a JPEG like the others
            saved = [np.frombuffer(answers.as_jpeg(p, 92), np.uint8) for p in made]
            return [(cv2.imdecode(p, cv2.IMREAD_COLOR), (0, 0)) for p in saved]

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
        item["row"], item["column"] = row, 3 - free[s, row]
        free[s, row] -= width
        sheets[s].append(item)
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


def sheets(options):
    crops = Crops(options.folder, options.part)
    singles, possible = crops.singles(), crops.pairs()
    pairs = possible[:MOST_PAIRS]
    taken = {i["photo"] for i in singles[: SHEETS * 3]} | {
        i[side] for i in pairs for side in ("photo", "other")
    }
    more = crops.small(taken | {i["photo"] for i in singles})
    controls = crops.controls(taken | {i["photo"] for i in more})
    # As many single crops as there is room for
    few, many, best = 0, len(singles), []
    while few <= many:
        half = (few + many) // 2
        made = arrange(prepared([*singles[:half], *pairs, *more, *controls]))
        if len(made) <= SHEETS:
            few, best, count = half + 1, made, half
        else:
            many = half - 1
    out = options.folder / "labels/sheets" / NAMES[options.part]
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.png"):
        old.unlink()
    key, numbers = [], collections.Counter()
    for items in best:
        kind = items[0]["kind"]
        numbers[kind] += 1
        name = f"{kind}-{numbers[kind]:03}"
        sheet = np.full((2 * HIGH, 3 * WIDE, 3), 128, np.uint8)
        for i, item in enumerate(
            sorted(items, key=lambda i: (i["row"], i["column"])), 1
        ):
            pictures = item["pictures"]()
            if item["swapped"]:
                pictures.reverse()
            for k, parts in enumerate(views(pictures)):
                label = str(i) if kind == "one" else f"{i}{'AB'[k]}"
                row = item["row"] if kind == "one" else k
                draw(sheet, item["column"], row, label, parts)
            key.append(item | {"sheet": name, "item": i})
        cv2.imwrite(str(out / f"{name}.png"), sheet)
    shutil.copy(HERE / "INSTRUCTIONS.md", options.folder / "labels")
    to = options.folder / "labels/keys" / f"{options.part}.csv"
    to.parent.mkdir(parents=True, exist_ok=True)
    names = "name kind sheet item repeat swapped control truth extra photo other box other_box"
    with to.open("w", newline="") as f:
        table = csv.DictWriter(f, names.split(), extrasaction="ignore", restval="")
        table.writeheader()
        table.writerows(key)
    kinds = collections.Counter(
        (i["kind"], i.get("control") or i.get("extra") or "asked", i["repeat"])
        for i in key
    )
    print(f"{len(best)} sheets in {out}")
    print(
        f"{count} of {len(singles)} single crops; {len(pairs)} of {len(possible)} pairs with one bird "
        "in each photo"
    )
    for (kind, what, repeat), n in sorted(kinds.items()):
        print(f"  {kind}, {what}{', again' if repeat else ''}: {n}")


# Answers ------------------------------------------------------------------------------------------------


def answers_of(judge: Path) -> dict:
    """(sheet, item) → answers, from all CSV files in the judge's folder"""
    given = {}
    for path in sorted(judge.glob("*.csv")):
        with path.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f, skipinitialspace=True):
                row = {k: (v or "").strip().lower() for k, v in row.items() if k}
                sheet = row.get("sheet", "").removesuffix(".png")
                given[sheet, row.get("item", "")] = row
    return given


def read(options):
    if len(options.judges) != 2:
        raise SystemExit("name the folders of two judges")
    given = [answers_of(judge) for judge in options.judges]
    missing, odd, table = collections.Counter(), collections.Counter(), []
    with (options.folder / "labels/keys" / f"{options.part}.csv").open(newline="") as f:
        key = list(csv.DictReader(f))
    for row in key:
        for i, judge in enumerate(given, 1):
            said = judge.get((row["sheet"], row["item"]))
            missing[i] += said is None
            for question, allowed in QUESTIONS[row["kind"]].items():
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
    print(
        f"{len(table)} items; not answered by judge 1 and 2: {missing[1]}, {missing[2]}"
    )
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
    arguments.add_argument("step", choices=["sheets", "read"])
    arguments.add_argument("folder", type=Path)
    arguments.add_argument(
        "judges", type=Path, nargs="*", help="a folder of CSV files each"
    )
    arguments.add_argument("--part", required=True, choices=list(NAMES))
    arguments.add_argument("--incomplete", action="store_true")
    options = arguments.parse_args()
    {"sheets": sheets, "read": read}[options.step](options)


if __name__ == "__main__":
    sys.exit(main())
