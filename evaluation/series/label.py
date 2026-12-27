# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "pillow", "polars", "scipy"]
# ///
"""A blind labelling job: sheets of shots that show neither source, time, part nor beaker's answer.

    alias label="uv run --with-requirements label.py python -I label.py"
    label sheets DIR --part dev               after score.py facts
    label person DIR --part dev               the same questions, fewer, as a web page for a person
    label read DIR --part dev JUDGE JUDGE [--person FILE]

The questions of the second round are drawn by second.py, and `read` like these, with `--name dev-2` for
those of dev.

`sheets` writes DIR/labels/sheets/<a neutral name>/*.png and the key, which judges do not get, to
DIR/labels/keys/<name>.csv, where the name is that of the part. Mixed in are controls whose answer is known,
and a tenth of the questions a second time. INSTRUCTIONS.md, copied to DIR/labels, tells the judges what to
do. Each hands in a folder with CSV files. `read` turns them into labels-<name>.csv.
"""

import argparse
import base64
import csv
import hashlib
import io
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from score import (  # noqa: E402
    AS_USERS,
    JUDGES,
    PARTS,
    PERSON,
    Facts,
    Rules,
    computed,
    corners,
    follows,
    neighbours,
)

SHEETS = 130  # at most, for one part
SIDE = 1200  # pixels of a sheet
ROWS = {"two": 6, "more": 3}  # on a sheet
COLUMNS = 4  # shots in a row of a series
MOST = 12  # shots of a series; of longer ones so many are drawn
GAP = 4
TINY = 100  # pixels; the detail of a shorter bird is enlarged
ROUND_IT = 1.2  # of a head that would not fit, so much more is shown
# Of each kind at most so many, drawn by hash. What room is left goes to the first two in equal parts,
# because they decide how often shots are joined wrongly.
FILL = ["flickr to 5 s", "pairs"]
QUOTAS = {
    "two": {
        "flickr 5 to 30 s": 60,
        "flickr longer": 20,
        "framing turned": 40,
        "framing zoom": 45,
        "commons two": 80,
        "drift": 15,
    },
    "more": {"commons": 45, "flickr": 25, "archive": 15},
}
CONTROLS = {
    "two": {"the same twice": 10, "two people": 10, "blurred, of two": 8},
    "more": {"blurred, of more": 7, "a stranger": 5},
}
# By how much, as a share of the longer side.
BLUR = {"blurred": 1 / 200, "a little blurred": 1 / 600}
QUESTIONS = {
    "two": {
        "bird": ("yes", "no", "unsure"),
        "one": ("yes", "no", "unsure"),
        "best": None,
        "reject": None,
    },
    "more": {
        "bird": ("yes", "no", "unsure"),
        "groups": None,
        "best": None,
        "reject": None,
    },
}
FOR_PERSON = {"two": 100, "more": 50}


def number(*what):
    text = "|".join(["beaker-series-label", *map(str, what)])
    return int(hashlib.sha256(text.encode()).hexdigest()[:12], 16)


def by_hash(things, why):
    return sorted(things, key=lambda thing: number(why, thing))


# ── What is asked ────────────────────────────────────────────


class Questions:
    controls_of = CONTROLS

    def __init__(self, folder, part):
        self.folder, self.part = folder, part
        self.facts = Facts(folder, part)
        self.photos = self.facts.photos
        # As the program does it, which `score.py check` shows on dev.
        self.places = computed(self.facts, Rules(), own=False)

    def path(self, name):
        photo = self.photos[name]
        return (
            self.folder
            / f"photos/{self.part}/{photo['source']}/{photo['set']}/{name}.jpg"
        )

    def pause(self, a, b):
        return (self.photos[b]["when"] - self.photos[a]["when"]).total_seconds()

    def lists(self):
        """All that could be asked: kind → stratum → tuples of shots by time."""
        two, more = defaultdict(list), defaultdict(list)
        for pair in neighbours(self.facts, "flickr"):
            pause = self.pause(*pair)
            when = "to 5 s" if pause <= 5 else "5 to 30 s" if pause <= 30 else "longer"
            two[f"flickr {when}"].append(pair)
        two["pairs"] = neighbours(self.facts, "pairs")
        for pair in neighbours(self.facts, "framing"):
            turned = not follows(*pair, [], self.facts, Rules(zoom=2.0))
            zoomed = not follows(*pair, [], self.facts, Rules(turned=False))
            both = "framing turned" + (" and zoom" if zoomed else "")
            two[both if turned else "framing zoom"].append(pair)
        whole = defaultdict(list)
        for name, photo in self.photos.items():
            if photo["source"] == "commons":
                whole["commons", photo["set"]].append(name)
            elif photo["source"] in AS_USERS:
                whole[self.places[name].series].append(name)
        for (source, *_), names in whole.items():
            names = tuple(sorted(names, key=lambda n: (self.photos[n]["when"], n)))
            if source == "commons" and len(names) == 2:
                two["commons two"].append(names)
            elif source in QUOTAS["more"] and len(names) > 2:
                more[source].append(names)
            if source == "flickr" and len(names) >= 5:
                two["drift"].append((names[0], names[-1]))
        return {"two": dict(two), "more": dict(more)}

    def item(self, kind, stratum, shots, weight=1.0, **more):
        name = f"{number('name', kind, more.get('control', ''), *shots):012x}"
        if len(shots) > MOST:
            drawn = set(by_hash(shots, "draw")[:MOST])
            shots = tuple(n for n in shots if n in drawn)
        order = by_hash(range(len(shots)), name)
        about = {"name": name, "kind": kind, "stratum": stratum, "shots": shots}
        about |= {
            "weight": weight,
            "order": order,
            "repeat": 0,
            "control": "",
            "truth": "",
        }
        about["who"] = self.photos[shots[0]]["who"]
        return about | {"at": number("at", name) / 16**12} | more

    def drawn(self, kind, stratum, population, quota):
        chosen = by_hash(population, "take")[:quota]
        weight = len(population) / max(len(chosen), 1)
        return [self.item(kind, stratum, shots, weight) for shots in chosen]

    def for_control(self, control, fresh):
        """The next photo for a control of this kind"""
        return fresh.pop()

    def controls(self, used, left):
        """From photos that no other question of this part shows, as far as there are any."""
        fresh = [
            n for n, p in self.photos.items()
            if p["source"] in ("flickr", "pairs") and p["bird_word"]
        ]  # fmt: skip
        fresh = sorted(by_hash(fresh, "control"), key=lambda n: n in used, reverse=True)
        made = []
        for kind, wanted in self.controls_of.items():
            for control, count in wanted.items():
                for _ in range(count):
                    if kind == "two":
                        first = self.for_control(control, fresh)
                        shots, truth = (
                            (first, first),
                            "b" if "blurred" in control else "",
                        )
                        if control == "two people":
                            who = self.photos[first]["who"]
                            other = next(
                                n
                                for n in reversed(fresh)
                                if self.photos[n]["who"] != who
                            )
                            fresh.remove(other)
                            shots = (first, other)
                    else:
                        shots = left.pop()[: MOST - 1]
                        odd = number("odd", *shots) % len(shots)
                        if control == "a stranger":
                            who = self.photos[shots[0]]["who"]
                            stranger = next(
                                n
                                for n in reversed(fresh)
                                if self.photos[n]["who"] != who
                            )
                            fresh.remove(stranger)
                            shots = (*shots[:odd], stranger, *shots[odd:])
                        truth = chr(ord("a") + odd)
                    made.append(
                        self.item(kind, "control", shots, control=control, truth=truth)
                    )
        return made

    def all(self):
        """The questions for as many sheets as there may be."""
        lists = self.lists()
        more = []
        for stratum, population in lists["more"].items():
            more += self.drawn("more", stratum, population, QUOTAS["more"][stratum])
        asked = {i["shots"] for i in more}
        left = [s for s in by_hash(lists["more"]["flickr"], "take") if s not in asked][
            ::-1
        ]
        if len(left) < sum(CONTROLS["more"].values()):
            raise SystemExit("too few series are left for the controls")
        fixed = []
        for stratum, population in lists["two"].items():
            if stratum not in FILL:
                quota = QUOTAS["two"][stratum.removesuffix(" and zoom")]
                if stratum.startswith("framing turned"):  # rare, so all of them
                    quota = len(population)
                fixed += self.drawn("two", stratum, population, quota)
        fill, best = len(lists["two"]["pairs"]), None
        while True:  # ever fewer, until they fit
            two = [
                i for stratum in FILL
                for i in self.drawn("two", stratum, lists["two"][stratum], fill)
            ]  # fmt: skip
            used = {n for i in more + fixed + two for n in i["shots"]}
            items = [*more, *fixed, *two, *self.controls(used, list(left))]
            best = arranged(items + again(items))
            if len(best) <= SHEETS:
                break
            fill -= 1
        for kind in lists:
            for stratum, population in sorted(lists[kind].items()):
                some = [
                    i for i in items if (i["kind"], i["stratum"]) == (kind, stratum)
                ]
                print(f"  {kind}, {stratum}: {len(some)} of {len(population)}")
        return best


def again(items):
    """A tenth of the questions once more, half a set later and in another order."""
    out = []
    for kind in ROWS:
        asked = [i for i in items if i["kind"] == kind and not i["control"]]
        asked.sort(key=lambda i: number("again", i["name"]))
        for item in asked[: round(len(asked) / 10)]:
            order = item["order"][1:] + item["order"][:1]
            out.append(
                item | {"repeat": 1, "order": order, "at": (item["at"] + 0.5) % 1}
            )
    return out


def rows_of(item):
    return 1 if item["kind"] == "two" else -(-len(item["shots"]) // COLUMNS)


def arranged(items):
    """Sheets of one kind each. A question goes to the first of the last few sheets that has room."""
    sheets = []
    for kind, rows in ROWS.items():
        open_sheets = []
        for item in sorted(
            (i for i in items if i["kind"] == kind), key=lambda i: i["at"]
        ):
            room = [
                s
                for s in open_sheets[-6:]
                if sum(map(rows_of, s)) + rows_of(item) <= rows
            ]
            if not room:
                open_sheets.append([])
                room = open_sheets[-1:]
            room[0].append(item)
        sheets += open_sheets
    return sheets


# ── Drawing ──────────────────────────────────────────────────


def upright(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def saved_again(image, quality):
    out = io.BytesIO()
    image.save(out, "JPEG", quality=quality)
    return Image.open(out).convert("RGB")


def pictures(asking, item):
    """The shots of a question by time, and what is done to those of a control."""
    blur = BLUR.get(item["control"].split(",")[0])
    images = [upright(asking.path(name)) for name in item["shots"]]
    for name, image in zip(item["shots"], images):
        row = asking.facts.found[name]
        assert image.size == (
            row["width"],
            row["height"],
        ), f"{name} is turned otherwise"
    if blur:
        odd = ord(item["truth"]) - ord("a")
        images[odd] = images[odd].filter(
            ImageFilter.GaussianBlur(max(images[odd].size) * blur)
        )
        images[odd] = saved_again(images[odd], 92)
    if item["control"] == "the same twice":
        images[1] = saved_again(images[1], 80)
    return images


def middles(asking, item):
    """Where to look closely, as shares of width and height: at the head of the largest bird, or at the
    bird; where none was found, at the place where another shot has one, or in the middle. How long the
    longest of these birds is in pixels, and how wide and high the largest heads are, or without any the
    largest birds."""
    places, longest, heads, birds = [], 0, [(0, 0)], [(0, 0)]
    for name in item["shots"]:
        row = asking.facts.found[name]
        boxes = [(corners(b["bbox"]), b) for b in row.get("birds", [])]
        if not boxes:
            places.append(None)
            continue
        box, bird = max(boxes, key=lambda b: (b[0][2] - b[0][0]) * (b[0][3] - b[0][1]))
        longest = max(longest, box[2] - box[0], box[3] - box[1])
        x1, y1, x2, y2 = corners(bird["head"]["bbox"]) if bird.get("head") else box
        (heads if bird.get("head") else birds).append((x2 - x1, y2 - y1))
        places.append(((x1 + x2) / 2 / row["width"], (y1 + y2) / 2 / row["height"]))
    known = [p for p in places if p]
    if item["control"] in ("two people", "a stranger"):
        known = []
    middle = known[0] if known else (0.5, 0.5)
    largest = np.max(heads if len(heads) > 1 else birds, axis=0)
    return [p or middle for p in places], longest, largest


def detail(image, middle, times, width, height):
    """A piece of the photo with its own pixels, or those enlarged or made smaller."""
    w, h = min(int(width / times), image.width), min(int(height / times), image.height)
    x = int(np.clip(middle[0] * image.width - w / 2, 0, image.width - w))
    y = int(np.clip(middle[1] * image.height - h / 2, 0, image.height - h))
    piece = image.crop((x, y, x + w, y + h))
    if times == 1:
        return piece
    size = max(1, round(w * times)), max(1, round(h * times))
    return piece.resize(size, Image.BICUBIC if times > 1 else Image.LANCZOS)


def fitting(image, width, height):
    share = min(width / image.width, height / image.height)
    size = [max(1, round(side * share)) for side in image.size]
    return image.resize(size, Image.LANCZOS)


def enlargement(longest, largest, width, height):
    """How many pixels of the sheet show one of the photo, alike for all shots of a question: more for a
    small bird, fewer if the largest head would not fit into a piece of this size."""
    if longest and longest < TINY:
        return 2 if longest >= TINY / 2 else 3
    return min(
        1, *(room / max(side, 1) for room, side in zip((width, height), largest))
    )


def label(draw, x, y, text):
    font = ImageFont.load_default(20)
    x1, y1, x2, y2 = draw.textbbox((x + 5, y + 2), text, font=font)
    draw.rectangle((x, y, x2 + 5, y2 + 4), fill="black")
    draw.text((x + 5, y + 2), text, fill="yellow", font=font)


def draw_sheet(asking, items):
    kind = items[0]["kind"]
    sheet = Image.new("RGB", (SIDE, SIDE), (128, 128, 128))
    draw, top, high = ImageDraw.Draw(sheet), 0, SIDE // ROWS[kind]
    for count, item in enumerate(items, 1):
        images = pictures(asking, item)
        places, longest, largest = middles(asking, item)
        # The smallest pieces: beside a whole of 0.52 of the width, or below one.
        room = (SIDE // 2 * 0.48 - 4 * GAP, high - GAP)
        if kind == "more":
            room = (SIDE // COLUMNS - 2 * GAP, high // 2 - 2 * GAP)
        times = enlargement(longest, largest * ROUND_IT, *room)
        for k, i in enumerate(item["order"]):
            text = f"{count}{chr(ord('a') + k)}"
            if kind == "two":
                x, y, wide = k * SIDE // 2, top, SIDE // 2
                whole = fitting(images[i], wide * 0.52, high - GAP)
                sheet.paste(whole, (x, y))
                left = whole.width + GAP
                near = detail(
                    images[i], places[i], times, wide - left - 3 * GAP, high - GAP
                )
                sheet.paste(near, (x + left, y))
            else:
                wide = SIDE // COLUMNS
                x, y = k % COLUMNS * wide, top + k // COLUMNS * high
                whole = fitting(images[i], wide - 2 * GAP, high // 2 - GAP)
                sheet.paste(whole, (x, y))
                near = detail(
                    images[i], places[i], times, wide - 2 * GAP, high // 2 - 2 * GAP
                )
                sheet.paste(near, (x, y + high // 2 - GAP))
            label(draw, x, y, text)
        top += rows_of(item) * high
        draw.rectangle((0, top - GAP, SIDE, top - 1), fill="white")
    return sheet


KEY = "name kind sheet item repeat control truth stratum weight who shots order".split()


def sheets(options):
    asking = Questions(options.dir, options.part)
    write_sheets(asking, asking.all(), options)


def write_sheets(asking, made, options):
    out = options.dir / "labels/sheets"
    out /= f"set-{number('set', options.name) % 65536:04x}"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.png"):
        old.unlink()
    rows, count = [], Counter()
    for items in made:
        kind = items[0]["kind"]
        count[kind] += 1
        name = f"{kind}-{count[kind]:03}"
        draw_sheet(asking, items).save(out / f"{name}.png")
        for i, item in enumerate(items, 1):
            row = item | {"sheet": name, "item": i, "weight": f"{item['weight']:.4f}"}
            row |= {k: " ".join(map(str, item[k])) for k in ("shots", "order")}
            rows.append(row)
    key = key_of(options)
    key.parent.mkdir(parents=True, exist_ok=True)
    with open(key, "w", newline="") as lines:
        table = csv.DictWriter(lines, KEY, extrasaction="ignore", lineterminator="\n")
        table.writeheader()
        table.writerows(rows)
    shutil.copy(HERE / "INSTRUCTIONS.md", options.dir / "labels")
    print(f"{len(made)} sheets in {out}: {dict(count)}")
    what = Counter(
        (r["kind"], "again" if r["repeat"] else r["control"] or "asked") for r in rows
    )
    for (kind, how), n in sorted(what.items()):
        print(f"  {kind}, {how}: {n}")


def key_of(options):
    return options.dir / "labels/keys" / f"{options.name}.csv"


def read_key(options):
    with open(key_of(options), newline="") as lines:
        return list(csv.DictReader(lines))


# ── The page for a person ────────────────────────────────────


def as_data(image, quality=78):
    out = io.BytesIO()
    image.save(out, "WEBP", quality=quality)
    return "data:image/webp;base64," + base64.b64encode(out.getvalue()).decode()


def person(options, asking=None):
    """100 of the same pairs and 50 of the same series, in the same order of shots."""
    asking, chosen = asking or Questions(options.dir, options.part), []
    for kind, most in FOR_PERSON.items():
        rows = [
            r for r in read_key(options)
            if r["kind"] == kind and not r["control"] and r["repeat"] == "0"
        ]  # fmt: skip
        chosen += sorted(rows, key=lambda r: number("person", r["name"]))[:most]
    items = []
    for row in chosen:
        item = row | {"shots": row["shots"].split()}
        images = pictures(asking, item)
        places, longest, largest = middles(asking, item)
        times = enlargement(longest, largest * ROUND_IT, 420, 300)
        side = 900 if row["kind"] == "two" else 640
        shots = [
            {
                "whole": as_data(
                    fitting(
                        images[i],
                        min(side, images[i].width),
                        min(side, images[i].height),
                    )
                ),
                "near": as_data(detail(images[i], places[i], times, 420, 300), 85),
            }
            for i in map(int, row["order"].split())
        ]
        items.append({k: row[k] for k in ("kind", "sheet", "item")} | {"shots": shots})
    out = options.dir / "labels/person" / f"series-{options.name}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    page = (HERE / "person.html").read_text()
    out.write_text(
        page.replace("{{items}}", json.dumps(items)).replace("{{part}}", options.name)
    )
    print(f"{out}: {len(items)} questions, {out.stat().st_size / 1e6:.0f} MB")


# ── Answers ──────────────────────────────────────────────────


def answers_of(where):
    """(sheet, item) → answers, from a CSV file or all of them in a folder"""
    given = {}
    for path in sorted(where.glob("*.csv")) if where.is_dir() else [where]:
        with open(path, newline="", encoding="utf-8-sig") as lines:
            for cells in csv.reader(lines, skipinitialspace=True):
                cells = [cell.strip().lower() for cell in cells]
                # Each kind of sheet may have columns of its own.
                if cells[:1] == ["sheet"]:
                    names = cells
                elif cells:
                    row = dict(zip(names, cells))
                    given[row["sheet"].removesuffix(".png"), row["item"]] = row
    return given


def by_time(word, order):
    """Letters of the sheet as letters of the shots by time; None if there are no such shots."""
    out = []
    for c in word:
        if c == " ":
            out.append(c)
        elif c != "-":
            k = ord(c) - ord("a")
            if not 0 <= k < len(order):
                return None
            out.append(chr(ord("a") + int(order[k])))
    return " ".join("".join(sorted(w)) for w in "".join(out).split()) or "-"


def understood(row, question, word):
    """An answer as score.py reads it, or None if it is not allowed."""
    allowed = QUESTIONS[row["kind"]][question]
    if allowed:
        return word if word in allowed else None
    word = by_time(word, row["order"].split()) if word else None
    if word is None or question in ("groups", "best") and word == "-":
        return None
    shown = sorted(word.replace(" ", "").replace("-", ""))
    if len(set(shown)) < len(shown):
        return None
    if question == "groups" and len(shown) != len(row["shots"].split()):
        return None
    return word


def read(options):
    judges = dict(zip(JUDGES, options.judges))
    if len(judges) != len(JUDGES):
        raise SystemExit("name the folders of two judges")
    if options.person:
        judges[PERSON] = options.person
    given = {judge: answers_of(where) for judge, where in judges.items()}
    rows, missing, odd = read_key(options), Counter(), Counter()
    for row in rows:
        for judge, answers in given.items():
            said = answers.get((row["sheet"], row["item"]))
            missing[judge] += said is None and judge != PERSON
            for question in QUESTIONS[row["kind"]]:
                word = (said or {}).get(question, "")
                answer = understood(row, question, word) if said else ""
                if answer is None:
                    # The page for a person leaves out what it does not ask.
                    odd[judge, question] += judge != PERSON or bool(word)
                    answer = ""
                row[f"{question}_{judge}"] = answer
        for column in ("sheet", "item", "order"):
            del row[column]
    print(
        "not answered:",
        dict(missing),
        "- not allowed:",
        {k: n for k, n in odd.items() if n},
    )
    if (sum(missing.values()) or sum(odd.values())) and not options.incomplete:
        raise SystemExit("not written; --incomplete writes what there is")
    names = list({name: None for row in rows for name in row})
    path = options.out / f"labels-{options.name}.csv"
    with open(path, "w", newline="") as lines:
        out = csv.DictWriter(lines, names, restval="", lineterminator="\n")
        out.writeheader()
        out.writerows(sorted(rows, key=lambda r: (r["kind"], r["name"], r["repeat"])))
    print(f"{path}: {len(rows)} questions")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=["sheets", "person", "read"])
    parser.add_argument("dir", type=Path)
    parser.add_argument(
        "judges", type=Path, nargs="*", help="a folder of CSV files each"
    )
    parser.add_argument("--part", choices=PARTS, required=True)
    parser.add_argument("--name", help="of the questions, if not that of the part")
    parser.add_argument("--person", type=Path, help="the file that the page saved")
    parser.add_argument(
        "--out", type=Path, default=HERE / "labels", help="folder for labels-PART.csv"
    )
    parser.add_argument("--incomplete", action="store_true")
    options = parser.parse_args()
    options.name = options.name or options.part
    {"sheets": sheets, "person": person, "read": read}[options.step](options)


if __name__ == "__main__":
    main()
