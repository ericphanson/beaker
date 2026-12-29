# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "opencv-python-headless", "polars"]
# ///
"""Sheets on which judges check the outlines, and what their answers say.

    uv run --with-requirements sheets.py python -I sheets.py --data DATA make PART
    uv run --with-requirements sheets.py python -I sheets.py --data DATA grade PART ANSWERS ANSWERS
    uv run --with-requirements sheets.py python -I sheets.py --data DATA make-food PART
    uv run --with-requirements sheets.py python -I sheets.py --data DATA make-empty PART
    uv run --with-requirements sheets.py python -I sheets.py --data DATA grade-empty PART ANSWERS

`make` draws all photos of COCONut and EntitySeg with their outlines, a sample of those without birds,
controls whose answers are known (`controls.csv`), and a tenth of the photos twice, in random order. The
sheets go to DATA/labels/sheets under a name that says nothing, with `INSTRUCTIONS.md` beside them; the key
goes to DATA/keys, which judges do not get. With `--birds`, it leaves out the photos without birds, which are not
needed to compare models that all get the same boxes.

`grade` takes the answers of two judges, compares them with the key and with each other, and writes
`checks/PART.csv`, by which `score.py` leaves out photos. It also accepts the answers of a single judge.

`make-food` draws the birds of Open Images as small pictures, 64 on a sheet, to find those that are food. They are
listed by hand in `checks/PART-food.csv`.

`make-empty` draws the photos that should show no bird, were on no sheet, and in which beaker detects one,
and as many others, in random order; `grade-empty` writes `checks/PART-empty.csv`, which names those that do
show a bird.

Kinds of controls: `good` as outlined by people; `moved` by a third of the bird's length; `cut`, without
the third of the bird at one end; `other`, an outline of nothing, beside the bird; `forgotten`, without the
outline of one bird of several; `bare`, a bird without any outline; `empty`, no bird; `depiction`, a toy,
statue or picture. All are photos of dev that were looked at.
"""

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
PARTS = ("dev", "sealed-1", "sealed-2", "sealed-3", "sealed-4")
OUTLINED = ("coconut", "entityseg", "imagenet-s", "objects365")
WITHOUT = ("coco-no-bird", "coco-no-object")
WITHOUT_BY_VOTE = "open-images-no-bird"
SAMPLE = 240  # photos without birds on the sheets of a part
TWICE = 0.1
APART = 45  # items between two copies of a photo: five sheets

COLUMNS, ROWS = 3, 3
CELL, GAP = 392, 6
STRIP = 130  # for magnified birds, beside or below the photo
BOX_ONLY = 254
COLOURS = ((0, 255, 255), (255, 0, 255), (255, 255, 0))

ANSWERS = {
    "bird": {"yes", "no", "unsure"},
    "outline": {"right", "wrong", "unsure", "-"},
    "every": {"yes", "no", "unsure", "-"},
}
# What a judge who sees well answers; empty where the answer says nothing.
TRUTH = {
    "good": dict(bird="yes", outline="right", every="yes"),
    "moved": dict(outline="wrong"),
    "cut": dict(outline="wrong"),
    "other": dict(bird="no", every="no"),
    "forgotten": dict(every="no"),
    "bare": dict(bird="yes"),
    "empty": dict(bird="no"),
    "depiction": dict(bird="no"),
}


# ---------------------------------------------------------------- photos and outlines


def birds_in(label: np.ndarray) -> list[np.ndarray]:
    """The birds, largest first."""
    numbers = [n for n in np.unique(label).tolist() if 0 < n < BOX_ONLY]
    return sorted((label == n for n in numbers), key=lambda shape: -shape.sum())


def spread(shape: np.ndarray) -> tuple[int, int, int, int]:
    return cv2.boundingRect(shape.astype(np.uint8))


def shifted(shape: np.ndarray, dx: int, dy: int) -> np.ndarray:
    height, width = shape.shape
    move = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(shape.astype(np.uint8), move, (width, height)) > 0


def spoil(kind: str, shapes: list[np.ndarray], name: str) -> list[np.ndarray]:
    """The outlines that a control shows."""
    rng = random.Random(name)
    x, y, w, h = spread(shapes[0])
    height, width = shapes[0].shape
    if kind in ("good", "depiction"):
        return shapes
    if kind in ("bare", "empty"):
        return []
    if kind == "forgotten":
        # The second is the largest that can be missing without being the only one.
        return shapes[:1] + shapes[2:]
    if kind == "cut":
        kept = np.zeros_like(shapes[0])
        first = rng.random() < 0.5
        if w >= h:
            line = x + (w // 3 if first else w - w // 3)
            kept[:, line:] = first
            kept[:, :line] = not first
        else:
            line = y + (h // 3 if first else h - h // 3)
            kept[line:] = first
            kept[:line] = not first
        return [shapes[0] & kept, *shapes[1:]]
    # To where most of the outline is still in the photo, and for `other` least of it on a bird.
    length = max(w, h)
    turns = [2 * math.pi * k / 16 for k in range(16)]
    rng.shuffle(turns)
    far = [length / 3] if kind == "moved" else [length * f for f in (1.0, 1.3, 1.6)]
    every = np.logical_or.reduce(shapes)

    def quality(shape: np.ndarray) -> float:
        inside = shape.sum() / shapes[0].sum()
        on_birds = (shape & every).sum() / shapes[0].sum()
        return min(inside, 0.9) - (3 * on_birds if kind == "other" else 0)

    moved = (
        shifted(shapes[0], round(f * math.cos(t)), round(f * math.sin(t)))
        for f in far
        for t in turns
    )
    best = max(moved, key=quality)
    return [best] if kind == "other" else [best, *shapes[1:]]


# ---------------------------------------------------------------- drawing


def outline_colour(photo: np.ndarray, shapes: list[np.ndarray]) -> tuple[int, int, int]:
    """The colour that differs most from what is along the outlines."""
    every = np.logical_or.reduce(shapes).astype(np.uint8)
    square = np.ones((5, 5), np.uint8)
    along = cv2.dilate(every, square) > cv2.erode(every, square)
    near = photo[along].astype(int) if along.any() else photo.reshape(-1, 3).astype(int)
    far = [np.quantile(np.abs(near - c).sum(1), 0.2) for c in COLOURS]
    return COLOURS[int(np.argmax(far))]


def drawn(
    photo: np.ndarray, shapes: list[np.ndarray], size: tuple[int, int], colour
) -> np.ndarray:
    """A photo at another size with thin outlines."""
    smaller = size[0] < photo.shape[1]
    how = cv2.INTER_AREA if smaller else cv2.INTER_CUBIC
    picture = cv2.resize(photo, size, interpolation=how)
    for shape in shapes:
        small = cv2.resize(shape.astype(np.float32), size, interpolation=how) >= 0.5
        if not small.any():
            small = cv2.resize(shape.astype(np.float32), size, interpolation=how) > 0
        lines, _ = cv2.findContours(
            small.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
        )
        cv2.drawContours(picture, lines, -1, colour, 1, cv2.LINE_8)
    return picture


def magnified(photo, shapes, bird, colour, side: int) -> np.ndarray:
    """A square round one bird."""
    x, y, w, h = spread(bird)
    height, width = photo.shape[:2]
    reach = min(round(max(w, h, 12) * 1.5), height, width)
    left = min(max(x + w // 2 - reach // 2, 0), width - reach)
    top = min(max(y + h // 2 - reach // 2, 0), height - reach)
    part = np.s_[top : top + reach, left : left + reach]
    inside = [shape[part] for shape in shapes]
    inside = [shape for shape in inside if shape.any()]
    return drawn(photo[part], inside, (side, side), colour)


def item(photo: np.ndarray, shapes: list[np.ndarray], number: int) -> np.ndarray:
    """One photo in its cell: whole, and beside it the birds that are too small to be seen well."""
    height, width = photo.shape[:2]
    cell = np.full((CELL, CELL, 3), 48, np.uint8)
    wide = width >= height
    room = CELL if not shapes else CELL - STRIP
    scale = min(CELL / max(width, height), room / min(width, height))
    size = max(round(width * scale), 1), max(round(height * scale), 1)
    colour = outline_colour(photo, shapes) if shapes else None
    cell[: size[1], : size[0]] = drawn(photo, shapes, size, colour)
    if shapes:
        lengths = [max(spread(shape)[2:]) for shape in shapes]
        small = [
            shape
            for shape, length in zip(shapes, lengths)
            if length * scale < STRIP * 0.75 and length >= max(lengths) / 3
        ]
        side, views = STRIP - 4, []
        if small:
            # The first one also without lines, which can hide a small bird.
            views.append(magnified(photo, [], small[0], colour, side))
        views += [magnified(photo, shapes, shape, colour, side) for shape in small[:2]]
        for k, view in enumerate(views):
            along, across = k * (STRIP + 1), CELL - side
            place = (across, along) if wide else (along, across)
            cell[place[0] : place[0] + side, place[1] : place[1] + side] = view
    text = str(number)
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(cell, (0, 0), (w + 8, h + 10), (0, 0, 0), -1)
    white = (255, 255, 255)
    cv2.putText(cell, text, (4, h + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, white, 2)
    return cell


# ---------------------------------------------------------------- choosing


def read(path: Path) -> np.ndarray:
    picture = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if picture is None:
        raise OSError(f"cannot read {path}")
    return picture


class Shelf:
    """Photos and outlines by name, wherever they are."""

    def __init__(self, data: Path):
        self.data = data
        files = pl.read_parquet(HERE / "files.parquet").select("id", "split")
        self.split = dict(files.iter_rows())
        self.photos: dict[str, dict[str, Path]] = {}

    def get(self, name: str) -> tuple[np.ndarray, list[np.ndarray]]:
        folder = self.data / self.split[name]
        if folder.name not in self.photos:
            found = (folder / "photos").iterdir()
            self.photos[folder.name] = {path.stem: path for path in found}
        label = folder / "labels" / f"{name}.png"
        shapes = (
            birds_in(cv2.imread(str(label), cv2.IMREAD_GRAYSCALE))
            if label.exists()
            else []
        )
        return read(self.photos[folder.name][name]), shapes


def controls(part: str) -> list[tuple[str, str]]:
    with (HERE / "controls.csv").open() as file:
        return [(r["id"], r["kind"]) for r in csv.DictReader(file) if r["part"] == part]


def chosen(part: str, birds: bool = False) -> list[tuple[str, str]]:
    """The items of a part in random order: the name of the photo, and `photo`, `again` or the kind of
    control."""
    files = pl.read_parquet(HERE / "files.parquet").filter(pl.col("split") == part)

    def of(*sources: str) -> list[str]:
        return files.filter(pl.col("source").is_in(sources))["id"].sort().to_list()

    rng = random.Random(f"beaker cutout sheets {part}")
    votes = of(WITHOUT_BY_VOTE)
    names = of(*OUTLINED)
    if not birds:
        names += votes + rng.sample(of(*WITHOUT), SAMPLE - len(votes))
    known = controls(part)
    # Some controls of dev are among its photos, and so are there twice already.
    once = sorted(set(names) - {name for name, _ in known})
    again = set(rng.sample(once, round(TWICE * len(names))))
    items = [(name, "photo") for name in names] + known
    while True:
        rng.shuffle(items)
        halves = items[: len(items) // 2], items[len(items) // 2 :]
        copies = [[item for item in half if item[0] in again] for half in halves]
        # The copy of a photo goes to the other half.
        blocks = [halves[0] + copies[1], halves[1] + copies[0]]
        for block in blocks:
            rng.shuffle(block)
        last, ordered, near = {}, [], len(items)
        for k, (name, kind) in enumerate(blocks[0] + blocks[1]):
            near = min(near, k - last.get(name, -near))
            is_copy = kind == "photo" and (name, "photo") in ordered
            ordered.append((name, "again" if is_copy else kind))
            last[name] = k
        if near >= APART:
            return ordered


def neutral(part: str) -> str:
    return "set-" + hashlib.sha256(f"beaker sheets {part}".encode()).hexdigest()[:4]


def not_so_empty(data: Path, part: str) -> list[tuple[str, str]]:
    """Photos that should show no bird, though beaker detects one, and as many others."""
    files = pl.read_parquet(HERE / "files.parquet").filter(
        (pl.col("split") == part) & pl.col("source").is_in(WITHOUT)
    )
    with (HERE / "checks" / f"{part}.csv").open() as file:
        judged = {row["id"] for row in csv.DictReader(file)}
    with (data / "runs" / "boxes" / f"{part}.jsonl").open() as file:
        found = {row["id"] for row in map(json.loads, file) if row["boxes"]}
    names = sorted(set(files["id"]) - judged)
    rng = random.Random(f"beaker cutout empty {part}")
    detected = [name for name in names if name in found]
    others = [name for name in names if name not in found]
    items = [(name, "photo") for name in detected + rng.sample(others, len(detected))]
    rng.shuffle(items)
    return items


def make(data: Path, part: str, items: list[tuple[str, str]], only: int | None):
    shelf = Shelf(data)
    folder = data / "labels" / "sheets" / neutral(part)
    keys = data / "keys"
    folder.mkdir(parents=True, exist_ok=True)
    keys.mkdir(exist_ok=True)
    shutil.copy(HERE / "INSTRUCTIONS.md", data / "labels")
    for old in folder.glob("*.png"):
        old.unlink()
    each, rows = COLUMNS * ROWS, []
    for start in range(0, len(items), each):
        sheet = start // each + 1
        side = lambda n: n * CELL + (n + 1) * GAP  # noqa: E731
        page = np.full((side(ROWS), side(COLUMNS), 3), 255, np.uint8)
        for k, (name, kind) in enumerate(items[start : start + each]):
            number = start + k + 1
            rows.append((f"{sheet:03d}", number, name, kind))
            if only and sheet > only:
                continue
            photo, shapes = shelf.get(name)
            if kind not in ("photo", "again"):
                shapes = spoil(kind, shapes, name) if shapes else []
            top, left = (
                GAP + (k // COLUMNS) * (CELL + GAP),
                GAP + k % COLUMNS * (CELL + GAP),
            )
            page[top : top + CELL, left : left + CELL] = item(photo, shapes, number)
        if not only or sheet <= only:
            cv2.imwrite(str(folder / f"{sheet:03d}.png"), page)
    with (keys / f"{part}.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("sheet", "item", "id", "kind"))
        writer.writerows(rows)
    kinds = Counter("control" if kind in TRUTH else kind for *_, kind in rows)
    print(f"{folder}: {len(list(folder.glob('*.png')))} sheets, {dict(kinds)}")


def make_food(data: Path, part: str, across: int = 8, side: int = 160):
    shelf, files = Shelf(data), pl.read_parquet(HERE / "files.parquet")
    files = files.filter(
        (pl.col("split") == part) & (pl.col("source") == "open-images")
    )
    names = files["id"].sort().to_list()
    folder = data / "labels" / "sheets" / neutral(f"{part}-food")
    folder.mkdir(parents=True, exist_ok=True)
    (data / "keys").mkdir(exist_ok=True)
    (data / "keys" / f"{part}-food.txt").write_text("\n".join(names))
    for start in range(0, len(names), across**2):
        page = np.full((across * side, across * side, 3), 255, np.uint8)
        for k, name in enumerate(names[start : start + across**2]):
            top, left = k // across * side, k % across * side
            cell = item(*shelf.get(name), start + k + 1)
            cell = cv2.resize(cell, (side - 4, side - 4), interpolation=cv2.INTER_AREA)
            page[top : top + side - 4, left : left + side - 4] = cell
        cv2.imwrite(str(folder / f"{start // across**2 + 1:03d}.png"), page)
    print(f"{folder}: {len(names)} photos")


# ---------------------------------------------------------------- answers


def answers(path: Path, key: dict[int, dict]) -> dict[int, dict]:
    found = {}
    with path.open() as file:
        for row in csv.DictReader(file):
            number = int(row["item"])
            wrong = [c for c, allowed in ANSWERS.items() if row[c] not in allowed]
            if number not in key or int(row["sheet"]) != int(key[number]["sheet"]):
                raise SystemExit(
                    f"{path.name}: no item {number} on sheet {row['sheet']}"
                )
            if wrong or number in found:
                raise SystemExit(f"{path.name}, item {number}: {wrong or 'twice'}")
            found[number] = {column: row[column] for column in ANSWERS}
    if missing := sorted(set(key) - set(found)):
        raise SystemExit(
            f"{path.name}: no answer for {len(missing)} items: {missing[:20]}"
        )
    return found


def grade_empty(data: Path, part: str, path: Path):
    with (data / "keys" / f"{part}-empty.csv").open() as file:
        key = {int(row["item"]): row for row in csv.DictReader(file)}
    judge = answers(path, key)
    with (HERE / "checks" / f"{part}-empty.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("id", "rejected", "bird"))
        for name, bird in sorted(
            (row["id"], judge[n]["bird"]) for n, row in key.items()
        ):
            writer.writerow((name, str(bird != "no").lower(), bird))
    print(
        f"of {len(key)} photos: {Counter(answer['bird'] for answer in judge.values())}"
    )


def rejects(answer: dict) -> bool:
    if answer["outline"] == "-":
        return answer["bird"] == "yes"
    return (
        answer["bird"] == "no"
        or answer["outline"] == "wrong"
        or answer["every"] == "no"
    )


def doubts(answer: dict) -> bool:
    return "unsure" in answer.values() and not rejects(answer)


def kappa(a: list, b: list) -> float:
    """Agreement beyond chance."""
    n = len(a)
    same = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    chance = sum(ca[value] * cb[value] for value in ca) / n**2
    return (same - chance) / (1 - chance) if chance < 1 else 1.0


def grade(data: Path, part: str, paths: list[Path]):
    with (data / "keys" / f"{part}.csv").open() as file:
        key = {int(row["item"]): row for row in csv.DictReader(file)}
    judges = [answers(path, key) for path in paths]
    first = {row["id"]: n for n, row in key.items() if row["kind"] == "photo"}
    for path, judge in zip(paths, judges):
        print(f"\n{path.name}")
        right, asked = Counter(), Counter()
        for n, row in key.items():
            for column, truth in TRUTH.get(row["kind"], {}).items():
                asked[row["kind"], column] += 1
                right[row["kind"], column] += judge[n][column] == truth
        for kind, column in asked:
            print(
                f"  {kind}, {column}: {right[kind, column]} of {asked[kind, column]} right"
            )
        pairs = [
            (n, first[row["id"]]) for n, row in key.items() if row["kind"] == "again"
        ]
        same = sum(rejects(judge[a]) == rejects(judge[b]) for a, b in pairs)
        print(f"  the same photo again: {same} of {len(pairs)} times the same verdict")
        print(
            f"  rejected {sum(rejects(judge[n]) for n in first.values())} of {len(first)}"
        )
    for column in (*ANSWERS, "rejected") if len(judges) == 2 else ():
        a, b = (
            [
                rejects(j[n]) if column == "rejected" else j[n][column]
                for n in first.values()
            ]
            for j in judges
        )
        same = sum(x == y for x, y in zip(a, b))
        print(f"both the same, {column}: {same} of {len(a)}, kappa {kappa(a, b):.2f}")
    (HERE / "checks").mkdir(exist_ok=True)
    with (HERE / "checks" / f"{part}.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            (
                "id",
                "rejected",
                *(f"{c}_{k + 1}" for k in range(len(judges)) for c in ANSWERS),
            )
        )
        out = 0
        for name, n in sorted(first.items()):
            given = [judge[n] for judge in judges]
            # One judge is enough to reject a photo; if all only doubt it, it goes too.
            rejected = any(map(rejects, given)) or all(map(doubts, given))
            out += rejected
            values = [answer[c] for answer in given for c in ANSWERS]
            writer.writerow((name, str(rejected).lower(), *values))
    print(f"{out} of {len(first)} photos are left out")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("make")
    command.add_argument("part", choices=PARTS)
    command.add_argument("--only", type=int, help="draw this many sheets, for a look")
    command.add_argument("--birds", action="store_true", help="only photos with birds")
    commands.add_parser("make-food").add_argument("part", choices=PARTS)
    command = commands.add_parser("grade")
    command.add_argument("part", choices=PARTS)
    command.add_argument("answers", type=Path, nargs="+")
    commands.add_parser("make-empty").add_argument("part", choices=PARTS)
    command = commands.add_parser("grade-empty")
    command.add_argument("part", choices=PARTS)
    command.add_argument("answers", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    match args.command:
        case "make":
            make(args.data, args.part, chosen(args.part, args.birds), args.only)
        case "make-food":
            make_food(args.data, args.part)
        case "make-empty":
            items = not_so_empty(args.data, args.part)
            make(args.data, f"{args.part}-empty", items, None)
        case "grade":
            grade(args.data, args.part, args.answers)
        case "grade-empty":
            grade_empty(args.data, args.part, args.answers)


if __name__ == "__main__":
    main()
