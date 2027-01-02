# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "opencv-python-headless>=4.10", "polars>=1.17", "scipy>=1.14"]
# ///
"""A blind comparison: which of two runs has the better cutouts?

    compare.py make --data DATA --part PART --out FOLDER [--count 60] RUN RUN
    compare.py grade --out FOLDER [ANSWERS]

`make` chooses birds at random, at most one per photo, from the table of pieces.py. They are at least 200 pixels long, and
the two cutouts differ by at least 0.1% of the bird's area. FOLDER gets sheets that show each bird in its photo and then
both cutouts in random order, on a light or a dark background, and `key.csv`, which the judge doesn't get to see.

`grade` reads FOLDER/answers.csv, or the file ANSWERS, with the columns `item`, `better` (left, right or same) and `note`,
and prints how often the second RUN is better and worse than the first.
"""

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score  # noqa: E402

LEAST_LENGTH, LEAST_CHANGE = 200, 0.001
CELL, GAP, TITLE, COLUMNS, ROWS = 296, 4, 20, 2, 5
GROUNDS = ((232, 240, 245), (38, 34, 32))


def fitted(picture: np.ndarray) -> np.ndarray:
    scale = CELL / max(picture.shape[:2])
    how = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    small = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=how)
    cell = np.full((CELL, CELL, 3), 110, np.uint8)
    cell[: small.shape[0], : small.shape[1]] = small[:CELL, :CELL]
    return cell


def drawn(data: Path, part: str, bird: dict, runs: list[str], rng) -> tuple | None:
    """The bird in its photo and its cutouts, and in which order they are. `None` if they are about the same."""
    label = score.read(data / part / "labels" / f"{bird['id']}.png")
    x0, y0, x1, y1 = score.box_of(label == bird["number"])
    room = round(0.12 * bird["length"])
    window = np.s_[max(y0 - room, 0) : y1 + room, max(x0 - room, 0) : x1 + room]
    folders = [data / "runs" / run / part / "masks" for run in runs]
    masks = [score.read(f / f"{bird['id']}.png")[window] for f in folders]
    changed = ((masks[0] >= 128) != (masks[1] >= 128)).sum()
    if changed < LEAST_CHANGE * (label == bird["number"]).sum():
        return None
    photo = score.photo_paths(data / part / "photos")[bird["id"]]
    photo = score.read(photo, cv2.IMREAD_COLOR)[window]
    order, ground = rng.sample(range(2), 2), np.array(rng.choice(GROUNDS))
    shares = [masks[k][..., None] / 255 for k in order]
    cutouts = [
        (photo * share + ground * (1 - share)).astype(np.uint8) for share in shares
    ]
    return np.hstack([fitted(p) for p in (photo, *cutouts)]), [runs[k] for k in order]


def on_sheets(cells: list[np.ndarray]) -> list[np.ndarray]:
    each = COLUMNS * ROWS
    cells = cells + [np.full_like(cells[0], 255)] * (-len(cells) % each)
    rows = [np.hstack(cells[k : k + COLUMNS]) for k in range(0, len(cells), COLUMNS)]
    return [np.vstack(rows[k : k + ROWS]) for k in range(0, len(rows), ROWS)]


def make(args):
    table = args.data / "runs" / args.runs[0] / args.part / "pieces.parquet"
    birds = pl.read_parquet(table).filter(pl.col("length") >= LEAST_LENGTH)
    birds = birds.sort("id", "number").to_dicts()
    rng = random.Random(f"beaker compare {args.part} {' '.join(args.runs)}")
    rng.shuffle(birds)
    rows, cells = {}, []
    for bird in birds:
        if len(rows) == args.count:
            break
        if bird["id"] in rows or not (
            made := drawn(args.data, args.part, bird, args.runs, rng)
        ):
            continue
        picture, (left, right) = made
        cell = np.full((CELL + TITLE, picture.shape[1] + GAP, 3), 255, np.uint8)
        cell[TITLE:, : picture.shape[1]] = picture
        item = len(rows) + 1
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(cell, str(item), (4, 15), font, 0.5, (0, 0, 0), 1)
        cells.append(cell)
        columns = {name: bird[name] for name in ("id", "number", "group")}
        rows[bird["id"]] = {"item": item, **columns, "left": left, "right": right}
    args.out.mkdir(parents=True, exist_ok=True)
    for number, sheet in enumerate(on_sheets(cells), 1):
        cv2.imwrite(str(args.out / f"{number:02d}.png"), sheet)
    pl.DataFrame(list(rows.values())).write_csv(args.out / "key.csv")
    print(f"{len(rows)} birds of {args.part}: {' and '.join(args.runs)}")


def grade(args):
    answers = Path(args.runs[0]) if args.runs else args.out / "answers.csv"
    key = pl.read_csv(args.out / "key.csv").sort("item")
    judged = pl.read_csv(answers).sort("item")
    if key["item"].to_list() != judged["item"].to_list():
        raise SystemExit("not the same items")
    names = {"left": key["left"], "right": key["right"], "same": [None] * len(key)}
    better = [names[answer][k] for k, answer in enumerate(judged["better"])]
    draw = score.Groups(key["group"].to_numpy())
    for run in sorted({*key["left"], *key["right"]}):
        wins = np.array(
            [0.0 if b is None else 1.0 if b == run else -1.0 for b in better]
        )
        margin = score.percent(draw.mean(wins, is_change=True), " points", sign=True)
        counts = [int((wins == value).sum()) for value in (1, 0, -1)]
        print("{}: better {}, as good {}, worse {}".format(run, *counts), end="; ")
        print(f"better minus worse {margin}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("what", choices=("make", "grade"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--part", default="dev")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("runs", nargs="*")
    args = parser.parse_args()
    make(args) if args.what == "make" else grade(args)


if __name__ == "__main__":
    main()
