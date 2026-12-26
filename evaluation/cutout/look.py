"""Draws spoiled cutouts, for a look at why they are spoiled, and names them in the order drawn.

    uv run --with-requirements score.py python -I look.py --data DATA PART VARIANT COUNT FOLDER

Photos are taken by chance, always the same ones. Yellow is the outline, magenta what the cutout shows, and
green a detected box. `lost`, `stray` and `gone` are those of score.py.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score

CELL, TEXT, COLUMNS, ROWS = 420, 18, 4, 3
YELLOW, MAGENTA, GREEN = (0, 255, 255), (255, 0, 255), (0, 255, 0)


def drawn(data: Path, part: str, variant: str, row: dict, photo: Path, boxes: list):
    picture = score.read(photo, cv2.IMREAD_COLOR)
    label = score.read(data / part / "labels" / f"{row['id']}.png")
    mask = score.mask_of(data / "runs" / variant / part, row)
    scale = CELL / max(picture.shape)
    size = [max(round(side * scale), 1) for side in picture.shape[1::-1]]
    picture = cv2.resize(picture, size, interpolation=cv2.INTER_AREA)
    shown = cv2.resize(mask, size, interpolation=cv2.INTER_AREA) >= 128
    picture[shown] = picture[shown] * 0.6 + np.array(MAGENTA) * 0.4
    for number in set(np.unique(label).tolist()) - {0, score.BOX_ONLY, score.OPEN}:
        bird = (label == number).astype(np.float32)
        bird = cv2.resize(bird, size, interpolation=cv2.INTER_AREA) >= 0.5
        lines, _ = cv2.findContours(
            bird.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
        )
        cv2.drawContours(picture, lines, -1, YELLOW, 1)
    for box in boxes:
        x1, y1, x2, y2 = (round(side * scale) for side in box[:4])
        cv2.rectangle(picture, (x1, y1), (x2, y2), GREEN, 1)
    return picture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("part")
    parser.add_argument("variant")
    parser.add_argument("count", type=int)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    facts = score.with_birds(
        score.load(args.data, [args.part], args.variant, "facts")
    ).sort("id")
    rows = facts.filter(pl.Series(score.spoiled(facts))).to_dicts()
    rows = random.Random(1).sample(rows, min(args.count, len(rows)))
    photos = score.photo_paths(args.data / args.part / "photos")
    listing = args.data / "runs" / "boxes" / f"{args.part}.jsonl"
    boxes = {row["id"]: row["boxes"] for row in map(json.loads, listing.open())}
    args.folder.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(rows), COLUMNS * ROWS):
        sheet = np.full((ROWS * (CELL + TEXT), COLUMNS * CELL, 3), 40, np.uint8)
        for place, row in enumerate(rows[start : start + COLUMNS * ROWS]):
            name, item = row["id"], start + place + 1
            picture = drawn(
                args.data, args.part, args.variant, row, photos[name], boxes[name]
            )
            top = place // COLUMNS * (CELL + TEXT)
            left = place % COLUMNS * CELL
            height, width = picture.shape[:2]
            sheet[top + TEXT : top + TEXT + height, left : left + width] = picture
            stray = "-" if row["stray"] is None else f"{row['stray']:.2f}"
            text = f"{item} lost {row['lost']:.2f} stray {stray} gone {row['gone']}"
            where = (left + 3, top + TEXT - 5)
            cv2.putText(sheet, text, where, cv2.FONT_HERSHEY_SIMPLEX, 0.42, [255] * 3)
            print(item, name, text.split(" ", 1)[1], sep=",")
        number = start // (COLUMNS * ROWS) + 1
        cv2.imwrite(str(args.folder / f"{number}.jpg"), sheet)


if __name__ == "__main__":
    main()
