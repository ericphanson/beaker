"""Draw the bands of stages with some birds in them, as a scene would place them.

    python show.py STAGES.json LIST.csv LABELS.jsonl OUT.jpg PHOTO [PHOTO ...]

LIST.csv and LABELS.jsonl are those of criteria.py, and LIST.csv also has the column `file`. Water bands are blue, ground bands are
orange, and the horizon is a dashed line. White birds are in a right place according to the labels, and red ones in a wrong place.
"""

import argparse
import json
import zlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from bands import painted
from check import fronts, is_wrong, places
from outlines import outlines, read

WIDTH, HEIGHT, GAP = 540, 400, 10
COLORS = {"water": (235, 120, 30), "ground": (30, 150, 245)}
WHITE, RED, BLACK = (255, 255, 255), (50, 40, 230), (30, 30, 30)
# Birds in each band
SHOWN = 6


def bird(picture: np.ndarray, place: tuple, color: tuple) -> None:
    """A swimmer without legs, or a walker with legs, whose lowest point is at the place."""
    kind, left, right, feet, top = place
    rows, columns = picture.shape[:2]
    x0, x1, y0, y1 = left * columns, right * columns, top * rows, feet * rows
    wide, high = x1 - x0, y1 - y0
    low = y1 if kind == "water" else y1 - 0.3 * high
    body = (x0 + 0.42 * wide, low - 0.27 * high), (0.42 * wide, 0.27 * high)
    head = (x0 + 0.78 * wide, y0 + 0.17 * high), (0.13 * wide, 0.16 * high)
    bill = [[0.88, 0.1], [1.0, 0.19], [0.88, 0.25]]
    neck = [[0.66, 0.15], [0.9, 0.15], [0.84, 0.55], [0.6, 0.55]]
    shapes = [np.array(each) * [wide, high] + [x0, y0] for each in (bill, neck)]
    for grow, tone in ((2, BLACK), (0, color)):
        if kind == "ground":
            for x in (0.38, 0.52):
                foot = round(x0 + x * wide)
                line = (foot, round(low - 0.1 * high)), (foot, round(y1))
                cv2.line(picture, *line, tone, max(1, round(wide / 30)) + 2 * grow)
        for shape in shapes:
            shape = np.round(shape).astype("i4")
            cv2.fillPoly(picture, [shape], tone, cv2.LINE_AA)
            if grow:
                cv2.polylines(picture, [shape], True, tone, 2 * grow, cv2.LINE_AA)
        for middle, axes in (body, head):
            middle = tuple(round(v) for v in middle)
            axes = tuple(max(1, round(v)) + grow for v in axes)
            cv2.ellipse(picture, middle, axes, 0, 0, 360, tone, -1, cv2.LINE_AA)


def spread(found: list[tuple], ratio: float) -> list[tuple]:
    """The first birds of each band that don't hide each other, far ones first."""
    chosen = []
    for kind in ("water", "ground"):
        mine = []
        for place in (each for each in found if each[0] == kind):
            middle = (place[1] + place[2]) / 2, place[3]
            free = all(
                abs(middle[0] - (x0 + x1) / 2) > 0.6 * (x1 - x0 + place[2] - place[1])
                or abs(middle[1] - feet) > 0.6 * (x1 - x0) * ratio
                for _, x0, x1, feet, _ in mine
            )
            if free and len(mine) < SHOWN:
                mine.append(place)
        chosen += mine
    return sorted(chosen, key=lambda place: place[3])


def drawn(stage: dict, row: dict, file: str) -> np.ndarray:
    photo = cv2.imread(file)
    rows, columns = photo.shape[:2]
    ratio, scale = columns / rows, min(WIDTH / columns, HEIGHT / rows)
    size = round(columns * scale), round(rows * scale)
    picture = cv2.resize(photo, size, interpolation=cv2.INTER_AREA)
    tinted = picture.copy()
    left, right = (round(v * size[0]) for v in stage["across"])
    boxes = []
    for kind, color in COLORS.items():
        if stage[kind]:
            top, bottom = (round(v * size[1]) for v in stage[kind])
            boxes.append(((left + 1, top + 1), (right - 2, bottom - 2), color))
            cv2.rectangle(tinted, *boxes[-1], -1)
    picture = cv2.addWeighted(picture, 0.78, tinted, 0.22, 0)
    for box in boxes:
        cv2.rectangle(picture, *box, 3)
    if stage["horizon"] is not None and stage["horizon"] > 0:
        y = round(stage["horizon"] * size[1])
        for x in range(0, size[0], 24):
            cv2.line(picture, (x, y), (x + 12, y), BLACK, 4)
            cv2.line(picture, (x, y), (x + 12, y), WHITE, 2)
    regions = outlines(row)
    kinds, front = painted(regions, 400, 400), fronts(regions, 400, 400)
    found = places(stage, ratio, zlib.crc32(stage["name"].encode()))
    for place in spread(found, ratio):
        bird(picture, place, RED if is_wrong(place, kinds, front) else WHITE)
    tile = np.full((HEIGHT, WIDTH, 3), 255, "u1")
    x, y = (WIDTH - size[0]) // 2, (HEIGHT - size[1]) // 2
    tile[y : y + size[1], x : x + size[0]] = picture
    return tile


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("stages", type=Path)
    parser.add_argument("list", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("photos", nargs="+")
    args = parser.parse_args()
    stages = {each["name"]: each for each in json.loads(args.stages.read_text())}
    listed = pd.read_csv(args.list, dtype=str).set_index("photo")
    labels = read(args.labels)
    tiles = [
        drawn(stages[listed.name[photo]], labels[photo], listed.file[photo])
        for photo in args.photos
    ]
    tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % 3)
    tiles = [cv2.copyMakeBorder(t, 0, GAP, 0, GAP, 0, value=WHITE) for t in tiles]
    lines = [np.hstack(tiles[i : i + 3]) for i in range(0, len(tiles), 3)]
    sheet = np.vstack(lines)[:-GAP, :-GAP]
    cv2.imwrite(str(args.out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
