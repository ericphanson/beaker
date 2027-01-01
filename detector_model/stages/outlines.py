"""The pages for people or agents who mark sky, water and ground, and what they wrote down.

    python outlines.py pages LIST.csv OUT          photos with rulers from 0 to 100, as OUT/0001.jpg ...
    python outlines.py drawn LABELS.jsonl PAGES OUT  the same with the outlines, to look for errors
    python outlines.py check LABELS.jsonl          what doesn't follow LABELS.md

LIST.csv has the columns `photo` and `file`.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

STAGES = ["good", "limited", "no"]
# The outlines of LABELS.md in the words of bands.py
WORDS = {"sky": "sky", "water": "water", "ground": "ground", "else": "rest"}
WORDS["front"] = "rest"
COLORS = {"sky": (255, 190, 90), "water": (230, 60, 0), "ground": (40, 140, 240)}
COLORS |= {"else": (150, 150, 150), "front": (0, 230, 230)}
SIDE, EDGE = 900, 26


def read(path: Path) -> dict[str, dict]:
    """The labels by photo. The last line for a photo counts."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    return {row["photo"]: row for row in rows}


def outlines(row: dict) -> list[dict]:
    """The regions in the form that bands.py reads."""
    return [
        {"kind": WORDS[name], "outline": points, "front": name == "front"}
        for name, points in row.get("regions", [])
    ]


def errors(row: dict) -> list[str]:
    found = []
    if row.get("stage") not in STAGES:
        found.append("stage")
    if row.get("stage") != "no":
        if not row.get("regions"):
            found.append("no regions")
        if "horizon" not in row:
            found.append("no horizon")
    for name, points in row.get("regions", []):
        if name not in WORDS:
            found.append(f"region {name}")
        at = np.array(points, float)
        if at.ndim != 2 or at.shape[1] != 2 or len(at) < 3:
            found.append(f"outline of {name}")
        elif at.min() < -1 or at.max() > 101:
            found.append(f"{name} is outside of the photo")
    return found


def page(photo: np.ndarray) -> np.ndarray:
    """The photo with rulers and thin lines, 10 apart."""
    scale = SIDE / max(photo.shape[:2])
    photo = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    height, width = photo.shape[:2]
    lines = photo.copy()
    for k in range(1, 10):
        x, y = round(k * width / 10), round(k * height / 10)
        for color, shift in (((0, 0, 0), 1), ((255, 255, 255), 0)):
            cv2.line(lines, (x + shift, 0), (x + shift, height), color)
            cv2.line(lines, (0, y + shift), (width, y + shift), color)
    out = np.full((height + EDGE, width + EDGE, 3), 255, "u1")
    out[EDGE:, EDGE:] = cv2.addWeighted(photo, 0.6, lines, 0.4, 0)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for k in range(0, 101, 10):
        x, y = EDGE + round(k * width / 100), EDGE + round(k * height / 100)
        x, y = min(x, width + EDGE - 24), min(y, height + EDGE - 4)
        cv2.putText(out, str(k), (x - 6, 18), font, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        if k:
            cv2.putText(out, str(k), (1, y + 4), font, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def drawn(picture: np.ndarray, row: dict) -> np.ndarray:
    """The page with the outlines and the horizon (red)."""
    size = np.array([picture.shape[1] - EDGE, picture.shape[0] - EDGE])
    over = picture.copy()
    for name, points in row.get("regions", []):
        at = np.round(np.array(points) / 100 * size + EDGE).astype("i4")
        cv2.fillPoly(over, [at], COLORS[name])
    out = cv2.addWeighted(picture, 0.6, over, 0.4, 0)
    if row.get("horizon") is not None:
        y = round(row["horizon"] / 100 * size[1] + EDGE)
        cv2.line(out, (EDGE, y), (out.shape[1], y), (0, 0, 255), 2)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    todo = parser.add_subparsers(dest="todo", required=True)
    pages = todo.add_parser("pages")
    pages.add_argument("list", type=Path)
    draw = todo.add_parser("drawn")
    draw.add_argument("labels", type=Path)
    draw.add_argument("pages", type=Path)
    for each in (pages, draw):
        each.add_argument("out", type=Path)
    todo.add_parser("check").add_argument("labels", type=Path)
    args = parser.parse_args()
    if args.todo == "pages":
        args.out.mkdir(parents=True, exist_ok=True)
        for row in pd.read_csv(args.list, dtype=str).itertuples():
            picture = page(cv2.imread(row.file))
            cv2.imwrite(str(args.out / f"{row.photo}.jpg"), picture)
        return
    rows = read(args.labels)
    for name, row in rows.items():
        if found := errors(row):
            print(name, ", ".join(found))
        elif args.todo == "drawn" and row["stage"] != "no":
            args.out.mkdir(parents=True, exist_ok=True)
            picture = drawn(cv2.imread(str(args.pages / f"{name}.jpg")), row)
            cv2.imwrite(str(args.out / f"{name}.jpg"), picture)
    print(len(rows), "photos")


if __name__ == "__main__":
    main()
