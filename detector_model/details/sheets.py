"""Make one folder for each labeler: sheets with six birds and rulers, list.txt and the instructions.

    python sheets.py BIRDS.parquet PHOTOS OUT --names NAMES.txt --folders 3 --prefix a [--seed 1]

NAMES has the birds to label, one per line. They are shuffled, so that each labeler gets all kinds. Another seed and
prefix give a second, independent labeling.
"""

import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

SIDE, EDGE = 500, 22  # of a picture, and its rulers
ACROSS, DOWN = 3, 2
AROUND = 1.4  # a picture shows this many times the longer side of the bird


def square(bird) -> np.ndarray:
    """The part of the photo in the picture of a bird: left, top and side, in pixels of the photo."""
    x0, y0, x1, y1 = np.array(bird.box) * [*bird.size, *bird.size]
    side = AROUND * max(x1 - x0, y1 - y0)
    return np.array([(x0 + x1 - side) / 2, (y0 + y1 - side) / 2, side])


def picture(photo: np.ndarray, bird) -> np.ndarray:
    x0, y0, side = square(bird)
    scale = SIDE / side
    if scale < 0.8:
        photo = cv2.GaussianBlur(photo, (0, 0), 0.45 * np.sqrt(1 / scale**2 - 1))
    move = np.array([[scale, 0, -x0 * scale], [0, scale, -y0 * scale]])
    seen = cv2.warpAffine(photo, move, (SIDE, SIDE), flags=cv2.INTER_LINEAR)
    lines = seen.copy()
    whole = np.full((SIDE + EDGE, SIDE + EDGE, 3), 255, "u1")
    for k in range(0, 100, 10):
        at = k * SIDE // 100
        if k:
            cv2.line(lines, (at, 0), (at, SIDE), (255, 255, 255), 1)
            cv2.line(lines, (0, at), (SIDE, at), (255, 255, 255), 1)
        for x, y in ((EDGE + at - 6, 15), (1, EDGE + at + 4)):
            cv2.putText(whole, str(k), (x, y), 0, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
    whole[EDGE:, EDGE:] = cv2.addWeighted(seen, 0.75, lines, 0.25, 0)
    low = SIDE + EDGE
    cv2.rectangle(whole, (EDGE, low - 20), (EDGE + 90, low), (0, 0, 0), -1)
    white = (255, 255, 255)
    cv2.putText(whole, bird.name, (EDGE + 3, low - 6), 0, 0.42, white, 1, cv2.LINE_AA)
    return whole


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("birds", type=Path)
    parser.add_argument("photos", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--names", type=Path, required=True)
    parser.add_argument("--folders", type=int, required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    birds = pd.read_parquet(args.birds)
    birds.index = birds.name
    names = args.names.read_text().split()
    random.Random(args.seed).shuffle(names)
    for k in range(args.folders):
        folder, few = args.out / f"{args.prefix}{k + 1}", names[k :: args.folders]
        folder.mkdir(parents=True)
        for start in range(0, len(few), ACROSS * DOWN):
            size = (DOWN * (SIDE + EDGE), ACROSS * (SIDE + EDGE), 3)
            sheet = np.full(size, 255, "u1")
            for i, name in enumerate(few[start : start + ACROSS * DOWN]):
                bird = next(birds.loc[[name]].itertuples(index=False))
                photo = cv2.imread(str(args.photos / f"{bird.photo}.jpg"))
                y, x = (i // ACROSS) * (SIDE + EDGE), (i % ACROSS) * (SIDE + EDGE)
                part = sheet[y : y + SIDE + EDGE, x : x + SIDE + EDGE]
                part[:] = picture(photo, bird)
            number = start // (ACROSS * DOWN) + 1
            quality = [cv2.IMWRITE_JPEG_QUALITY, 88]
            cv2.imwrite(str(folder / f"sheet-{number:02}.jpg"), sheet, quality)
        (folder / "list.txt").write_text("\n".join(few) + "\n")
        shutil.copy(Path(__file__).with_name("LABELS.md"), folder)
        print(folder, len(few))


if __name__ == "__main__":
    main()
