"""Draw a map of a bird's parts by hand: a page with rulers for reading off polygons, and the map that they make.

    python draw.py page CUTOUT.png PAGE.jpg
    python draw.py map CUTOUT.png POLYGONS.json MAP.png [--show COLORED.jpg]

The rulers go from 0 to 100 along the longer side of the cutout. POLYGONS.json is a list of parts with their polygons on
these rulers, such as [["far_wing", [31, 27.5, 40, 26, ...]], ["near_wing", [...]]]. Later polygons cover earlier ones, and
what no polygon covers is body. Polygons should be generous outside of the bird, because the cutout limits them.

The map is a gray picture as large as the cutout, with the numbers of PARTS. docs/training/parts.md explains what we
used it for.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PARTS = ["nothing", "head", "body", "near_wing", "far_wing", "tail", "legs"]
COLORS = np.array(
    [
        (150, 160, 165),
        (255, 140, 0),
        (235, 235, 225),
        (40, 110, 255),
        (190, 60, 220),
        (30, 190, 70),
        (230, 30, 40),
    ]
)
BODY = PARTS.index("body")
LEAST_ALPHA = 26  # Fainter pixels belong to no part.
SLIVER = 0.02  # Pieces of the body smaller than this fraction of the bird are gaps between a polygon and the outline.
SIDE, MARGIN = 960, 40


def page(cutout: Image.Image) -> Image.Image:
    """The cutout with rulers and a grid."""
    scale = SIDE / max(cutout.size)
    bird = cutout.resize(
        (round(cutout.width * scale), round(cutout.height * scale)),
        Image.Resampling.LANCZOS,
    )
    sheet = Image.new(
        "RGB", (bird.width + 2 * MARGIN, bird.height + 2 * MARGIN), tuple(COLORS[0])
    )
    sheet.paste(bird, (MARGIN, MARGIN), bird)
    draw, font = ImageDraw.Draw(sheet, "RGBA"), ImageFont.load_default(16)
    for number in range(0, 101, 5):
        at, is_labeled = MARGIN + number * SIDE / 100, number % 10 == 0
        line = (255, 255, 255, 110 if is_labeled else 45)
        if at <= MARGIN + bird.width:
            draw.line([(at, MARGIN), (at, MARGIN + bird.height)], fill=line)
            if is_labeled:
                draw.text((at - 8, 12), str(number), fill="black", font=font)
        if at <= MARGIN + bird.height:
            draw.line([(MARGIN, at), (MARGIN + bird.width, at)], fill=line)
            if is_labeled:
                draw.text((8, at - 9), str(number), fill="black", font=font)
    return sheet


def parts(cutout: Image.Image, polygons: list) -> np.ndarray:
    """The number of the part of each pixel."""
    unit = max(cutout.size) / 100
    drawn = Image.new("L", cutout.size, BODY)
    for name, corners in polygons:
        points = [(x * unit, y * unit) for x, y in zip(corners[::2], corners[1::2])]
        ImageDraw.Draw(drawn).polygon(points, fill=PARTS.index(name))
    of = np.array(drawn)
    is_bird = np.asarray(cutout)[..., 3] >= LEAST_ALPHA
    of[~is_bird] = 0
    return without_slivers(of, is_bird.sum())


def without_slivers(of: np.ndarray, size: int) -> np.ndarray:
    """Gives small pieces of the body to the nearest other part. The largest piece always stays."""
    count, pieces, stats, _ = cv2.connectedComponentsWithStats(
        (of == BODY).astype(np.uint8), connectivity=8
    )
    others = [k for k in range(1, len(PARTS)) if k != BODY and (of == k).any()]
    if count < 3 or not others:
        return of
    areas = stats[:, cv2.CC_STAT_AREA]
    largest = 1 + areas[1:].argmax()
    slivers = [k for k in range(1, count) if k != largest and areas[k] < SLIVER * size]
    away = [
        cv2.distanceTransform((of != k).astype(np.uint8), cv2.DIST_L2, 5)
        for k in others
    ]
    nearest = np.array(others, np.uint8)[np.argmin(away, axis=0)]
    return np.where(np.isin(pieces, slivers), nearest, of)


def colored(cutout: Image.Image, of: np.ndarray) -> Image.Image:
    """The cutout with its parts in color, for a look by eye."""
    pixels = np.asarray(cutout).astype(float)
    alpha = pixels[..., 3:] / 255
    mixed = 0.45 * pixels[..., :3] + 0.55 * COLORS[of]
    return Image.fromarray((mixed * alpha + COLORS[0] * (1 - alpha)).astype(np.uint8))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("page", help="Draw the cutout with rulers")
    one.add_argument("cutout", type=Path)
    one.add_argument("out", type=Path)
    other = commands.add_parser("map", help="Make the map from polygons")
    other.add_argument("cutout", type=Path)
    other.add_argument("polygons", type=Path)
    other.add_argument("out", type=Path)
    other.add_argument(
        "--show", type=Path, help="Also save the cutout with its parts in color"
    )
    args = parser.parse_args()
    cutout = Image.open(args.cutout).convert("RGBA")
    if args.command == "page":
        page(cutout).save(args.out, quality=88)
        return
    of = parts(cutout, json.loads(args.polygons.read_text()))
    Image.fromarray(of).save(args.out)
    if args.show:
        colored(cutout, of).save(args.show, quality=90)


if __name__ == "__main__":
    main()
