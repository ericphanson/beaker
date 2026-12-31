"""Draw joints on the pictures that the labelers saw, for a look by eye.

python draw.py OUT.jpg PAGES JOINTS.jsonl [--names dev-0001 ...] [--count 40] [--columns 8] [--side 320]
"""

import argparse
from pathlib import Path

import numpy as np
from labels import KIND, LEGS, WINGS, read
from PIL import Image, ImageDraw

COLORS = {
    "bill": "#ff3c1e",
    "neck": "#ff9f1e",
    "tail_base": "#ffaae6",
    "tail": "#ff3cc8",
    "leg": "#1e78ff",
    "ankle": "#7850ff",
    "foot": "#00e6ff",
    "shoulder": "#ffffff",
    "wrist": "#50ff3c",
    "wing_tip": "#ffe600",
}
EDGE, SIDE = 40, 640


def drawn(page: Image.Image, points: np.ndarray, side: int, name: str) -> Image.Image:
    seen = page.crop((EDGE, EDGE, EDGE + SIDE, EDGE + SIDE)).resize((side, side))
    draw, size = ImageDraw.Draw(seen), max(3, side // 100)
    at = [None if np.isnan(x) else (x * side / 100, y * side / 100) for x, y in points]
    chains = [[2, 3], *LEGS, *WINGS]
    for k, chain in enumerate(chains):
        there = [at[i] for i in chain if at[i]]
        if len(there) > 1:
            draw.line(there, fill="black", width=4)
            # The second leg and the second wing have a darker line.
            draw.line(there, fill="#ffffff" if k in (0, 1, 3) else "#999999", width=2)
    for kind, point in zip(KIND, at):
        if point:
            x, y = point
            place = [x - size, y - size, x + size, y + size]
            draw.ellipse(place, fill=COLORS[kind], outline="black")
    draw.text((4, 4), name, fill="white", stroke_width=1, stroke_fill="black")
    return seen


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("out", type=Path)
    parser.add_argument("pages", type=Path)
    parser.add_argument("joints", type=Path, nargs="+")
    parser.add_argument("--names", nargs="+")
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--columns", type=int, default=8)
    parser.add_argument("--side", type=int, default=320)
    args = parser.parse_args()
    found = read(args.joints)
    names = args.names or sorted(found)[: args.count]
    rows = -(-len(names) // args.columns)
    sheet = Image.new("RGB", (args.columns * args.side, rows * args.side))
    for k, name in enumerate(names):
        page = Image.open(args.pages / f"{name}.jpg")
        place = (k % args.columns * args.side, k // args.columns * args.side)
        sheet.paste(drawn(page, found[name], args.side, name), place)
    sheet.save(args.out, quality=85)


if __name__ == "__main__":
    main()
