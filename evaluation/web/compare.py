# /// script
# dependencies = ["pillow"]
# ///
"""Says when the pages of compare.mjs were there: uv run compare.py OUT

A page is visible when half of its content is there: of the small squares that differ from the background of the last picture.
Prints the medians, and writes a sheet with the pictures of the first run, sheet.jpg.
"""

import json
import statistics
import sys
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw

SIZE = (96, 60)
out = Path(sys.argv[1])


def difference(a, b):
    """Of each small square of the picture, whether it looks different."""
    return [value > 12 for value in ImageChops.difference(a, b).convert("L").tobytes()]


def visible(folder):
    """Seconds until the page is there, and all pictures."""
    files = sorted(folder.glob("*.jpg"))
    small = [
        Image.open(file).convert("RGB").resize(SIZE, Image.Resampling.BOX)
        for file in files
    ]
    last = small[-1]
    background = max(last.getcolors(SIZE[0] * SIZE[1]))[1]
    content = difference(Image.new("RGB", SIZE, background), last)
    for file, image in zip(files, small):
        missing = [a and b for a, b in zip(content, difference(image, last))]
        if sum(missing) <= 0.5 * sum(content):
            return int(file.stem) / 1000, files
    return float("nan"), files


runs = {}
rows = []
for line in (out / "runs.jsonl").read_text().splitlines():
    run = json.loads(line)
    run["visible"], files = visible(
        out / f"{run['name']}-{run['number']}-{run['visit']}"
    )
    runs.setdefault((run["name"], run["visit"]), []).append(run)
    if run["number"] == 1:
        at = [files[k * (len(files) - 1) // 7] for k in range(8)]
        rows.append((f"{run['name']} {run['visit']}", at))

columns = ["MB", "script", "wasm", "visible", "reacts", "ends", "memory"]
print("| Page | Visit | " + " | ".join(columns) + " | Runs |")
print("|---" * (len(columns) + 3) + "|")
for (name, visit), all in runs.items():
    values = [
        f"{statistics.median(run[column] for run in all):.3g}" for column in columns
    ]
    print(f"| {name} | {visit} | " + " | ".join(values) + f" | {len(all)} |")

sheet = Image.new("RGB", (8 * 250, len(rows) * 175), "white")
draw = ImageDraw.Draw(sheet)
for y, (name, files) in enumerate(rows):
    for x, file in enumerate(files):
        sheet.paste(
            Image.open(file).convert("RGB").resize((240, 150)), (x * 250, y * 175 + 20)
        )
        draw.text(
            (x * 250, y * 175 + 4),
            f"{name} {int(file.stem) / 1000:.1f} s",
            fill="black",
        )
sheet.save(out / "sheet.jpg")
