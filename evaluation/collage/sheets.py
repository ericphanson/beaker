# /// script
# requires-python = ">=3.12"
# dependencies = ["pillow", "polars"]
# ///
"""The sheets on which the judges see the birds, without what beaker thinks of them.

    alias sheets="uv run --with-requirements sheets.py python -I sheets.py"
    sheets make DIR OUT KEY       write OUT/sheet-01.png and so on, and which number is which bird to KEY
    sheets examples DIR OUT ID... write OUT/examples.png with other birds
    sheets template KEY OUT       write an empty answer sheet

DIR is the folder of `material.py`. KEY must not be where the judges are.
"""

import argparse
import random
from pathlib import Path

import polars as pl
from PIL import Image, ImageDraw, ImageFont, ImageOps

COLUMNS, ROWS = 3, 6
CUTOUT, PHOTO, HIGH, GAP, HEAD = 300, 270, 300, 10, 22
REPEATS = 40  # birds that are shown twice, to see whether a judge gives the same answer again
APART = 5  # sheets at least between the two
# Neither white nor dark birds vanish on it.
GROUND, PAPER, INK, FRAME = (
    (196, 208, 203),
    (255, 255, 255),
    (30, 30, 30),
    (255, 210, 0),
)
# A bird of the usual size is about 265 pixels long: 140 pixels are the size to the eye that all birds have in common.
UNIT = 140
SMALLEST = 0.4


def in_collage(bird: dict) -> float:
    """How large a collage shows the bird, relative to the others. The same as `weight` in `arrange_with`."""
    detailed = min(max(bird["clear"] ** 0.35, 0.72), 1.12)
    return max(min(detailed, bird["size"]), SMALLEST)


def cell(folder: Path, bird: dict, name: str) -> Image.Image:
    """The bird as it would be in the collage, and the photo with a box around it."""
    picture = Image.new("RGB", (CUTOUT + PHOTO + GAP, HEAD + HIGH), PAPER)
    draw = ImageDraw.Draw(picture)
    draw.text((2, 1), name, INK, ImageFont.load_default(18))

    cutout = Image.open(folder / "cutouts" / (bird["id"] + ".png")).convert("RGBA")
    scale = in_collage(bird) * UNIT / bird["unit"]
    scale = min(scale, (CUTOUT - 8) / max(cutout.size))
    size = [max(1, round(side * scale)) for side in cutout.size]
    # Hidden colors must not bleed into the edges.
    cutout = cutout.convert("RGBa").resize(size, Image.Resampling.LANCZOS).convert("RGBA")
    ground = Image.new("RGB", (CUTOUT, HIGH), GROUND)
    ground.paste(cutout, ((CUTOUT - size[0]) // 2, (HIGH - size[1]) // 2), cutout)
    picture.paste(ground, (0, HEAD))

    there = next((folder / "photos" / bird["part"]).glob(bird["id"] + ".*"))
    photo = ImageOps.exif_transpose(Image.open(there)).convert("RGB")
    scale = min(PHOTO / photo.width, HIGH / photo.height)
    small = photo.resize(
        (round(photo.width * scale), round(photo.height * scale)),
        Image.Resampling.LANCZOS,
    )
    ratio = small.width / bird["photo_width"]
    left, top, right, bottom = [side * ratio for side in bird["box"]]
    box = [
        max(0, left - 2),
        max(0, top - 2),
        min(small.width - 1, right + 2),
        min(small.height - 1, bottom + 2),
    ]
    ImageDraw.Draw(small).rectangle(box, outline=FRAME, width=1)
    picture.paste(small, (CUTOUT + GAP, HEAD + (HIGH - small.height) // 2))
    return picture


def sheet(cells: list[Image.Image]) -> Image.Image:
    wide, high = cells[0].size
    rows = -(-len(cells) // COLUMNS)
    picture = Image.new("RGB", (COLUMNS * (wide + 2 * GAP), rows * (high + GAP)), PAPER)
    for k, each in enumerate(cells):
        picture.paste(each, (k % COLUMNS * (wide + 2 * GAP) + GAP, k // COLUMNS * (high + GAP)))
    return picture


def make(folder: Path, out: Path, key: Path) -> None:
    birds = {bird["id"]: bird for bird in pl.read_parquet(folder / "drawn.parquet").iter_rows(named=True)}
    dice = random.Random("beaker collage sheets")
    names = sorted(birds)
    dice.shuffle(names)
    # The second showing of a bird goes to a place that is far enough from the first.
    each = COLUMNS * ROWS
    for name in dice.sample(names[: len(names) // 2], REPEATS):
        first = names.index(name) + (APART + 1) * each + REPEATS
        names.insert(dice.randrange(first, len(names) + 1), name)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for number in range(0, len(names), each):
        page = names[number : number + each]
        cells = [cell(folder, birds[name], str(number + k + 1)) for k, name in enumerate(page)]
        file = f"sheet-{number // each + 1:02}.png"
        sheet(cells).save(out / file, optimize=True)
        rows += [(number + k + 1, file, name) for k, name in enumerate(page)]
    shown = pl.DataFrame(rows, schema=["number", "sheet", "id"], orient="row")
    key.parent.mkdir(parents=True, exist_ok=True)
    shown.write_csv(key)
    places = shown.group_by("id").agg(pl.col("number")).filter(pl.col("number").list.len() > 1)["number"].to_list()
    print(
        shown["sheet"].n_unique(),
        "sheets,",
        shown.height,
        "numbers,",
        len(places),
        "birds twice",
    )
    assert all((b - 1) // each - (a - 1) // each >= APART for a, b in places)


def examples(folder: Path, out: Path, *names: str) -> None:
    drawn = set(pl.read_parquet(folder / "drawn.parquet")["id"])
    pool = pl.read_parquet(folder / "pool-facts.parquet").filter(pl.col("id").is_in(names))
    birds = {bird["id"]: bird for bird in pool.iter_rows(named=True)}
    assert not drawn & set(names)
    cells = [cell(folder, birds[name], f"Example {chr(65 + k)}") for k, name in enumerate(names)]
    out.mkdir(parents=True, exist_ok=True)
    sheet(cells).save(out / "examples.png", optimize=True)


def template(key: Path, out: Path) -> None:
    pl.read_csv(key).select("number", verdict=pl.lit(""), reason=pl.lit("")).write_csv(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    steps = parser.add_subparsers(required=True)
    command = steps.add_parser("make")
    for path in ("folder", "out", "key"):
        command.add_argument(path, type=Path)
    command.set_defaults(run=lambda args: make(args.folder, args.out, args.key))
    command = steps.add_parser("examples")
    command.add_argument("folder", type=Path)
    command.add_argument("out", type=Path)
    command.add_argument("names", nargs="+")
    command.set_defaults(run=lambda args: examples(args.folder, args.out, *args.names))
    command = steps.add_parser("template")
    command.add_argument("key", type=Path)
    command.add_argument("out", type=Path)
    command.set_defaults(run=lambda args: template(args.key, args.out))
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
