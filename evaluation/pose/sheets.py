# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas", "pillow", "pyarrow"]
# ///
"""Contact sheets for labeling, which show nothing but the photos and a number.

    uv run --with-requirements sheets.py python -I sheets.py DATA photos|birds OUT [--shuffle SEED]

`photos` shows each photo of `photos.csv`. `birds` shows each bird of `birds.csv` twice: the photo with a box around
the bird, and the bird close up. `--shuffle` gives the photos other numbers in another order, for labeling them a second
time; `key.csv` in OUT says which is which and is not for the labeler.
"""

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

HERE = Path(__file__).parent
HOME = Path.home() / "beaker-data"
FOLDERS = {
    "cc0": HOME / "cc0/photos",
    "voc": HOME / "eval/cutout/dev/photos",
    "commons": HOME / "eval/sharpness/dev/commons",
}
FONT = ImageFont.load_default(22)


def opened(path: Path, box=None, longest: int = 2048) -> Image.Image:
    with Image.open(path) as photo:
        photo = ImageOps.exif_transpose(photo).convert("RGB")
    photo.thumbnail((longest, longest))
    return photo


def fitted(photo: Image.Image, width: int, height: int) -> Image.Image:
    tile = Image.new("RGB", (width, height), "white")
    photo = ImageOps.contain(photo, (width - 6, height - 6))
    tile.paste(photo, ((width - photo.width) // 2, (height - photo.height) // 2))
    return tile


def bird_tile(path: Path, box, width: int, height: int) -> Image.Image:
    """The whole photo beside a close-up with twice the bird's length around it."""
    photo = opened(path)
    w, h = photo.size
    x0, y0, x1, y1 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    side = max(3 * max(x1 - x0, y1 - y0), 48)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    close = photo.crop(
        (int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2))
    )
    whole = photo.copy()
    border = max(2, w // 250)
    ImageDraw.Draw(whole).rectangle(
        (x0 - 2 * border, y0 - 2 * border, x1 + 2 * border, y1 + 2 * border),
        outline="red",
        width=border,
    )
    tile = Image.new("RGB", (width, height), "white")
    tile.paste(fitted(whole, width - height, height), (0, 0))
    tile.paste(
        fitted(close.resize((height, height), Image.LANCZOS), height, height),
        (width - height, 0),
    )
    return tile


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("data", type=Path)
    parser.add_argument("what", choices=("photos", "birds"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--shuffle", type=int)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(HERE / f"{args.what}.csv")
    if args.shuffle is not None:
        rows = rows.sample(frac=1, random_state=args.shuffle).reset_index(drop=True)
    rows["shown_as"] = [f"{args.what[0]}{k:03}" for k in range(len(rows))]
    rows.to_csv(args.out / "key.csv", index=False)
    columns, lines, width, height = (
        (5, 4, 400, 330) if args.what == "photos" else (3, 5, 640, 270)
    )
    label = 26
    page = columns * lines
    for start in range(0, len(rows), page):
        sheet = Image.new(
            "RGB", (columns * width, lines * (height + label)), "lightgray"
        )
        draw = ImageDraw.Draw(sheet)
        for k, r in enumerate(rows[start : start + page].itertuples()):
            x, y = k % columns * width, k // columns * (height + label)
            if args.what == "photos":
                tile = fitted(opened(FOLDERS[r.set] / r.file), width, height)
            else:
                path = args.data / "flocks" / f"{r.photo}.jpg"
                tile = bird_tile(path, (r.x0, r.y0, r.x1, r.y1), width, height)
            draw.text((x + 6, y), r.shown_as, fill="black", font=FONT)
            sheet.paste(tile, (x, y + label))
        sheet.save(args.out / f"{args.what}-{start // page + 1:02}.jpg", quality=85)


if __name__ == "__main__":
    main()
