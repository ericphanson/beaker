# /// script
# requires-python = ">=3.12"
# dependencies = ["pillow"]
# ///
"""Makes the small pictures of the page with all backgrounds or decorations from the finished ones, in the folder `small`
beside them, and previews.webp with all backgrounds in one picture. `just backgrounds` and `just decorations` run it at the end.
After other changes, run `just small`.

A website downloads each of the small pictures when it comes into sight, so they have few bytes.
"""

import io
import json
from pathlib import Path

from PIL import Image

# The longer side in pixels, and the quality of the colors and of the transparency.
KINDS = {"backgrounds": (480, 55, 0), "decorations": (300, 60, 60)}
# The previews are squares in rows of four.
PREVIEW = 176
ACROSS = 4
# The bytes of one picture. One with many leaves gets a lower quality.
MOST = 24_000


def webp(picture, quality, alpha):
    while True:
        file = io.BytesIO()
        picture.save(file, "WEBP", quality=quality, alpha_quality=alpha, method=6)
        if file.tell() <= MOST or quality <= 20:
            return file.getvalue()
        quality -= 5


def square(picture, focus):
    side = min(picture.size)
    corner = [
        round(min(max(f * all - side / 2, 0), all - side))
        for f, all in zip(focus, picture.size)
    ]
    box = (corner[0], corner[1], corner[0] + side, corner[1] + side)
    return picture.crop(box).resize((PREVIEW, PREVIEW), Image.Resampling.LANCZOS)


def previews(folder):
    entries = json.loads((folder / "backgrounds.json").read_text())
    down = -(-len(entries) // ACROSS)
    previews = Image.new("RGB", (ACROSS * PREVIEW, down * PREVIEW))
    for number, entry in enumerate(entries):
        row, column = divmod(number, ACROSS)
        picture = Image.open(folder / f"{entry['name']}.webp").convert("RGB")
        place = (column * PREVIEW, row * PREVIEW)
        previews.paste(square(picture, entry["focus"]), place)
    previews.save(folder / "previews.webp", quality=72, method=6)


def main():
    for kind, (side, quality, alpha) in KINDS.items():
        folder = Path("beaker-collage") / kind
        small = folder / "small"
        small.mkdir(exist_ok=True)
        entries = json.loads((folder / f"{kind}.json").read_text())
        names = [f"{entry['name']}.webp" for entry in entries]
        for name in names:
            picture = Image.open(folder / name)
            picture.thumbnail((side, side), Image.Resampling.LANCZOS, reducing_gap=None)
            (small / name).write_bytes(webp(picture, quality, alpha))
        for file in small.iterdir():
            if file.name not in names:
                file.unlink()
        sizes = [file.stat().st_size for file in small.iterdir()]
        print(f"{kind}: {len(sizes)} files, {sum(sizes)} bytes, at most {max(sizes)}")
    previews(Path("beaker-collage/backgrounds"))


if __name__ == "__main__":
    main()
