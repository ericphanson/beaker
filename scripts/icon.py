# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow"]
# ///
"""Makes the icons of the GUI from a cutout of the green-backed kingfisher among the example photos (`just icon`)."""

import argparse
import io
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

GROUND = "#b9e0ec"  # The paper of a new collage
SIDE = 1024
# The square around the head, as fractions of the width of the cutout: its left and upper edge and its side
SQUARE = (0.21, -0.17, 0.84)


def draw(bird: Image.Image) -> Image.Image:
    """The bird as a sticker, on a square without margins."""
    left, top, side = (round(part * bird.width) for part in SQUARE)
    layer = Image.new("RGBA", (side, side))
    layer.paste(bird, (-left, -top))
    layer = layer.resize((SIDE, SIDE), Image.Resampling.LANCZOS)
    blurred = layer.getchannel("A").filter(ImageFilter.GaussianBlur(SIDE * 0.018))
    rim = blurred.point(lambda alpha: 255 if alpha > 28 else 0).filter(ImageFilter.GaussianBlur(2))
    page = Image.new("RGBA", (SIDE, SIDE), GROUND)
    page.paste("white", mask=rim)
    page.alpha_composite(layer)
    return page


def rounded(page: Image.Image) -> Image.Image:
    corner = Image.new("L", (4 * SIDE, 4 * SIDE))
    box = (0, 0, 4 * SIDE - 1, 4 * SIDE - 1)
    ImageDraw.Draw(corner).rounded_rectangle(box, radius=0.9 * SIDE, fill=255)
    page = page.copy()
    page.putalpha(corner.resize(page.size, Image.Resampling.LANCZOS))
    return page


def icns(icon: Image.Image) -> bytes:
    """The format of a Mac: a list of PNG files with a name for each size."""
    content = b""
    for name, side in {"ic11": 32, "ic12": 64, "ic07": 128, "ic08": 256, "ic09": 512}.items():
        png = io.BytesIO()
        icon.resize((side, side), Image.Resampling.LANCZOS).save(png, "PNG", optimize=True)
        content += name.encode() + (8 + png.tell()).to_bytes(4) + png.getvalue()
    return b"icns" + (8 + len(content)).to_bytes(4) + content


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cutout", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    page = draw(Image.open(args.cutout).convert("RGBA"))
    sized = lambda image, side: image.resize((side, side), Image.Resampling.LANCZOS)
    # A phone rounds the corners by itself.
    small = sized(page, 180).convert("RGB")
    small.quantize(128, dither=Image.Dither.FLOYDSTEINBERG).save(args.folder / "icon-site.png", optimize=True)
    icon = rounded(page)
    sized(icon, 256).save(args.folder / "icon.png", optimize=True)
    icon.save(args.folder / "icon.ico", sizes=[(side, side) for side in (16, 32, 48, 256)])
    # Icons on a Mac have a margin.
    mac = Image.new("RGBA", (SIDE, SIDE))
    mac.paste(sized(icon, 824), (100, 100))
    (args.folder / "icon.icns").write_bytes(icns(mac))


main()
