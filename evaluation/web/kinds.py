#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow==12.0.0"]
# ///
"""Turn a few JPEGs into one file of every kind that beaker reads, and some that it must refuse.

    uv run evaluation/web/kinds.py PHOTO_DIR OUTPUT_DIR

The RAW files are synthetic. They contain only what beaker looks for: a TIFF header with the
manufacturer's magic number, metadata, and a JPEG preview somewhere in the file.
"""

import io
import struct
import sys
from pathlib import Path

from PIL import Image

photos, output = map(Path, sys.argv[1:])
output.mkdir(parents=True, exist_ok=True)
files = sorted(photos.glob("*.jpg"))[:3]


def exif(orientation: int) -> Image.Exif:
    block = Image.Exif()
    block.endian = "<"
    block[0x0112] = orientation
    block[0x010F] = "Maker"
    block.get_ifd(0x8769).update(
        {0x9003: "2025:07:25 15:14:38", 0x9291: "25", 0x920A: 400.0}
    )
    block.get_ifd(0x8825).update(
        {1: "N", 2: (52.0, 22.0, 12.0), 3: "E", 4: (4.0, 54.0, 0.0)}
    )
    return block


def save(photo: Image.Image, name: str, **options) -> bytes:
    photo.save(output / name, **options)
    return (output / name).read_bytes()


for k, file in enumerate(files):
    photo = Image.open(file).convert("RGB")
    for turn in range(1, 9):
        save(photo, f"{k}-turned-{turn}.jpg", quality=90, exif=exif(turn))
    save(photo, f"{k}-progressive.jpg", quality=90, progressive=True)
    save(photo.convert("L"), f"{k}-gray.jpg", quality=90)
    save(photo.convert("CMYK"), f"{k}-cmyk.jpg", quality=90)
    save(photo, f"{k}.png", exif=exif(6))
    clear = photo.copy()
    clear.putalpha(photo.convert("L"))
    save(clear, f"{k}-clear.png")
    save(photo, f"{k}-lossy.webp", quality=85, exif=exif(3))
    save(photo, f"{k}-lossless.webp", lossless=True)
    save(photo, f"{k}.tif", compression="tiff_lzw")
    save(photo, f"{k}.bmp")

    preview = io.BytesIO()
    photo.save(preview, "JPEG", quality=90)
    block = exif(8).tobytes()[6:]  # Without the prefix "Exif\0\0"
    makers = {"cr2": b"*\0", "nef": b"*\0", "orf": b"RO", "rw2": b"U\0"}
    for name, magic in makers.items():
        raw = (
            block[:2]
            + magic
            + block[4:]
            + bytes(999)
            + preview.getvalue()
            + bytes(9999)
        )
        (output / f"{k}.{name}").write_bytes(raw)
    (output / f"{k}-cut-short.jpg").write_bytes(
        file.read_bytes()[: file.stat().st_size // 2]
    )
    box = struct.pack(">I", 24) + b"ftypheic" + bytes(4) + b"mif1heic"
    (output / f"{k}.heic").write_bytes(box + bytes(999))
