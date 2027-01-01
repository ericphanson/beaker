# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pillow"]
# ///
"""Makes the pictures that a collage can have as a background, in beaker-collage/backgrounds. Run it with
`just backgrounds FOLDER`.

backgrounds.json lists them with their sources. For each one, the script cuts off frames, margins and signatures, removes
the fold of a page, scales the picture, and writes its size and its mean color back to the list. A picture with too many
leaves for a small file is blurred a little (`soft`, in pixels). FOLDER keeps the scans. Those that are not in it are
downloaded, except for the ones without a link to a scan: save the photo from its page as FOLDER/NAME. With names after
FOLDER, it makes only these pictures. Afterwards, `just` runs small.py and wind.py for everything that follows from them.

plates/ gets a small picture of each whole scan, for the page with the credits of a collage. Of a photo without a link to
a scan, it shows the same part as the background, because nothing else of it is published.
"""

import argparse
import io
import json
import re
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms, ImageFilter

SIDE = 2400
# The bytes of one picture. One with much detail gets fewer pixels before its quality suffers.
MOST = 360_000
QUALITIES = range(84, 56, -4)
SCALES = [1, 0.85, 0.72, 0.6]
# The longer side of a small picture of the whole scan.
PLATE = 500
# A line of pixels at the edge of a scan that is darker than this belongs to its border.
DARK = 45
# Half of the width of the strip that hides a fold, in pixels.
FOLD = 9
AGENT = {"User-Agent": "beaker-tools/0.1"}
Image.MAX_IMAGE_PIXELS = None


def scan(entry, folder):
    file = folder / entry["name"]
    if not file.exists():
        request = urllib.request.Request(entry["scan"], headers=AGENT)
        with urllib.request.urlopen(request, timeout=120) as answer:
            file.write_bytes(answer.read())
    return in_srgb(Image.open(file))


def in_srgb(picture):
    """Some museums save in Adobe RGB, and the colors would be pale without the profile."""
    profile = picture.info.pop("icc_profile", None)
    if profile:
        profile = ImageCms.ImageCmsProfile(io.BytesIO(profile))
        if "srgb" not in ImageCms.getProfileDescription(profile).lower():
            picture = ImageCms.profileToProfile(
                picture, profile, ImageCms.createProfile("sRGB"), outputMode="RGB"
            )
            picture.info.pop("icc_profile", None)
    return picture.convert("RGB")


def without_fold(picture, at):
    """Fades from one side of the fold to the other, with the grain of the paper beside it."""
    pixels = np.asarray(picture).astype(float)
    left, right = [
        pixels[:, k - 3 : k + 3].mean(axis=1, keepdims=True)
        for k in (at - FOLD, at + FOLD)
    ]
    beside = pixels[:, at - 5 * FOLD : at - 3 * FOLD]
    grain = (beside - beside.mean(axis=1, keepdims=True)).clip(-6, 6)
    part = np.linspace(0, 1, 2 * FOLD)[None, :, None]
    pixels[:, at - FOLD : at + FOLD] = left * (1 - part) + right * part + grain
    return Image.fromarray(pixels.round().clip(0, 255).astype(np.uint8))


def webp(picture, quality):
    file = io.BytesIO()
    picture.save(file, "WEBP", quality=quality, method=6)
    return file.getvalue()


def without_border(picture):
    """Scans of some paintings have a black border."""
    light = np.asarray(picture.convert("L")).astype(float)
    sides = []
    for lines in (light.mean(axis=1), light.mean(axis=0)):
        inside = np.flatnonzero(lines > DARK)
        sides.append((inside[0], inside[-1] + 1) if inside.size else (0, lines.size))
    (top, bottom), (left, right) = sides
    return picture.crop((left, top, right, bottom))


def plate(picture):
    small = picture.copy()
    small.thumbnail((PLATE, PLATE), Image.Resampling.LANCZOS)
    return webp(small, 82)


def small_enough(picture, soft):
    for scale in SCALES:
        size = [round(side * scale) for side in picture.size]
        scaled = picture.resize(size, Image.Resampling.LANCZOS)
        scaled = scaled.filter(ImageFilter.GaussianBlur(soft)) if soft else scaled
        for quality in QUALITIES:
            data = webp(scaled, quality)
            if len(data) <= MOST:
                return data, f"{size}, quality {quality}"
    raise ValueError("this picture has too much detail")


def lines(value, level=0):
    """JSON in which what belongs together stays on one line: what is short, and lists of numbers or points."""
    text = json.dumps(value, ensure_ascii=False)
    short = len(text) < 120 and level > 1
    if short or not isinstance(value, (dict, list)) or not re.search(r"[a-z{]", text):
        return text
    if isinstance(value, dict):
        parts = [
            f"{json.dumps(key)}: {lines(part, level + 1)}" for key, part in value.items()
        ]
    else:
        parts = [lines(part, level + 1) for part in value]
    start, end = text[0], text[-1]
    apart = "\n" + " " * (level + 1)
    return start + apart + ("," + apart).join(parts) + "\n" + " " * level + end


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scans", type=Path)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--to", type=Path, default=Path("beaker-collage/backgrounds"))
    args = parser.parse_args()
    args.scans.mkdir(parents=True, exist_ok=True)
    file = args.to / "backgrounds.json"
    entries = json.loads(file.read_text())
    for entry in entries:
        if args.names and entry["name"] not in args.names:
            continue
        picture = scan(entry, args.scans)
        whole = without_border(picture) if entry.get("scan") else None
        if fold := entry.get("fold"):
            picture = without_fold(picture, fold)
        sides = [picture.width, picture.height] * 2
        picture = picture.crop(
            [round(f * side) for f, side in zip(entry["crop"], sides)]
        )
        picture.thumbnail((SIDE, SIDE), Image.Resampling.LANCZOS)
        entry["color"] = [round(c) for c in np.asarray(picture).mean(axis=(0, 1))]
        data, how = small_enough(picture, entry.get("soft"))
        entry["size"] = list(Image.open(io.BytesIO(data)).size)
        made = args.to / f"{entry['name']}.webp"
        made.write_bytes(data)
        whole = whole or Image.open(made).convert("RGB")
        (args.to / "plates" / made.name).write_bytes(plate(whole))
        print(f"{entry['name']}: {how}, {len(data)} bytes")
    file.write_text(lines(entries) + "\n")


if __name__ == "__main__":
    main()
