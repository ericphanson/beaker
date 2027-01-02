# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "opencv-python-headless", "pillow"]
# ///
"""Makes beaker-collage/backgrounds/wind, where each background has a small map that says what moves in it in a scene. `just small`
runs it, also after `just backgrounds`.

Each pixel of a map is a part of the whole picture. Red and green are where this part goes, to the right and down, if the wind comes
from the left: 128 is nowhere, and 1 and 255 are as far as possible. Blue is how: 0 for leaves that go to and fro in the wind, 128 for
clouds that drift all the time, and 255 for water. There, green is how much the waves move it, from 128 to 255, and red isn't used.
beaker-animation/src/scene/air.rs reads it.

Rules say what moves in simple pictures. In photos with trunks, boughs and houses, somebody has drawn outlines, too, and this script
keeps the finished maps. A background without a rule and without a map gets one in which nothing moves.
"""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).parent.parent
PICTURES = ROOT / "beaker-collage" / "backgrounds"
# The size of one map, and the width at which pictures are looked at.
SIZE = (160, 112)
WIDTH = 1280
SWAYS, DRIFTS, WATER = 0, 128, 255


def ramp(x, first, last):
    return np.clip((x - first) / (last - first), 0, 1).astype(np.float32)


def blurred(map, part):
    return cv2.GaussianBlur(map.astype(np.float32), (0, 0), part * map.shape[0])


def clouds(picture, x, y, end=0.8, fast=0.5):
    """Faster farther up, where clouds are nearer, and still at the horizon. Painted ones go half as fast as those in photos."""
    sides = ramp(x, 0, 0.08) * (1 - ramp(x, 0.92, 1))
    up = np.clip((end - y) / end, 0, 1) ** 0.7 * ramp(y, 0, 0.05)
    return fast * sides * up, 0 * x, DRIFTS


def grasses(picture, x, y):
    """Only the blades, and their tips go farthest. The paper between them stays still."""
    gray = np.asarray(Image.fromarray(picture).convert("L"))
    around = cv2.medianBlur(gray, 61).astype(np.float32)
    thin = np.abs(gray.astype(np.float32) - around) > 14
    blades = ramp(blurred(thin, 0.012), 0.08, 0.3)
    up = 0.1 + 0.9 * ramp(1 - y, 0.05, 0.85)
    far = 0.5 * blurred(blades * up, 0.006)
    return far, 0.35 * far, SWAYS


# Each tuft on the dunes that stands out: its left and right edge, its tips and its base, as parts of the picture, and how far it goes.
TUFTS = [
    # Against the sky
    (0.00, 0.10, 0.635, 0.690, 0.40),
    (0.17, 0.24, 0.650, 0.685, 0.40),
    (0.25, 0.33, 0.645, 0.700, 0.40),
    (0.36, 0.46, 0.638, 0.675, 0.40),
    (0.46, 0.55, 0.650, 0.685, 0.40),
    (0.55, 0.66, 0.640, 0.680, 0.40),
    (0.75, 0.80, 0.632, 0.665, 0.40),
    (0.80, 0.84, 0.645, 0.668, 0.25),
    (0.88, 0.96, 0.632, 0.680, 0.40),
    (0.96, 1.03, 0.628, 0.675, 0.40),
    # In front of other grass
    (0.13, 0.22, 0.710, 0.775, 0.25),
    (0.22, 0.31, 0.700, 0.765, 0.25),
    (0.45, 0.55, 0.700, 0.750, 0.25),
    (0.72, 0.79, 0.715, 0.775, 0.25),
    (0.92, 1.02, 0.695, 0.760, 0.25),
]


def dunes(picture, x, y):
    """Clouds, and the tips of single tufts. The ridge below them stays still, because it would look as if the sand moved with it."""
    far = np.zeros_like(x)
    for left, right, tip, base, most in TUFTS:
        # A stalk bends more and more toward its tip.
        up = ramp(base - y, 0, base - tip) ** 1.3 * ramp(y, tip - 0.025, tip - 0.005)
        aside = np.abs(2 * (x - left) / (right - left) - 1)
        far = np.maximum(far, most * up * (1 - ramp(aside, 0.5, 1)))
    far = blurred(far, 0.003)
    sun = np.hypot((x - 0.54) * picture.shape[1] / len(y), y - 0.55)
    sky, _, _ = clouds(picture, x, y, end=0.6, fast=1)
    sky *= ramp(sun, 0.05, 0.25)
    return np.where(y < 0.6, sky, far), np.where(y < 0.6, 0, 0.15 * far), np.where(y < 0.6, DRIFTS, SWAYS)


# The upper edge of the houses and trees behind the quay, from the left to the right: how far right and how far down.
ROOFS = [(0, 0.41), (0.55, 0.39), (0.57, 0.26), (0.67, 0.24), (0.76, 0.18), (0.86, 0.17), (0.89, 0.08), (0.94, 0.0)]


def quay(picture, x, y):
    """Only the clouds. Everything around the lamp on the left and the roofs stays still."""
    sky, _, _ = clouds(picture, x, y, end=0.42, fast=1)
    roofs = np.interp(x, *zip(*ROOFS)).astype(np.float32)
    aside = np.maximum(np.abs(x - 0.252) - 0.024, 0) * picture.shape[1]
    above = np.maximum(0.118 - y, 0) * picture.shape[0]
    lamp = np.hypot(aside, above) / picture.shape[0]
    return sky * ramp(lamp, 0.03, 0.2) * ramp(roofs - y, 0.03, 0.16), 0 * x, DRIFTS


def sunset(picture, x, y):
    """Only the sea. Its waves are painted, so they move less than the reflections in a pond would."""
    return 0 * x, 0.6 * ramp(y, 0.72, 0.74), np.where(y > 0.72, WATER, SWAYS)


RULES = {"clouds": clouds, "grasses": grasses, "dunes": dunes, "quay": quay, "sunset": sunset}


def map_of(name):
    still = np.full((*SIZE[::-1], 3), (128, 128, SWAYS), np.uint8)
    if name not in RULES:
        return still
    picture = Image.open(PICTURES / f"{name}.webp").convert("RGB")
    size = (WIDTH, round(WIDTH * picture.height / picture.width))
    picture = np.asarray(picture.resize(size, Image.Resampling.BOX))
    y, x = np.mgrid[0 : size[1], 0 : size[0]].astype(np.float32)
    *way, kind = RULES[name](picture, x / size[0], y / size[1])
    for k, far in enumerate(way):
        small = cv2.resize(far, SIZE, interpolation=cv2.INTER_AREA)
        still[..., k] = (128 + 127 * small).round().clip(1, 255)
    still[..., 2] = cv2.resize(0 * x + kind, SIZE, interpolation=cv2.INTER_NEAREST)
    return still


def main():
    folder = PICTURES / "wind"
    entries = json.loads((PICTURES / "backgrounds.json").read_text())
    names = [entry["name"] for entry in entries]
    for name in names:
        file = folder / f"{name}.webp"
        if name in RULES or not file.exists():
            Image.fromarray(map_of(name)).save(file, lossless=True, quality=100, method=6)
    sizes = {file.stem: file.stat().st_size for file in folder.iterdir()}
    for name in sizes.keys() - names:
        (folder / f"{name}.webp").unlink()
    print(f"wind: {len(names)} maps, {sum(sizes.values()):,} bytes")


if __name__ == "__main__":
    main()
