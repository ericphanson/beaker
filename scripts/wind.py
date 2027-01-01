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


def dunes(picture, x, y):
    """The grass on the dunes, whose tips go farthest, in front of clouds. The sand and the sun stay still."""
    color = cv2.cvtColor(picture, cv2.COLOR_RGB2HSV)[..., 1] / 255.0
    warm = picture[..., 0].astype(np.float32) - picture[..., 2]
    dark = ramp(-picture.mean(axis=2), -95, -60)
    grass = np.maximum(ramp(blurred(color, 0.004), 0.3, 0.45) * ramp(warm, 20, 45), dark) * ramp(y, 0.6, 0.62)
    # How much grass is below each place: the tufts are about a tenth of the picture high.
    tuft = 0.09 * len(y)
    below = np.zeros_like(x)
    for row in reversed(range(len(y) - 1)):
        below[row] = grass[row + 1] * (below[row + 1] + 1)
    far = ramp(below, 0, tuft) * ramp(blurred(grass, 0.006), 0.2, 0.6)
    # Single stalks are higher than the rest, and the sky beside them goes with them.
    stalks = np.ones((round(0.025 * len(y)), 1), np.uint8)
    far = 0.6 * blurred(cv2.dilate(far, stalks, anchor=(0, 0)), 0.008)
    sun = np.hypot((x - 0.54) * picture.shape[1] / len(y), y - 0.55)
    sky, _, _ = clouds(picture, x, y, end=0.6, fast=1)
    sky *= ramp(sun, 0.05, 0.25)
    return np.where(y < 0.6, sky, far), np.where(y < 0.6, 0, 0.15 * far), np.where(y < 0.6, DRIFTS, SWAYS)


def sunset(picture, x, y):
    """Only the sea. Its waves are painted, so they move less than the reflections in a pond would."""
    return 0 * x, 0.6 * ramp(y, 0.72, 0.74), np.where(y > 0.72, WATER, SWAYS)


RULES = {"clouds": clouds, "grasses": grasses, "dunes": dunes, "sunset": sunset}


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
