# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "opencv-python-headless", "pillow"]
# ///
"""Makes beaker-collage/backgrounds/wind.webp, which says what moves in the backgrounds of scenes. Run it with `just wind`, also after
the list of backgrounds has changed.

The file has a small map for each background, in the order of backgrounds.json, one below the other. Each pixel is a part of the whole
picture. Red and green are where this part goes, to the right and down, if the wind comes from the left: 128 is nowhere, and 1 and 255
are as far as possible. Blue is how: 0 for leaves that go to and fro in the wind, and 128 for clouds that drift all the time.
beaker-animation/src/scene/air.rs reads it. Backgrounds without a function here stay still.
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
SWAYS, DRIFTS = 0, 128


def ramp(x, first, last):
    return np.clip((x - first) / (last - first), 0, 1).astype(np.float32)


def blurred(map, part):
    return cv2.GaussianBlur(map.astype(np.float32), (0, 0), part * map.shape[0])


def clouds(gray, x, y):
    """Faster farther up, where clouds are nearer, and still at the horizon."""
    sides = ramp(x, 0, 0.08) * (1 - ramp(x, 0.92, 1))
    up = np.clip((0.8 - y) / 0.8, 0, 1) ** 0.7 * ramp(y, 0, 0.05)
    return sides * up, 0 * x, DRIFTS


def grasses(gray, x, y):
    """Only the blades, and their tips go farthest. The paper between them stays still."""
    around = cv2.medianBlur(gray, 61).astype(np.float32)
    thin = np.abs(gray.astype(np.float32) - around) > 14
    blades = ramp(blurred(thin, 0.012), 0.08, 0.3)
    up = 0.1 + 0.9 * ramp(1 - y, 0.05, 0.85)
    far = 0.5 * blurred(blades * up, 0.006)
    return far, 0.35 * far, SWAYS


def map_of(name):
    still = np.full((*SIZE[::-1], 3), (128, 128, SWAYS), np.uint8)
    moves = {"clouds": clouds, "grasses": grasses}.get(name)
    if moves is None:
        return still
    picture = Image.open(PICTURES / f"{name}.webp").convert("RGB")
    size = (WIDTH, round(WIDTH * picture.height / picture.width))
    gray = np.asarray(picture.resize(size, Image.Resampling.BOX).convert("L"))
    y, x = np.mgrid[0 : size[1], 0 : size[0]].astype(np.float32)
    *way, kind = moves(gray, x / size[0], y / size[1])
    for k, far in enumerate(way):
        small = cv2.resize(far, SIZE, interpolation=cv2.INTER_AREA)
        still[..., k] = (128 + 127 * small).round().clip(1, 255)
    still[..., 2] = kind
    return still


def main():
    entries = json.loads((PICTURES / "backgrounds.json").read_text())
    maps = np.concatenate([map_of(entry["name"]) for entry in entries])
    file = PICTURES / "wind.webp"
    Image.fromarray(maps).save(file, "WEBP", lossless=True, quality=100, method=6)
    print(f"{file.relative_to(ROOT)}: {len(entries)} maps, {file.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
