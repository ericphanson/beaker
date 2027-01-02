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

Rules say what moves. In photos with many trunks, boughs and houses, somebody has drawn outlines instead, and this script keeps the
finished maps. A background without a rule and without a map gets one in which nothing moves.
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


def tufts(x, y, all, lean=1.3):
    """Each of them is its left and right edge, its tips and its base, as parts of the picture, and how far its tips go. What is
    between them stays still: if all of the grass moved, it would look as if the ground went to and fro with it."""
    far = np.zeros_like(x)
    for left, right, tip, base, most in all:
        # A stalk bends more and more toward its tip.
        up = ramp(base - y, 0, base - tip) ** lean * ramp(y, tip - 0.025, tip - 0.005)
        aside = np.abs(2 * (x - left) / (right - left) - 1)
        far = np.maximum(far, most * up * (1 - ramp(aside, 0.5, 1)))
    return blurred(far, 0.003)


def inside(x, y, *shapes):
    """Where these outlines are. Their corners are parts of the picture."""
    found = np.zeros(x.shape, np.uint8)
    for shape in shapes:
        cv2.fillPoly(
            found, [np.round(np.float32(shape) * x.shape[::-1]).astype(np.int32)], 1
        )
    return found > 0


def away_from(still, first, last):
    """0 near these places, and 1 if they are farther away than `last`, in heights of the picture."""
    return ramp(
        cv2.distanceTransform((~still).astype(np.uint8), cv2.DIST_L2, 5) / len(still),
        first,
        last,
    )


def box(left, top, right, bottom):
    return [(left, top), (right, top), (right, bottom), (left, bottom)]


def both(x, sky, drift, far, down=0.15):
    """Clouds that drift in the sky, and plants that go as far as this to the side everywhere else, and this part of it down."""
    return (
        np.where(sky, drift, far),
        np.where(sky, 0, down * far),
        np.where(sky, DRIFTS, SWAYS),
    )


def dunes(picture, x, y):
    """Clouds, and the tips of single tufts."""
    against_the_sky = [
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
    ]
    against_grass = [
        (0.13, 0.22, 0.710, 0.775, 0.25),
        (0.22, 0.31, 0.700, 0.765, 0.25),
        (0.45, 0.55, 0.700, 0.750, 0.25),
        (0.72, 0.79, 0.715, 0.775, 0.25),
        (0.92, 1.02, 0.695, 0.760, 0.25),
    ]
    far = tufts(x, y, against_the_sky + against_grass)
    sun = np.hypot((x - 0.54) * picture.shape[1] / len(y), y - 0.55)
    drift = clouds(picture, x, y, end=0.6, fast=1)[0] * ramp(sun, 0.05, 0.25)
    return both(x, y < 0.6, drift, far)


def marsh(picture, x, y):
    """The sea, the trees on the island, and the tips of single tufts of the rushes."""
    against_water = [
        (0.13, 0.21, 0.570, 0.615, 0.45),
        (0.28, 0.36, 0.570, 0.615, 0.45),
        (0.42, 0.48, 0.575, 0.615, 0.40),
        (0.64, 0.72, 0.568, 0.610, 0.45),
        (0.79, 0.86, 0.575, 0.610, 0.40),
    ]
    against_rushes = [
        (0.05, 0.11, 0.605, 0.655, 0.30),
        (0.44, 0.50, 0.605, 0.650, 0.30),
        (0.57, 0.62, 0.590, 0.630, 0.30),
        (0.63, 0.67, 0.595, 0.630, 0.30),
        (0.84, 0.88, 0.595, 0.630, 0.30),
    ]
    in_front = [
        (0.10, 0.16, 0.790, 0.865, 0.50),
        (0.27, 0.33, 0.785, 0.860, 0.50),
        (0.39, 0.45, 0.795, 0.860, 0.50),
        (0.60, 0.66, 0.785, 0.855, 0.50),
        (0.71, 0.77, 0.785, 0.855, 0.50),
        (0.84, 0.91, 0.795, 0.860, 0.50),
    ]
    palms = [(0.05, 0.125, 0.285, 0.44, 0.30), (-0.03, 0.05, 0.350, 0.44, 0.20)]
    far = tufts(x, y, against_water + against_rushes + in_front + palms)
    red, _, blue = np.moveaxis(
        cv2.GaussianBlur(picture, (0, 0), 4).astype(np.float32), 2, 0
    )
    wet = (blue - red > 45) & (y > 0.363) & (y < 0.61)
    wet &= ~inside(
        x,
        y,
        [
            (0, 0.3),
            (0.13, 0.36),
            (0.25, 0.41),
            (0.33, 0.475),
            (0.50, 0.488),
            (0.33, 0.5),
            (0, 0.5),
        ],
    )
    waves = 0.6 * ramp(y, 0.366, 0.38) * away_from(~wet & (y > 0.363), 0.005, 0.02)
    return (
        np.where(wet, 0, far),
        np.where(wet, waves, 0.15 * far),
        np.where(wet, WATER, SWAYS),
    )


def farm(picture, x, y):
    """The tips of the tall grass. The straw in front lies on the ground, so it stays still, and the bush is too close to the roof."""
    grass = [
        (0.18, 0.25, 0.590, 0.650, 0.40),
        (0.32, 0.38, 0.590, 0.650, 0.40),
        (0.46, 0.53, 0.570, 0.655, 0.55),
        (0.55, 0.61, 0.570, 0.660, 0.55),
        (0.66, 0.73, 0.555, 0.660, 0.60),
        (0.76, 0.82, 0.570, 0.665, 0.55),
        (0.84, 0.91, 0.565, 0.665, 0.60),
        (0.94, 1.02, 0.570, 0.665, 0.55),
    ]
    far_away = [
        (0.57, 0.64, 0.510, 0.560, 0.30),
        (0.70, 0.76, 0.515, 0.560, 0.30),
        (0.82, 0.89, 0.505, 0.555, 0.30),
    ]
    far = tufts(x, y, grass + far_away)
    return far, 0.15 * far, SWAYS


def stubble(picture, x, y):
    """The same as `farm`, of which it shows the left two thirds of the lower half."""
    left, top, right, bottom = 0, 0.3505, 0.6895, 1
    far, _, kind = farm(picture, left + x * (right - left), top + y * (bottom - top))
    # A part of a smaller picture is smaller.
    far = far / (right - left)
    return far, 0.15 * far, kind


def harbor(picture, x, y):
    """Only the water. The posts, the ropes, the boats and the beams that float on it stay still, and the haze has no clouds."""
    still = inside(
        x,
        y,
        box(-0.01, 0.89, 0.075, 1.01),
        box(0.035, 0.60, 0.085, 1.01),
        box(0.195, 0.60, 0.245, 1.01),
        box(0.338, 0.70, 0.370, 1.01),
        box(0.540, 0.55, 0.610, 1.01),
        box(0.603, 0.64, 0.660, 1.01),
        box(0.783, 0.64, 0.838, 1.01),
        # The beams
        [
            (-0.01, 0.840),
            (0.53, 0.848),
            (0.71, 0.858),
            (0.735, 0.875),
            (0.72, 0.890),
            (-0.01, 0.880),
        ],
        box(0.895, 0.860, 1.01, 0.900),
        # The boats
        [
            (0.07, 1.01),
            (0.20, 0.935),
            (0.25, 0.885),
            (0.262, 0.820),
            (0.295, 0.820),
            (0.315, 0.91),
            (0.285, 1.01),
        ],
        [(0.87, 1.01), (0.97, 0.945), (1.01, 0.92), (1.01, 1.01)],
    )
    thin = inside(
        x,
        y,
        # The posts far away
        box(0.38, 0.68, 0.47, 0.729),
        box(0.65, 0.68, 0.675, 0.729),
        box(0.83, 0.68, 0.87, 0.736),
        # The ropes
        [
            (0, 0.790),
            (0.56, 0.772),
            (0.79, 0.760),
            (0.79, 0.775),
            (0.56, 0.784),
            (0, 0.802),
        ],
        [
            (0.61, 0.772),
            (0.68, 0.782),
            (1.01, 0.816),
            (1.01, 0.830),
            (0.68, 0.802),
            (0.61, 0.784),
        ],
    )
    # Around what is large, one cell of the mesh has to stay still as well. What is thin moves by less than a pixel.
    waves = (
        0.6
        * ramp(y, 0.722, 0.735)
        * away_from(still, 0.006, 0.016)
        * (0.3 + 0.7 * away_from(thin, 0, 0.02))
    )
    return 0 * x, waves, np.where(y > 0.715, WATER, SWAYS)


def ice(picture, x, y):
    """The clouds, and the plumes of the reeds. The ice and the shore stay still."""
    reeds = [
        (0.590, 0.635, 0.385, 0.455, 0.35),
        (0.660, 0.690, 0.370, 0.440, 0.50),
        (0.680, 0.715, 0.345, 0.430, 0.55),
        (0.710, 0.732, 0.300, 0.420, 0.75),
        (0.727, 0.752, 0.290, 0.400, 0.70),
        (0.745, 0.778, 0.280, 0.420, 0.85),
        (0.778, 0.803, 0.245, 0.400, 0.85),
        (0.798, 0.825, 0.270, 0.400, 0.65),
        (0.830, 0.866, 0.235, 0.400, 0.85),
        (0.862, 0.890, 0.240, 0.400, 0.70),
        (0.892, 0.930, 0.235, 0.400, 0.85),
        (0.935, 0.965, 0.155, 0.380, 0.75),
        (0.960, 1.020, 0.110, 0.380, 0.85),
    ]
    far = tufts(x, y, reeds)
    dark = inside(
        x,
        y,
        [
            (0.45, 0.47),
            (0.58, 0.43),
            (0.61, 0.37),
            (0.66, 0.36),
            (0.71, 0.29),
            (0.78, 0.24),
            (0.90, 0.17),
            (0.95, 0.12),
            (1, 0.09),
            (1, 1),
            (0.45, 1),
        ],
    )
    drift = clouds(picture, x, y, end=0.43, fast=1)[0] * away_from(dark, 0.01, 0.2)
    return both(x, ~dark & (y < 0.45), drift, far)


def desert(picture, x, y):
    """The clouds, down to the mountains, and the tips of some bushes. The sand, the branch and everything far away stay still."""
    bushes = [
        (0.120, 0.160, 0.610, 0.740, 0.65),
        (0.060, 0.115, 0.690, 0.760, 0.35),
        (0.160, 0.200, 0.715, 0.780, 0.50),
        (0.203, 0.245, 0.715, 0.800, 0.50),
        (0.270, 0.300, 0.710, 0.820, 0.65),
        (0.500, 0.550, 0.690, 0.750, 0.40),
        (0.575, 0.645, 0.680, 0.750, 0.40),
        (0.640, 0.680, 0.705, 0.780, 0.50),
        (0.845, 0.895, 0.670, 0.720, 0.30),
        (0.900, 0.960, 0.665, 0.720, 0.30),
    ]
    ridge = np.interp(
        x,
        [0, 0.15, 0.30, 0.45, 0.60, 0.75, 1],
        [0.60, 0.60, 0.565, 0.530, 0.505, 0.465, 0.450],
    ).astype(np.float32)
    drift = clouds(picture, x, y, end=ridge - 0.02, fast=1)[0]
    # Behind the bushes are the edges of the sand, which would rise and sink with them.
    return both(x, y < ridge, drift, tufts(x, y, bushes), down=0)


def benches(picture, x, y):
    """The leaves of two young trees. The twigs of the others are in front of houses, which would bend with them."""
    young = [(0.05, 0.15, 0.220, 0.385, 0.35), (0.635, 0.73, 0.195, 0.385, 0.35)]
    far = tufts(x, y, young)
    return far, 0.15 * far, SWAYS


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


RULES = {
    "clouds": clouds,
    "grasses": grasses,
    "dunes": dunes,
    "quay": quay,
    "sunset": sunset,
    "marsh": marsh,
    "benches": benches,
    "farm": farm,
    "stubble": stubble,
    "harbor": harbor,
    "ice": ice,
    "desert": desert,
}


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
            Image.fromarray(map_of(name)).save(
                file, lossless=True, quality=100, method=6
            )
    sizes = {file.stem: file.stat().st_size for file in folder.iterdir()}
    for name in sizes.keys() - names:
        (folder / f"{name}.webp").unlink()
    print(f"wind: {len(names)} maps, {sum(sizes.values()):,} bytes")


if __name__ == "__main__":
    main()
