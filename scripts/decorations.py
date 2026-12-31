# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "opencv-python-headless", "pillow", "scipy"]
# ///
"""Cuts the decorations of a collage out of old paintings and prints, into beaker-collage/decorations. Run it with
`just decorations FOLDER`.

decorations.json lists them with their sources. Most are painted on plain paper: what differs from the color of the paper
around it is kept, and the paper is taken out of the colors at the edges. CUTS has what else each one needs. FOLDER keeps
the scans, and those that are not in it are downloaded.
"""

import argparse
import io
import json
import math
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

SIDE = 1200
# The bytes of one picture. One with much detail gets fewer pixels before its quality suffers.
MOST = 260_000
QUALITIES = range(86, 66, -4)
SCALES = [1, 0.88, 0.76, 0.66]
# The previews are squares in rows of five.
PREVIEW = 120
ACROSS = 5
AGENT = {"User-Agent": "beaker-tools/0.1"}
Image.MAX_IMAGE_PIXELS = None


def points(text, left=0, top=0, width=100, height=100):
    """Corners in percent of the crop, or of a part of it."""
    pairs = (pair.split(",") for pair in text.split())
    return [
        ((left + width * float(x) / 100) / 100, (top + height * float(y) / 100) / 100)
        for x, y in pairs
    ]


def rounded(corners):
    for _ in range(2):
        pairs = zip(corners, corners[1:] + corners[:1])
        corners = [
            tuple(t * p + (1 - t) * q for p, q in zip(a, b))
            for a, b in pairs
            for t in (0.75, 0.25)
        ]
    return corners


def circle(x, y, radius, ratio):
    turns = [k / 60 * math.pi for k in range(120)]
    return [(x + radius * math.cos(t), y + radius * ratio * math.sin(t)) for t in turns]


NOTHING = [points("0,0 0,0.1 0.1,0")]
# The crop of the shells, which lie on one sheet of paper.
SHELLS = {"crop": (0.05, 0.5, 0.9, 0.95), "keep": NOTHING}

# crop: left, top, right and bottom, as fractions of the scan. The others are corners in percent of the crop.
# keep: nothing outside. erase: nothing inside, such as signatures. solid: all inside, such as pale petals.
# mended: thin things in front that are painted over. behind: samples of the colors behind it, if these are several.
# yellow: only yellow things inside.
# fade: the lowest part of the height, in which the picture gets transparent.
# clear, full: how different from the paper a color must be to be seen, and to be opaque. closed: the widest gap between
# dark lines that is filled, in pixels. shade: how much a shadow on the paper counts. whiter: how much of the color of
# the paper is taken out everywhere. brighter: a factor.
CUTS = {
    "lilies": {
        "crop": (0.16, 0.69, 0.56, 0.93),
        "keep": NOTHING,
        "brighter": 1.3,
        "solid": [
            points(
                "11,42 13,38 18,35 25,32.5 33,31 42,31.2 50,32 57,34.5 62,38 66,43 66.8,48 65,51 60,53.5 52,54.5 "
                "48.5,55.5 53,59 58,64 62,68 62.5,71 59,74 53,77 46,78.5 40,78 33,74 26,69 20,64 15,56 12,49",
                width=50,
            ),
            points(
                "7,70 8,66 13,62 20,57.5 27,54.8 34,54.7 41,57 45.5,60.5 46.5,64 45,68 41,71 36,72.5 35,74.5 "
                "36.5,77.5 40,79.5 41.8,81.5 40.5,84.5 36,88 30,90 24,89.8 18,87 12,81 8,75",
                left=32.5,
                width=67.5,
            ),
            points(
                "51.5,70 53,66 58,60 70,58.5 78,57.5 85,58.5 90,60 92.5,64 93,67 91,71 86,75.5 80,80 77,84.5 "
                "73,90 68,94 61,95.5 57,93 54.8,89 56,86 60,83.5 59.8,79.5 57,77.5 53,74.5",
                left=32.5,
                width=67.5,
            ),
        ],
        "yellow": [
            points("4,3 40,3 40,50 33,60 8,60 4,50", left=32.5, width=67.5),
            points("46,20 80,20 80,78 50,78 46,60", left=32.5, width=67.5),
        ],
    },
    "reeds": {
        "crop": (0.02, 0.17, 0.36, 0.6),
        "fade": 0.1,
        "behind": [
            points("48,2 98,2 98,38 93,38 82,28 80,12 60,14"),
            points("94,45 98,45 95,60 92.5,65"),
            points("40,14 60,18 50,22"),
        ],
        "clear": 7,
        "full": 17,
        "keep": [
            points(
                "8.2,3 6.6,38 8.5,64 11,77 15,83 21,85.3 28,86.5 35,86 42,87.3 50,88 57,87.6 64,86.6 70,85 78,83.3 "
                "84,80.5 90,74 96,60 95,38 80,30 80,12 48,3"
            )
        ],
    },
    "marigold": {
        "crop": (0.05, 0.05, 0.95, 0.985),
        "closed": 6,
        "fade": 0.05,
        "erase": [points("80,90 100,90 100,100 80,100")],
    },
    "grass": {
        "clear": 9,
        "full": 22,
        "keep": [points("1.4,20 1.4,88 98.5,88 98.5,30 98,1.5 20,1.5")],
        "fade": 0.17,
        "solid": [points("63.5,58 66,56 70,57.5 74,60 76,66 74,74 70,78 66,72 63.5,65")],
    },
    "phlox": {
        "crop": (0.14, 0.38, 0.92, 0.95),
        "whiter": 0.6,
        "erase": [
            points(
                "20,26 22,10 33,0 62,0 62,3 53,8 50,15 42,23.5 41,28 38,29 36.3,29.5 35,29.5 35.5,24.5 30.5,23.5 "
                "27,27.5 23.5,29.5"
            ),
            points("0,93 100,93 100,100 0,100"),
        ],
        "mended": [
            points("35.3,28.5 36.5,28.5 39.2,39.5 38,40"),
            points("39.3,27 40.3,27 44.6,36 43.2,36.4"),
            points("36,40.5 41.8,42.5 41.5,44 39,41.5 35,41.8 34,42.5"),
            points("40.5,37.5 44,35.8 48,37.5 47.5,38.5 44,37 41,38.8"),
        ],
    },
    "mushrooms": {"closed": 8, "shade": 0.7},
    "campion": {"erase": [points("0,80 100,80 100,100 0,100")]},
    "poppies": {"fade": 0.05, "erase": [points("0,91 13.5,91 13.5,100 0,100")]},
    "thistle": {"erase": [points("0,85 38,85 38,100 0,100")]},
    "cactus": {"closed": 2, "shade": 0.7},
    "fern": {
        "crop": (0.23, 0.12, 0.66, 0.93),
        "clear": 14,
        "full": 26,
        "keep": [
            points(
                "66,0.5 76,1 72,8 70,18 82,24 84,32 88,40 92,50 98,62 98,74 82,85 52,86 54,97 46,97 45,85 26,82 "
                "10,68 3,55 3,33 14,24 26,18 44,12"
            )
        ],
    },
    "pine": {
        "crop": (0.093, 0.09, 0.625, 0.84),
        "whiter": 0.7,
        "clear": 7,
        # Without the branches of the tree beside it.
        "keep": [
            points("0,0 100,0 100,40")
            + points(
                "62,0 58,5 60,13 52,16 45,21 32,25 36,27 52,24 66,25 66,28 58,31 64,35 66,38 63,42 52,46 44,50 "
                "55,52 56,56 50,58 42,60 50,65 60,69 58,72 46,74 38,77 50,81 50,86 44,91 30,92",
                left=67.1,
                top=44,
                width=47,
                height=45.3,
            )
            + points("58.8,86 59.5,93 60.5,98 46.5,98 47.2,93 47.2,87 0,88")
        ],
        "solid": [points("48,79 57,79 58.5,90 60,98 47,98 47.7,90")],
    },
    "shells": [
        {
            **SHELLS,
            "at": (60, 0),
            "solid": [
                rounded(
                    points(
                        "6.3,45 7,35 9.6,25.4 14,17.4 19,14.6 24.4,16.8 28.6,23 31.6,32 33.4,43 33.8,55 32.4,67 "
                        "29.2,74.3 24,78 18.6,77.6 14.6,74 12,68 9,62.3 7,55"
                    )
                )
            ],
        },
        {
            **SHELLS,
            "at": (260, 531),
            "turn": 4,
            "solid": [
                rounded(
                    points(
                        "35,68 36.5,64 39.5,62 41,53 44,50.5 47,51 49.5,54 54,55 56,58 60,59.5 62,61.5 66,62 "
                        "69,65 73,67 78,70 84,74.5 84,76 78,78 70,79 60,80 50,81 44,81 40,79 36.5,75"
                    )
                )
            ],
        },
        {
            **SHELLS,
            "at": (960, 170),
            "turn": -28,
            "solid": [
                rounded(
                    points(
                        "78.3,18.3 82.5,20.2 87.8,25.5 89.6,33 89.3,42 87,51 84.8,57 82,62.4 80,61.2 78,57.5 "
                        "76.8,50 75.2,42 75.6,32 76.8,24"
                    )
                )
            ],
        },
    ],
    "larch": {},
    "jessamine": {"erase": [points("0,85 40,85 40,100 0,100")]},
    "winterberry": {"crop": (0.05, 0.04, 0.95, 0.965)},
    "maple": {
        "shade": 0.6,
        "erase": [
            points(
                "60.5,43.5 66,39.4 68,36 83,36 84,42 79,49.5 72,50.3 66,48.6 61.5,46",
                left=50,
                top=30,
                width=50,
                height=30,
            )
        ],
    },
    "kite": {
        "crop": (0.02, 0.02, 0.33, 0.21),
        "behind": [
            points("8,10 45,8 35,30 20,45 8,20"),
            points("12,66 30,66 48,64 42,80 15,82"),
            points("80,62 95,40 98,60 88,66"),
            points("60,78 76,66 84,98 40,98 58,84"),
        ],
        "clear": 11,
        "full": 20,
        "whiter": 0.25,
        "keep": [
            points(
                "2.6,29 8,28 14,50 24,57 35,47 62,7 68,6 95,26 95,33 78,57 92.8,98 90.5,98 73.5,62 66,78 40,96 "
                "2.6,96 2.6,78 14,80 30,85 45,82 58,71 45,64 30,66 14,62 2.6,45"
            )
        ],
        "solid": [
            points(
                "66.5,10.8 79,20.5 91.3,29.8 84,43 75,56.3 66.5,68 62,67.2 55,64.2 48,59.2 42,54 39.5,49.3 "
                "45,41.5 53,30.5 60,20.8"
            ),
            points(
                "42,54 36,59.6 30,62.2 25,62.7 20,61.2 16,57.8 12,54.4 8.3,49.5 5.4,44 3.6,38.5 3.8,35.5 5,33.5 "
                "6,35 9,43 12.5,51 16,57 20,59.6 24,60.3 29,59.3 34,55.8 39.3,50.2"
            ),
            points(
                "64.7,69.6 61.6,75 56.6,81.7 50.7,87.6 44.8,90.7 38,92.7 30,93.6 22,92.7 14,91.1 7,88.7 4,86.7 "
                "3.2,83 4.7,81 9,83.4 14,86.3 20,88.3 30,89 38,88.3 45,86.3 52,82.3 57,77.3 62,69.3"
            ),
        ],
    },
    "balloon": {
        "clear": 8,
        "full": 20,
        "whiter": 0.5,
        "keep": [
            points(
                "40,4 50,4 60,12 75,17 88,30 92,45 88,60 72,72 77,78 74,84 62,90 60,96 30,96 22,90 22,84 30,80 "
                "20,73 5,60 1,47 1,38 8,24 22,16 34,11"
            )
        ],
        "solid": [
            rounded(
                points(
                    "36,13.5 24,19 12.5,26.5 7,33 4.2,40 4.2,48 7,56 12,63.5 21,70 31.5,76 34,83 32.2,89.5 "
                    "36,92.8 45,93.6 54,92.8 57.8,89.5 57.8,85 58.5,78 67,71.5 78,63.5 83.5,56 86.5,47 85.5,38 "
                    "81.5,30 75.5,23 66,18 56,15 52,13 40,13"
                )
            ),
            points("42,8.5 48,8.5 48,13 42,13"),
        ],
    },
    "moon": {
        "crop": (0.14, 0.13, 0.48, 0.82),
        "keep": NOTHING,
        "solid": [circle(0.489, 0.499, 0.4374, 0.9982)],
        "brighter": 1.1,
    },
}


def scan(entry, folder):
    file = folder / entry["name"]
    if not file.exists():
        request = urllib.request.Request(entry["scan"], headers=AGENT)
        with urllib.request.urlopen(request, timeout=120) as answer:
            file.write_bytes(answer.read())
        time.sleep(1)
    return Image.open(file).convert("RGB")


def lab(pixels):
    return cv2.cvtColor(pixels.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def rgb(colors):
    return cv2.cvtColor(colors.astype(np.float32), cv2.COLOR_LAB2RGB) * 255


def inside(shape, areas):
    mask = np.zeros(shape, np.uint8)
    for area in areas:
        corners = np.round(np.array(area) * [shape[1], shape[0]]).astype(np.int32)
        cv2.fillPoly(mask, [corners], 255, cv2.LINE_AA)
    return mask.astype(np.float32) / 255


def blurred(pixels, sigma):
    return cv2.GaussianBlur(pixels, (0, 0), sigma)


def paper(pixels):
    """The color of the paper at each point, from the pixels around it that look like paper."""
    height, width = pixels.shape[:2]
    small = max(1, max(height, width) // 500)
    small = cv2.resize(
        pixels, (width // small, height // small), interpolation=cv2.INTER_AREA
    )
    colors = lab(small)
    bright = colors[colors[..., 0] > np.percentile(colors[..., 0], 60)]
    found = np.broadcast_to(np.median(bright, axis=0), colors.shape)
    for most in (18, 9, 9):
        is_paper = np.linalg.norm(colors - found, axis=2) < most
        is_paper = is_paper.astype(np.float32)
        total, weight = (
            np.zeros_like(small),
            np.zeros(is_paper.shape, np.float32),
        )
        # Coarser where there is no paper near.
        for sigma in (4, 14, 60, 200):
            count = blurred(is_paper, sigma)
            mean = blurred(small * is_paper[..., None], sigma)
            mean /= np.maximum(count, 1e-4)[..., None]
            share = np.clip(4 * count, 0, 1) * (1 - weight)
            total += mean * share[..., None]
            weight += share
        mean = total / np.maximum(weight, 1e-4)[..., None]
        found = lab(mean)
    return cv2.resize(mean, (width, height), interpolation=cv2.INTER_CUBIC)


def nearest(pixels, areas):
    """The nearest of the colors in these areas, and how far away it is."""
    colors = lab(pixels)
    samples = colors[inside(colors.shape[:2], areas) > 0.5]
    samples = samples[:: max(1, len(samples) // 20000)]
    cv2.setRNGSeed(1)
    how = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, 0.1)
    _, _, centers = cv2.kmeans(samples, 10, None, how, 3, cv2.KMEANS_PP_CENTERS)
    distances = np.stack([np.linalg.norm(colors - c, axis=2) for c in centers])
    best = distances.min(axis=0)
    behind = rgb(centers[None])[0][distances.argmin(axis=0)].astype(np.float32)
    is_sure = (best < 9).astype(np.float32)
    behind = blurred(behind * is_sure[..., None], 25)
    return behind / np.maximum(blurred(is_sure, 25), 1e-3)[..., None], best


def disc(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)


def filled(opacity, radius):
    """Also covers the narrow gaps between dark lines, and small holes."""
    closed = cv2.morphologyEx(
        (opacity > 0.5).astype(np.uint8), cv2.MORPH_CLOSE, disc(radius)
    )
    holes = ndimage.binary_fill_holes(closed) & (closed == 0)
    labels, count = ndimage.label(holes)
    sizes = np.append(0, ndimage.sum(holes, labels, range(1, count + 1)))
    is_small = sizes < 0.004 * opacity.size
    is_small[0] = False
    core = cv2.erode(closed, disc(radius)).astype(np.float32)
    opacity = np.maximum(opacity, blurred(core, 0.8))
    return np.where(is_small[labels], 1, opacity)


def cut(picture, how):
    left, top, right, bottom = how.get("crop", (0, 0, 1, 1))
    sides = [picture.width, picture.height] * 2
    box = [round(part * side) for part, side in zip((left, top, right, bottom), sides)]
    pixels = np.asarray(picture.crop(box)).astype(np.float32)
    shape = pixels.shape[:2]
    if mended := how.get("mended"):
        mask = (inside(shape, mended) > 0.3).astype(np.uint8)
        pixels = cv2.inpaint(pixels.astype(np.uint8), mask, 7, cv2.INPAINT_TELEA)
        pixels = pixels.astype(np.float32)
    if behind := how.get("behind"):
        ground, distance = nearest(pixels, behind)
    else:
        ground = paper(pixels)
        difference = lab(pixels) - lab(ground)
        difference[..., 0] *= how.get("shade", 1)
        distance = np.linalg.norm(difference, axis=2)
    clear, full = how.get("clear", 5), how.get("full", 16)
    part = np.clip((blurred(distance, 0.7) - clear) / (full - clear), 0, 1)
    opacity = part * part * (3 - 2 * part)
    if keep := how.get("keep"):
        opacity *= inside(shape, keep)
    opacity *= 1 - inside(shape, how.get("erase", []))
    opacity = np.maximum(opacity, inside(shape, how.get("solid", [])))
    if yellow := how.get("yellow"):
        petals = np.clip((blurred(lab(pixels)[..., 2], 0.7) - 26) / 10, 0, 1)
        petals *= inside(shape, yellow)
        whole = cv2.morphologyEx(
            (petals > 0.5).astype(np.uint8), cv2.MORPH_CLOSE, disc(3)
        )
        whole = ndimage.binary_erosion(ndimage.binary_fill_holes(whole))
        opacity = np.maximum(opacity, np.maximum(petals, whole))
    if closed := how.get("closed"):
        opacity = filled(opacity, closed)
    # Specks of the paper are far from the rest.
    seen = opacity > 0.35
    labels, count = ndimage.label(ndimage.binary_dilation(seen, iterations=6))
    sizes = np.append(0, ndimage.sum(seen, labels, range(1, count + 1)))
    opacity = opacity * (sizes > 0.0006 * opacity.size)[labels]
    colors = pixels - (1 - opacity[..., None]) * ground
    colors /= np.maximum(opacity, 0.12)[..., None]
    white = np.median(ground.reshape(-1, 3), axis=0)
    colors *= 1 + how.get("whiter", 0) * (246 / white - 1)
    colors = np.clip(colors * how.get("brighter", 1), 0, 255)
    result = np.dstack([colors, 255 * opacity]).round().astype(np.uint8)
    result = Image.fromarray(result, "RGBA")
    if turn := how.get("turn"):
        result = result.rotate(turn, Image.Resampling.BICUBIC, expand=True)
    result = trimmed(result)
    return faded(result, how["fade"]) if "fade" in how else result


def faded(picture, part):
    """Less and less can be seen of the lowest part, which is higher at the sides."""
    width, height = picture.size
    x, y = np.meshgrid(np.linspace(-1, 1, width), np.linspace(1, 0, height))
    rest = np.clip((y - 1.3 * part * x**6) / part, 0, 1)
    pixels = np.asarray(picture).astype(float)
    pixels[..., 3] *= rest * rest * (3 - 2 * rest)
    return trimmed(Image.fromarray(pixels.round().astype(np.uint8), "RGBA"))


def trimmed(picture):
    return picture.crop(
        picture.getchannel("A").point(lambda a: 255 * (a > 25)).getbbox()
    )


def joined(pieces):
    """One picture of several things. Each is `at` a position in pixels."""
    canvas = Image.new("RGBA", (2000, 1200))
    for piece, at in pieces:
        canvas.alpha_composite(piece, at)
    return trimmed(canvas)


def smaller(picture, side):
    """Like `thumbnail`, but transparent pixels have no color that others could get."""
    picture = picture.convert("RGBa")
    picture.thumbnail((round(side), round(side)), Image.Resampling.LANCZOS)
    return picture.convert("RGBA")


def webp(picture, quality, of_edges=90):
    file = io.BytesIO()
    picture.save(file, "WEBP", quality=quality, method=6, alpha_quality=of_edges)
    return file.getvalue()


def small_enough(picture):
    for scale in SCALES:
        scaled = smaller(picture, SIDE * scale)
        for quality in QUALITIES:
            data = webp(scaled, quality)
            if len(data) <= MOST:
                return data, f"{scaled.size}, quality {quality}"
    raise ValueError("this picture has too much detail")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scans", type=Path)
    parser.add_argument("--to", type=Path, default=Path("beaker-collage/decorations"))
    args = parser.parse_args()
    args.scans.mkdir(parents=True, exist_ok=True)
    entries = json.loads((args.to / "decorations.json").read_text())
    down = -(-len(entries) // ACROSS)
    previews = Image.new("RGBA", (ACROSS * PREVIEW, down * PREVIEW))
    for number, entry in enumerate(entries):
        picture = scan(entry, args.scans)
        how = CUTS[entry["name"]]
        if isinstance(how, list):
            picture = joined([(cut(picture, part), part["at"]) for part in how])
        else:
            picture = cut(picture, how)
        data, told = small_enough(picture)
        (args.to / f"{entry['name']}.webp").write_bytes(data)
        print(f"{entry['name']}: {told}, {len(data)} bytes")
        small = smaller(picture, PREVIEW - 8)
        row, column = divmod(number, ACROSS)
        at = [
            k * PREVIEW + (PREVIEW - side) // 2
            for k, side in zip((column, row), small.size)
        ]
        previews.alpha_composite(small, tuple(at))
    data = webp(previews, 60, 75)
    (args.to / "previews.webp").write_bytes(data)
    print(f"previews: {len(data)} bytes")


if __name__ == "__main__":
    main()
