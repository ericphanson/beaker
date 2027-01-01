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


def oval(x, y, long, wide, turn, ratio):
    """Its middle, half of its length and width in percent of the width, and how far it leans to the right in degrees."""
    along = math.radians(turn)
    corners = []
    for k in range(24):
        t = math.radians(15 * k)
        up, right = long * math.cos(t), wide * math.sin(t)
        across = right * math.cos(along) + up * math.sin(along)
        down = right * math.sin(along) - up * math.cos(along)
        corners.append(((x + across) / 100, (y + down * ratio) / 100))
    return corners


NOTHING = [points("0,0 0,0.1 0.1,0")]
# The crop of the shells, which lie on one sheet of paper.
SHELLS = {"crop": (0.05, 0.5, 0.9, 0.95), "keep": NOTHING}

# crop: left, top, right and bottom, as fractions of the scan. The others are corners in percent of the crop.
# keep: nothing outside. erase: nothing inside, such as signatures. solid: all inside, such as pale petals.
# mended: thin things in front that are painted over. gray: what loses its color, such as stains. behind: samples of the colors behind it, if these are several.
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
    "willow": {
        "keep": [
            points(
                "14,7 22,7 30,14 40,13 40,25 43,25 44,18 52,13 60,8 72,6 80,8 91,9 91,12.5 80,14 73,19.5 62,22 60,28 "
                "59,33 56,36 54,41 52,45 60,44.5 59.5,50 53,54 51,58 49,64 51,67 50,73 57,68 62.5,68 62.5,72 56,77 "
                "54,80 57,86 60,89 66,89 66,95 62,99.2 47,99.2 45,92 42,84 33,82 33,77 37,75 36,68 36,60 38,59 30,55 "
                "30,47.5 33,47 29,42 30,35 28,31 18,28 18,21.5 17,20 15,14"
            )
        ],
        # An orange stain.
        "gray": [
            points(
                "51,32.9 52,32.2 53.6,32.2 55,33 56.3,34.2 55.2,34.9 54.2,35.3 54.2,38 52.7,37.8 52.6,35.6 51.6,35.2 50.9,34.6"
            ),
            points("49.2,33.6 50.3,32.9 50.9,33.2 50.8,34.8 50.2,35.8 49.3,35.6"),
        ],
        "erase": [points("54.4,35.1 55.3,34.9 56.3,34.3 58.5,34 58.5,39.5 53.6,39.5 54.3,37.5")],
        # The fur of the catkins is as gray as the paper.
        "solid": [
            oval(x, y, 0.9 * long, 0.88 * wide, turn, 2092 / 3000)
            for x, y, long, wide, turn in [
                (19.8, 13.7, 7.6, 3.2, -19), (25.6, 15, 4.2, 1.9, -17), (33.3, 19.7, 7.4, 3.6, 29), (24.4, 26, 7.2, 3.3, -39),
                (36.8, 29.3, 6, 3.3, 39), (34.3, 37.5, 7.9, 3.4, -4), (44.8, 39.5, 3, 2, 0), (40.5, 44, 4.5, 2.7, -27),
                (44.7, 43.6, 5.6, 2.5, -32), (33, 49.9, 3.8, 2.5, -25), (35.5, 54, 5.6, 3.3, -33), (42, 55.5, 5.6, 2.6, -25),
                (49.2, 24, 5.8, 2.7, -17), (55, 20.3, 5, 2.5, -17), (58.3, 16.5, 3.9, 2.4, -8), (65, 12.5, 4.7, 2.6, 16),
                (66.5, 17.2, 4.2, 2.3, 90), (71.3, 10.8, 4.8, 2.5, 18), (76.3, 12, 4.6, 2.4, 32), (54.8, 31.8, 4.8, 2.3, 23),
                (49.3, 36.3, 5.6, 1.9, -8), (52.7, 36.4, 5.6, 1.9, 10), (54.3, 49.2, 6, 2.7, 33), (40, 63.5, 4.5, 2.6, -35),
                (44, 66.6, 5.6, 3, -30), (40, 69.5, 6, 2.9, -19), (47, 71.2, 5.4, 2.3, 16), (56.3, 72.7, 6.9, 3.1, 43),
                (40.7, 77.2, 3, 2, -30), (38.6, 80.7, 5.4, 2.5, -52), (47.8, 80, 4.5, 2.2, -20), (61, 94.5, 6.9, 3.2, 24)
            ]
        ],
    },
    "iris": {
        "clear": 4,
        "full": 11,
        "closed": 3,
        "erase": [points("0,88 20,88 20,100 0,100")],
        # The petals are as pale as the paper.
        "solid": [
            rounded(points(petal))
            for petal in [
                "18,38.8 20,36.8 25,36 29,37 32,39.5 34.5,43 36,46.5 38,50 41,54 43,56.5 40,57 37,55.5 35,52 34,49 "
                "33.5,46.5 31,43 28,41 24,40.8 20,40.7",
                "13.8,49.2 16,48.5 18,46.5 21,45.7 26,46.2 29,48.5 31.5,51.5 34,54.5 32,54.3 28.5,51.8 26,50.3 22,49.8 "
                "18,49.8",
                "9.8,53.5 11.5,51 13.5,50.9 14.3,52.5 14.8,55 17,55.8 21,56.5 25,57 25,58.3 20,58.7 15,58 11.5,56.3",
                "19.5,61.6 21,61.5 22.5,62 24,60.5 25.2,60 24.8,62.5 23,63.7 20.8,63.5",
                "25,57 26.5,54.5 24,55 22.3,54 25,52.2 29,51.9 33,53 36.5,55 37.5,58 37.8,63 39,67 40.8,69 38,69.2 "
                "35.5,67.8 33.7,66 33,68 30,71 27.5,74 26,76.9 24.5,76.5 22.5,73.5 22.3,71.3 24,69 28,67.5 29.5,66.3 "
                "27.5,65 25.5,62.5 24.3,59.5",
                "35.3,44.7 37.5,42 39.5,40 40.5,38 39.5,36 37.3,34.8 37.5,33.8 39.5,34 41.3,36 42,38.5 41.5,41 39.5,43.5 "
                "39,45.5 39.5,49 41.5,53 43.5,56.5 41,56 38,52 36,48",
                "50.5,15.8 46,17 43,18.8 42,20.5 42.7,23 45,25 46,25 46.7,22.5 48,20.5 50.2,19.5 50,25 52,28 54.3,28 "
                "55,25 54.5,20 52.7,14.5 51.3,14.5",
                "66,22 67.3,17 68.5,10.5 70.3,7.9 72,7.8 73.6,9.5 73.3,12.5 71.2,15.3 69,18 67,21.5",
                "67,23 70,19 74,16 77,15 79,15.2 80,13 81.8,11.9 82.8,12.5 82.2,14.5 80,17 79,18.5 76,20 73,21 69,22.5",
                "74,20.5 79,17.5 84,14.5 88,14 92.3,15.2 90,15.8 86.5,18 83,20 79,20.8",
                "73.5,25 77,25.8 81,27 82.2,29.5 82,32.5 80,35 76,36.2 72,36 74,33 74,29",
                "68.5,24.3 73,24.5 74,26 71.5,28.5 69,30.5 67,30.2 66.7,29 69,27.5",
            ]
        ],
    },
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
    if gray := how.get("gray"):
        part = blurred(inside(shape, gray), 3)[..., None]
        light = pixels.mean(axis=2, keepdims=True) * [0.98, 1, 1.03]
        pixels = (pixels * (1 - part) + light * part).astype(np.float32)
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
