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

# The longer side of a picture, and its bytes. One with much detail gets fewer pixels before its quality suffers.
SMALL = (1200, 260_000)
# Boughs on which birds sit can be as large as the whole collage.
LARGE = (1700, 400_000)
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
# leaves: outlines in which all holes are filled, because leaves can be as pale as the paper. A picture that has them, if
# only an empty list, also loses holes of other colors, except for the gaps: points between twigs. specks: erased at the
# end. reach: how far a speck of the paper may be from the rest, in pixels. pale: takes away the edge, and colors near it
# that are lighter than those farther inside by more than this.
# size: the largest side and number of bytes.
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
    "winterberry": {"crop": (0.05, 0.04, 0.95, 0.965), "pale": 15},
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
    "ardisia": {
        "size": LARGE,
        "clear": 7,
        "full": 17,
        "pale": 25,
        "reach": 1,
        "keep": [
            points(
                "3.9,6.3 35.6,6.3 46.1,22.3 65.6,27.5 66.1,44.6 92.2,66.9 94.4,98.4 85.6,98.4 76.7,78.7 52.2,69 "
                "51.1,71.8 47.8,73.2 38.9,73.9 34.4,78.7 27.8,84.3 22.2,84.3 10.6,69.7 3.9,53"
            ),
        ],
        "gaps": points("45.2,54.1"),
        "solid": [
            points(
                "24.9,18.1 25.2,21.0 25.8,23.6 26.7,26.0 27.8,27.9 29.0,29.3 30.3,29.8 31.5,28.7 30.7,26.3 "
                "29.1,23.6 27.6,21.0 26.0,18.8"
            ),
            points(
                "13.9,65.8 15.6,63.8 17.8,62.6 20,62.6 22.2,63.3 24.4,64.1 26.1,64.5 23.3,65.8 20.8,67.2 17.8,68.3 "
                "13.3,69 12.1,69"
            ),
            points(
                "51.7,61 53.6,61.8 55.6,63.1 57.7,64.4 60.1,65.7 61.9,66.6 61.9,67 60.1,66.3 58.8,65.7 56.7,64.6 "
                "54.6,63.3 53,62.2 51.8,61.4"
            ),
        ],
        "leaves": [
            points(
                "44.9,39.6 42.2,39.9 38.9,42.5 36.1,47.4 34.4,52.3 33.3,59.2 35.6,60.5 38.9,59.9 42.8,57.8 "
                "45.3,53.7 46.3,48.1 46,42.5"
            ),
            points("9.6,33.4 8.9,36.9 9.2,40.4 10.6,43.9 12.8,46.7 15.3,47.7 15.4,43.9 14.6,39.7 12.5,35.9"),
            points("22.2,49.6 18.3,49.8 14.4,51.2 11.4,54.3 9.6,58.5 9.2,62 11.7,62.4 15.6,61.3 18.9,58.9 21.1,55"),
            points(
                "40.4,39 38.3,36.6 34.4,35.5 30,36.2 26.1,38.3 22.8,41.8 20,47.4 24.4,47 30,47.4 34.4,46 37.8,43.2"
            ),
            points(
                "26.7,64.8 23.3,63.3 19.4,63.1 16.1,64.1 13.6,66.5 11.9,69.1 14.4,71.1 17.8,71.6 21.1,69.7 "
                "24.4,67.2"
            ),
            points("25.6,17.8 30,17.4 34.4,18.8 37.8,21.6 39.2,25.1 38.3,27.2 35.6,27.9 31.7,26.8 28.3,23.7"),
            points("5.4,12.4 8.3,10.1 11.7,9.8 16.1,11.1 19.4,14.3 21.9,16.7 18.3,17.8 13.3,18.5 9.4,17.4 6.9,15"),
            points(
                "21.7,18.3 20.7,23.7 20,29.3 20.4,33.4 22.2,36.9 24,38.7 26.1,36.9 27.5,33.4 27.2,29.3 25.3,24.4 "
                "23.3,20.2"
            ),
            points(
                "52.5,39.7 51.7,44.6 51.9,50.9 53.1,57.8 55,64.8 57.5,69.3 59.7,66.2 61.1,61.3 61.4,55.7 60.6,50.2 "
                "58.3,46 55.6,43.2"
            ),
            points(
                "36.1,60.8 40,60.6 44.4,61.7 47.2,63.8 49.2,66.9 50.1,71.1 47.8,71.9 44.4,71.1 41.1,67.9 38.3,64.1"
            ),
            points("32.5,61.7 31.4,66.9 31,71.1 31.7,74.6 33.2,77 34.4,73.9 35,69.7 33.9,65.5"),
            points("24.4,69.3 23.1,73.2 22.3,76.6 23.3,80.8 25.8,82.9 27.5,79.4 27.8,75.3 26.4,71.8"),
            points("20.3,57.5 23.3,57.5 25.6,59.9 27.2,63.8 23.9,63.1 21.4,60.6"),
            points("29.4,51.6 27.2,53.3 25.9,57.1 26.4,61.3 27.7,64 30,60.6 31.4,55.7 31.1,52.6"),
            points("23.1,41.1 19.4,41.5 17.3,43.9 17.1,46.7 17.8,48.1 19.4,46.7 21.4,43.9"),
            points("22.7,49.6 21.7,52.3 21.9,55.7 24.4,57.8 25.7,55 25.6,52.3"),
            points("5.1,51.6 7.2,48.8 10.6,47.9 14.2,48.2 11.9,51.2 8.3,53"),
            points("25.3,18.5 25.6,23 27.2,27.5 30.6,29.8 31.9,27.9 31.7,26.8 27.8,23.7"),
            points("45.9,28.4 45.8,31.4 46.9,34.8 49.4,37.3 52.3,38.5 52.2,34.8 50.6,30.7 48.3,28.6"),
            points("53.8,39.4 54.2,41.8 56.1,44.6 58.6,48.1 58.8,44.6 57.2,41.1 55.6,39.6"),
            points("22.9,16.2 24.4,14.3 27.2,13.7 30,15 31.6,17.1 27.8,17.1"),
            points("42.8,58.2 46.1,59.6 48.9,62.7 50.6,66.9 50.9,68.8 50,69.7 48.3,64.8 44.4,61.3"),
            points("24.7,68.6 27.2,66.5 30.6,66.3 30.3,68.6 27.8,70.2"),
        ],
        "specks": [
            points("52.47,60.52 52.78,60.52 53.25,61.17 53.04,61.30 52.52,60.85"),
            points("61.51,59.09 61.82,59.09 61.82,60.39 61.51,60.39"),
            points(
                "44.47,54.92 44.78,53.87 44.99,53.48 45.20,53.48 45.30,54.00 45.51,55.05 45.77,55.89 45.92,56.28 "
                "45.25,55.76"
            ),
            points(
                "46.86,59.87 47.33,60.06 47.79,60.45 48.26,60.58 48.78,60.39 48.78,61.11 48.26,61.11 48.00,60.85 "
                "47.53,60.45 46.96,60.19"
            ),
            points(
                "25.20,71.01 25.46,70.94 25.72,71.33 26.03,72.12 26.18,72.70 26.08,73.16 25.92,73.09 25.51,72.31 "
                "25.25,71.60"
            ),
        ],
    },
    "alder": {
        "size": LARGE,
        "clear": 6,
        "full": 15,
        "pale": 25,
        "reach": 1,
        "keep": [
            points(
                "5.8,20.6 46.1,11.1 66.9,6.1 93.5,6.1 93.5,57.8 79.2,57.8 56.9,73.3 33.8,77.8 26.5,93.1 21.9,91.9 "
                "27.7,70 13.1,69.4"
            ),
        ],
        "leaves": [],
        "erase": [
            points("23.8,10 30.8,10 30.8,17.2 23.8,17.2"),
        ],
    },
    "nutmeg": {
        "size": LARGE,
        "clear": 8,
        "full": 18,
        "pale": 25,
        "reach": 1,
        "keep": [
            points(
                "0.5,1.7 62.2,1.7 62.6,10.5 68.6,14 75.1,25 78.4,36.1 78.4,45.4 76.5,51.2 78.8,55.9 80.7,58.8 "
                "80.9,45.4 91.4,45.4 90.9,58.2 93.2,68.1 97.9,76.2 98.8,93.7 96.5,93.7 92.1,89.3 89.3,86.3 "
                "86.2,83.2 85.4,81.2 85.3,79.6 83,76.7 80.7,72.2 74.2,70.7 69.6,69.8 68.6,75.1 64.9,82.1 58,86.8 "
                "46.4,87.3 39.9,86 40.4,81.5 41.8,75.4 40.7,77.8 40.3,79.9 39.4,81.5 38.1,83.3 36.7,85.1 34.9,86.9 "
                "34,87.7 32.1,88.9 30.6,89.6 29,90 27.8,90.6 24.6,91.5 19.7,90.5 20.4,87.3 21.8,85.6 17.9,84.4 "
                "17.9,77.4 16.8,81.2 13.9,80.9 9.3,81.4 6,80.9 2.3,67.5 2.8,58.2 0.5,44.2"
            ),
        ],
        "solid": [
            points(
                "22.8,19.9 28.6,18.2 38.9,30.8 36.8,30.6 31.9,30.5 30,30.2 28.1,29.4 26.1,28.5 24.2,26.9 22.8,25.5 "
                "21.9,24.3 20.4,22.1 19.4,19.9"
            ),
            points("28.6,18.2 35.5,18.1 36.9,20.7 37.7,23 38.4,25.7 38.7,27.8 39,30.5"),
            points(
                "25.2,50.8 25,52.8 24.8,53.7 24.1,55.7 23.3,57.2 22.9,59.1 22.5,61.1 22.4,63.2 22.5,65.4 22.7,66.6 "
                "23.6,69 24.1,70.5 25,72.3 26.2,74.1 27.4,75.9 28.4,76.9 29.2,77.6 30,77.2 30.6,75.9 31.1,74.4 "
                "31.5,72.3 31.6,69.6 31.7,66.6 31.6,63.6 31.5,61.7 31,59.7 30.4,58.2 29.9,57.2 28.9,55.9 28,54.7 "
                "27.3,54.2 26,53.2 25.6,52"
            ),
            points(
                "45.7,34.3 48.6,32.1 49.6,32 51.3,32.2 53.9,32.8 56.1,33.5 59,34.8 60.9,35.4 62,35.8 63.8,39.7 "
                "66,43.2 69.4,47.1 65.3,44.6 61.4,42 58,39.9 53.9,38.2 51.3,37.3 48.4,35.8"
            ),
            points(
                "5.9,43.8 8.3,42.8 10.2,42.4 13.6,41.7 15.5,41.4 19.1,41.4 20.8,42 22,42.9 23,43.8 24.2,44.6 "
                "25.3,45.2 23.7,45.5 20.3,46 17,46.2 12.1,45.9 8.7,45.1"
            ),
            points("25.2,45.5 24.1,46.6 22.3,48.5 21,49.7 19.4,50.5 19.4,46.1 23.7,45.6"),
            points(
                "32,66.7 33.9,64.9 35.8,63.9 37.7,62.9 39.7,62.6 41.6,62.5 43,62.6 44.5,63.1 45.9,63.7 47.4,64.7 "
                "48.8,66 49.9,66.9 44.5,67.3 38.7,67.8 35.8,68.3 32.2,69"
            ),
            points(
                "32.2,69 38.7,67.8 49.3,67.5 48.1,68.7 47.2,69.7 46.3,71 45.2,72.2 43.5,73.2 42.1,74.2 40.6,74.6 "
                "37.7,74.8 34.8,74.2 32.9,73.4 31.7,72.6"
            ),
            points(
                "34.8,78.1 39.7,76.6 41.2,75.4 40.3,77.5 39.9,79.5 39.1,81.1 37.9,82.9 36.5,84.6 34.8,86.4 "
                "33.9,87.3 31.9,88.5 30.5,89.1 29,89.6 28.1,89.6 28.1,86"
            ),
            points("34.8,44.8 40.6,44.8 41.1,53.9 37.7,56.9 34.4,53.9"),
            points(
                "43.5,6 46.7,6 47,8.4 47.5,10.2 47.8,12.3 48.2,13.8 48.5,16.9 48.1,18 47.4,17.2 46.7,16.1 46.1,15.2 "
                "45.5,14 45,13.1 44.5,11.4 43.8,10.2 43.1,8.4"
            ),
        ],
        "leaves": [],
        "specks": [
            points("68.46,65.24 68.75,65.36 69.18,65.48 69.62,65.79 69.09,65.91 68.70,65.97 68.41,65.85"),
        ],
    },
    "log": {
        "size": LARGE,
        "pale": 10,
        "keep": NOTHING,
        "solid": [
            points(
                "11.22,62.12 11.56,60.71 12.11,59.57 12.89,58.83 14.56,58.57 15.83,57.83 17.11,57.56 18.06,56.69 "
                "18.33,55.35 18.56,54.47 19.17,54.07 20.28,54 20.78,54.34 21.11,55.01 21.78,55.41 22.22,55.75 "
                "22.78,55.55 23.5,55.48 23.61,55.01 24.17,54.74 24.89,54.81 25.56,55.14 26,55.01 26.22,54.47 "
                "26.78,53.87 27.5,53.67 28.06,54.21 28.78,54.54 29.44,54.47 30,53.67 30.39,52.73 31.11,51.99 "
                "31.67,51.52 32.11,51.25 32.11,52.19 32.5,51.99 32.78,51.45 33.17,51.32 33.33,51.79 33.11,53 "
                "32.89,54.34 33.11,55.68 33.5,56.69 34,57.02 34.56,56.75 35.56,56.55 36.56,56.55 37.78,56.89 "
                "38.89,56.96 40.11,57.43 41.39,57.83 42.5,58.23 43.89,59.04 44.89,59.84 45.56,60.71 46.56,61.58 "
                "47.5,62.19 48.89,62.12 50,61.92 51.11,61.38 51.94,60.44 52.78,59.71 54,59.04 54.44,58.57 "
                "54.67,57.36 55,56.49 55.56,55.88 56.67,55.35 57.61,55.01 58.22,55.01 58.78,54.47 59.11,53.67 "
                "59.72,52.86 60.67,52.46 61.67,52.19 62.67,52.13 63.11,52.39 63.61,51.79 64.17,50.85 64.89,50.05 "
                "65.67,49.71 66.39,49.71 66.83,50.18 67.5,50.45 68.44,50.31 69.17,49.78 70.11,49.44 71.67,49.04 "
                "72.22,49.38 72.89,50.18 73.17,50.65 73,51.52 72.5,52.19 71.67,52.66 71,53.2 70.67,53.87 "
                "70.78,54.68 70.11,55.41 69.17,55.88 68.06,56.22 67.33,56.69 67.17,57.29 68.61,57.22 69.72,57.36 "
                "70.67,57.83 71.67,58.36 72.78,58.63 73.61,58.36 74.72,58.03 75.56,57.96 76.94,58.23 78.06,58.63 "
                "79.17,59.04 80,59.84 81.11,60.58 82.22,61.18 82.89,61.38 83.33,62.05 84.72,62.66 86.11,62.99 "
                "87.78,62.86 89.17,63.06 90,63.73 91.39,64.2 92.5,64.4 93.33,64.81 94.44,65.48 95.22,66.21 "
                "95.11,67.09 94.56,67.89 93.78,68.43 92.22,68.96 91.39,69.5 90.56,69.77 89.56,69.9 88.61,69.5 "
                "87.5,69.5 86.67,69.9 85.56,70.04 84.44,70.57 82.78,71.11 81.22,71.25 80,71.92 77.78,72.32 "
                "76.11,72.18 73.89,72.65 71.67,73.12 70.11,73.73 68.89,73.53 67.78,74.33 66.67,75 65.83,75 "
                "64.44,74.6 63.33,75.54 62.22,76.21 60.83,75.94 58.89,76.88 56.67,77.42 55,77.01 52.78,77.15 "
                "51.39,77.95 50,77.42 48.33,77.15 47.22,77.08 46.67,77.82 45.56,77.95 44.72,79.16 43.89,79.56 "
                "43.06,80.1 41.39,80.23 40.11,79.7 40.44,78.49 40.83,77.15 40.44,75.81 41.39,74.8 40.56,74.33 "
                "38.89,73.79 36.67,73.32 34.44,73.53 32.78,73.79 31.11,74.6 29.44,75.2 27.61,75.34 27.22,75.27 "
                "26.39,76.14 26,77.82 25.83,80.5 25.89,82.85 25.28,83.32 23.33,83.45 21.94,83.32 20.83,83.12 "
                "20.67,81.51 20.28,79.16 19.89,77.15 19.72,75.94 18.89,75.74 18.44,74.13 18.33,72.45 18.78,71.45 "
                "19.17,70.78 18.61,70.71 17.78,70.84 16.67,71.11 15.56,71.38 14.56,71.58 14.39,70.78 14.72,70.1 "
                "14.33,69.43 13.61,69.64 12.89,69.97 11.67,69.84 10.39,69.7 10,69.43 10.39,68.76 10.61,67.89 "
                "11.39,66.95 11.83,66.08 12.33,65.21 13.33,64.54 14.33,64.13 14,63.4 14.56,62.73 14.33,62.05 "
                "14.17,61.45 13.33,61.18 12.5,61.38"
            ),
        ],
    },
    "stump": {
        "size": LARGE,
        "pale": 10,
        "keep": [
            points(
                "16.6,52 17.5,51.6 43.6,51.6 43.6,56 43.4,60 43.4,64 43.9,66.5 44.1,69 44.35,72 44.3,76.3 44.6,76.9 "
                "44.7,79 44.4,79.6 44.4,83 44.1,83.4 44,85 43,86 42,86.5 40,87.2 38,87.8 36.5,88.2 34.8,88.8 "
                "33.5,89.05 31.5,89.15 29.5,88.9 28,88.6 27,88.2 26,87.9 24,87.6 22,87.2 20.5,86.9 19.3,86.5 "
                "18.2,86.1 17.95,85 17.85,83 17.5,81.5 17.1,80.3 16.6,79 16.5,76 15.9,75 13.4,72.3 13.4,70 14.3,67.5 "
                "15.5,66 15.9,62 16.4,60 16.5,55"
            ),
        ],
        "solid": [
            points(
                "17.6,53.2 20,52.6 30,52.3 42.5,52.2 42.8,56 42.8,64 43.4,67 43.6,72 43.6,85 42,85.9 38,87.4 34,88.5 "
                "31,88.7 28,88.1 25,87.4 20.5,86.5 18.6,85.8 18.3,80 17.6,76 17.5,70 17.3,60 17.4,55"
            ),
        ],
    },
    "rock": {
        "size": LARGE,
        "pale": 10,
        "closed": 6,
        "leaves": [
            points(
                "14,64 22,70 50,70 60,74 78,77 84,77 86,68 88,62 84,44 76,35 70,28 52,25 46,26 42,30 36,35 32,46 "
                "30,52 20,54 14,56"
            ),
            points("26.5,51.5 28.5,49.5 31,51 31.5,57 26,57"),
        ],
        "keep": [
            points(
                "12,60 12.7,66 13,69 13.8,70.6 15.5,71.2 18,71.3 19.5,71.8 20.5,73.4 21.3,74.1 22.2,73.4 23.5,72.7 "
                "25,72.1 28.5,72.2 29,73.3 30.5,73.7 31.5,73.9 33,73.3 34.5,74.6 35.8,75.1 37,74.4 38,73.5 40,73.6 "
                "42,73.9 44.5,73.8 45.5,73 47,72.5 49.5,72.1 51,71.8 52.5,72 53.3,73 53.7,75 55,76 57,75.6 59,75 "
                "60,76.2 61,77.2 62.8,76.8 64.3,75.8 66,75.5 68.5,76 70.8,75.8 71.2,76.6 74,76.4 75.5,77 76.8,78 "
                "78,79.3 78.7,80.8 79.8,81 80.8,80 82.5,79 84.5,78.3 85.8,77 86.3,74.5 86.7,71 87.3,68 88,65.5 "
                "89,63.5 90.5,62 92,50 85,36 75,30 72,26 50,22 44,24 34,33 30,48 20,50 12.5,53"
            ),
        ],
    },
    "apple": {
        "size": LARGE,
        "pale": 10,
        "leaves": [],
        "crop": (0.505, 0.135, 0.845, 0.577),
        "solid": [
            rounded(points(
                "71,26.3 74,25.5 77,25.4 80,25.9 83,27 86,28.8 88,30.8 88.8,33 88.6,35.5 87.3,37.7 85,39.5 82,40.9 "
                "79,41.3 76,41 73,39.9 70.5,38 68,36 66,33.8 65.5,31.5 66,29.5 67.5,27.8 69.5,26.8"
            )),
            rounded(points(
                "72,21.5 75,20.3 80,19.3 82.5,18 84.3,15.9 87,15.7 90,16.5 93,18.5 95,20.7 95.7,22.5 94.8,24.5 "
                "93,26.5 90,27.9 88,28.2 86.5,27.6 84,26.6 81,25.8 78.5,25.1 76,24.9 75.5,24 74,24 73,24 71.6,23"
            )),
            rounded(points(
                "47.3,31 49.5,29.8 52,29.2 55,29 57.5,28.3 61,27.6 64,27 68,26.6 67,28 65.5,29.6 63,30.6 60.5,32 "
                "58.5,33.6 57,34.6 54,34.8 51,34.2 48.5,32.8"
            )),
            rounded(points(
                "43.5,58 45,57 47.5,56.3 50,57.5 53,58.8 56,59.3 59,59.9 59.9,61 59.6,62.4 58.5,63.7 58.5,64.9 "
                "57.5,66 55,67.6 52,68.5 48.5,69 45,68.8 41.5,68 39.5,67 38,65.5 37,64 37.2,62 38.5,60.5 41,59.4"
            )),
            rounded(points(
                "37.2,66 39.3,68.5 40,71 41,73 41.3,75.5 42.3,77.5 42.8,79.5 43.5,82 45,83 45.5,84.5 45.7,86 46.9,87 "
                "47.3,88 47.8,89.5 49.5,91 50.8,92.8 51.3,95 50.3,96.5 49.5,98.8 48.5,98.5 47.3,96.8 46,95 44.8,93 "
                "43,92 42.8,91 42.5,89 41.3,87.5 41,86 40,84.5 37.5,83 36.8,82 37.3,81.2 38.5,81.3 38,79 37.3,77.8 "
                "34,77.7 30.5,77.4 30.3,76 32,75.6 35.5,75.7 36.3,75 36.3,73.5 35.5,72.5 35.5,70.5 34.7,69 34.8,67"
            )),
            rounded(points(
                "37,49.5 39,48.6 39.9,49.5 42.5,50.7 40.8,52 40.2,54 40,56 38.7,57.5 37.5,59.5 36,60 34.9,58.5 "
                "37,56.5 37,53 37.2,51"
            )),
        ],
        "erase": [
            points("0,80 30,80 38,93 41,100 0,100"),
            points("31,39.5 39.5,41 39.5,47.5 37.5,48.3 33,48.2 29.8,46"),
        ],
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


def with_leaves(opacity, difference, leaves, gaps):
    """Leaves can be as pale as the paper. This fills what their outlines enclose, and holes that have another color than
    the paper. The others are gaps between twigs."""
    clear = opacity < 0.5
    labels, count = ndimage.label(clear)
    # The edge of a hole is a mixture.
    core = ndimage.binary_erosion(clear, iterations=2)
    index = range(1, count + 1)
    sizes = np.append(0, ndimage.sum(core, labels, index))
    parts = np.moveaxis(difference, 2, 0)
    sums = [np.append(0, ndimage.sum(part * core, labels, index)) for part in parts]
    is_part = (sizes < 12) | (np.linalg.norm(sums, axis=0) / np.maximum(sizes, 1) > 3)
    height, width = opacity.shape
    gaps = [labels[round(y * height), round(x * width)] for x, y in gaps]
    gaps = [0, labels[0, 0], *gaps]
    is_part[gaps] = False
    found = is_part[labels]
    for leaf in leaves:
        near = cv2.dilate(inside(opacity.shape, [leaf]), disc(9)) > 0.5
        holes, _ = ndimage.label(near & clear)
        edge = near & ~ndimage.binary_erosion(near)
        found |= near & clear & ~np.isin(holes, holes[edge]) & ~np.isin(labels, gaps)
    found |= ndimage.binary_dilation(found, iterations=2) & (opacity > 0.3)
    return np.where(found, 1, opacity)


def without_specks(opacity, reach):
    """Specks of the paper are farther than `reach` pixels from the rest."""
    seen = opacity > 0.35
    labels, count = ndimage.label(ndimage.binary_dilation(seen, iterations=reach))
    sizes = np.append(0, ndimage.sum(seen, labels, range(1, count + 1)))
    return opacity * (sizes > 0.0006 * opacity.size)[labels]


def without_rim(colors, opacity, pale):
    """Without the outermost pixels, in which the paper shines through. Near them, colors that are lighter than those farther
    inside by more than `pale` are replaced."""
    depth = cv2.distanceTransform((opacity > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
    opacity = opacity * np.clip(depth - 1, 0, 1)
    deep = (depth > 6).astype(np.float32)
    weight = blurred(deep, 4)
    other = blurred(colors * deep[..., None], 4)
    other /= np.maximum(weight, 1e-3)[..., None]
    part = np.clip((colors.min(axis=2) - other.min(axis=2) - pale) / 40, 0, 1)
    part *= np.clip(1 - depth / 8, 0, 1) * (weight > 0.02)
    return colors + (other - colors) * part[..., None], opacity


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
    if "leaves" in how:
        opacity = with_leaves(opacity, difference, how["leaves"], how.get("gaps", []))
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
    opacity = without_specks(opacity, how.get("reach", 6))
    opacity *= 1 - inside(shape, how.get("specks", []))
    colors = pixels - (1 - opacity[..., None]) * ground
    colors /= np.maximum(opacity, 0.12)[..., None]
    white = np.median(ground.reshape(-1, 3), axis=0)
    colors *= 1 + how.get("whiter", 0) * (246 / white - 1)
    colors = np.clip(colors * how.get("brighter", 1), 0, 255)
    if "pale" in how:
        colors, opacity = without_rim(colors, opacity, how["pale"])
        opacity = without_specks(opacity, 1)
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


def small_enough(picture, side, most):
    for scale in SCALES:
        scaled = smaller(picture, side * scale)
        for quality in QUALITIES:
            data = webp(scaled, quality)
            if len(data) <= most:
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
        size = SMALL
        if isinstance(how, list):
            picture = joined([(cut(picture, part), part["at"]) for part in how])
        else:
            size = how.get("size", SMALL)
            picture = cut(picture, how)
        data, told = small_enough(picture, *size)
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
