# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "opencv-python-headless"]
# ///
"""Whether two runs gave the same masks, such as one on a CPU and one on a GPU.

uv run models/cutout/evaluation/same.py DATA/runs/ONE/dev DATA/runs/OTHER/dev
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np


def main():
    one, other = (
        {
            row["id"]: row
            for row in map(json.loads, (Path(folder) / "cutouts.jsonl").open())
        }
        for folder in sys.argv[1:3]
    )
    both = sorted(set(one) & set(other))
    birds = sum(one[name].get("birds") != other[name].get("birds") for name in both)
    shown = sum(("bounds" in one[name]) != ("bounds" in other[name]) for name in both)
    print(
        f"{len(both)} photos in both; other number of birds in {birds}, only one shows something in {shown}"
    )
    largest, flipped, pixels, compared = [], 0, 0, 0
    for name in both:
        paths = [Path(folder) / "masks" / f"{name}.png" for folder in sys.argv[1:3]]
        if not all(path.exists() for path in paths):
            continue
        a, b = (
            cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).astype(int) for path in paths
        )
        largest.append(int(np.abs(a - b).max()))
        flipped += int(((a >= 128) != (b >= 128)).sum())
        pixels += a.size
        compared += 1
    print(
        f"{compared} masks compared; {sum(d == 0 for d in largest)} are the same; largest difference "
        f"{max(largest, default=0)} of 255, median of the largest {np.median(largest):.0f}; "
        f"{flipped} of {pixels} pixels on the other side of one half"
    )


if __name__ == "__main__":
    main()
