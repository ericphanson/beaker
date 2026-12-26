# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "opencv-python-headless", "polars", "scipy"]
# ///
"""How the limits of the verdict were chosen, on dev only: `uv run limits.py FOLDER`

An edge is sharp up to max(a·√side, b) pixels and blurred from max(c·√side, d). Three forms are fitted to
what two labellers say of heads: √side alone, pixels alone, both. The kappa that counts is
cross-validated: a photographer's heads are judged by limits fitted without them. Needs the runs that the
report needs, and writes the best limits in pixels alone to fitted.json, as the alternative to compare
with.
"""

import json
import sys
import zlib
from pathlib import Path

import numpy as np

import score
from score import kappa, pick

GROWING = (
    np.round(np.arange(0.06, 0.2, 0.01), 2),
    np.round(np.arange(0.1, 0.32, 0.02), 2),
)
LEAST = (1.0, 1.1, 1.2, 1.26, 1.35, 1.5), (1.3, 1.4, 1.5, 1.6, 1.76, 1.9)
OLD, NEW = (0.09, 1.26, 0.18, 1.76), (0.12, 1.1, 0.20, 1.3)
FORMS = {
    "√side": [(a, 0, c, 0) for a in GROWING[0] for c in GROWING[1] if a < c],
    "pixels": [(0, b, 0, d) for b in LEAST[0] for d in LEAST[1] if b < d],
    "both": [
        (a, b, c, d)
        for a in GROWING[0]
        for b in LEAST[0]
        for c in GROWING[1]
        for d in LEAST[1]
        if a <= c and b <= d
    ],
}


def main():
    crops = score.labelled_crops(Path(sys.argv[1]), ["box=middle"], "now")
    known = [np.isfinite(crops[k]) for k in ("said_1", "said_2")]
    known.append(crops["part@box=middle"] == "head")
    known.append(crops["pixels@box=middle"] >= score.regions.SMALLEST)
    heads = pick(crops, np.all(known, axis=0))
    width, side = heads["width@box=middle"], np.sqrt(heads["pixels@box=middle"])
    people = [heads["said_1"].astype(int), heads["said_2"].astype(int)]
    apart = np.abs(np.arange(3)[:, None] - np.arange(3))

    def quick(a, b):  # `kappa` from counts
        shares = np.bincount(a * 3 + b, minlength=9).reshape(3, 3) / len(a)
        by_chance = np.outer(shares.sum(1), shares.sum(0))
        return 1 - (shares * apart).sum() / max((by_chance * apart).sum(), 1e-9)

    def verdicts(limits):
        a, b, c, d = limits
        sharp, blurred = np.maximum(a * side, b), np.maximum(c * side, d)
        return np.where(width <= sharp, 0, np.where(width < blurred, 1, 2))

    def agreement(said, rows=slice(None)):
        return np.mean([quick(said[rows], p[rows]) for p in people])

    def table(said):
        both = people[0] == people[1]
        return [
            [int(np.sum(both & (people[0] == p) & (said == v))) for v in range(3)]
            for p in range(3)
        ]

    ceiling = kappa(*(p.astype(float) for p in people))
    print(f"{len(side)} heads; kappa between the labellers {ceiling:.3f}")
    print(
        "Counts: rows are what both labellers say, columns what the limits say, both in the"
    )
    print("order sharp, soft, blurred.\n")
    print("| limits | tried | kappa, cross-validated | on all heads | best | counts |")
    print("|---|---|---|---|---|---|")
    for name, tried in FORMS.items():
        said = np.stack([verdicts(limits) for limits in tried])
        found = []
        for seed in range(6):
            fold = [zlib.crc32(f"{seed}{g}".encode()) % 5 for g in heads["group"]]
            fold, made = np.array(fold), np.empty(len(side), int)
            for k in range(5):
                rest = fold != k
                best = max(range(len(tried)), key=lambda i: agreement(said[i], rest))
                made[~rest] = said[best][~rest]
            found.append(agreement(made))
        best = max(range(len(tried)), key=lambda i: agreement(said[i]))
        print(
            f"| {name} | {len(tried)} | {np.mean(found):.3f} | {agreement(said[best]):.3f} "
            f"| {' '.join(f'{x:g}' for x in tried[best])} | {table(said[best])} |"
        )
        if name == "pixels":
            limits = [float(x) for x in tried[best][1::2]]
            fitted = json.loads(score.FITTED.read_text())
            score.FITTED.write_text(
                json.dumps(fitted | {"widths": limits}, indent=1) + "\n"
            )
    for name, limits in (("those of 0.7", OLD), ("chosen", NEW)):
        said = verdicts(limits)
        text = " ".join(f"{x:g}" for x in limits)
        print(f"| {name} | | | {agreement(said):.3f} | {text} | {table(said)} |")


if __name__ == "__main__":
    main()
