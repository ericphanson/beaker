#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.10.8", "numpy>=2"]
# ///
"""Plot the trainings of the small detector from the logs in results/, in the style of ../../../tools/plots.py.

models/detector/training/plots.py [--png DIR]       makes models/detector/training/small-detector-training.svg
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(
    0, str(HERE.parents[2] / "tools")
)  # before this directory, which has a plots.py too
import plots  # noqa: E402
from plots import AQUA, BLUE, GRAY, ORANGE, figure, label, plot, running_median  # noqa: E402

LOSSES = {
    "vfl": ("Loss for the scores", (3.85, 5.1)),
    "giou": ("Loss for the overlap of the boxes", (2.05, 2.75)),
    "fgl": ("Loss for the edges of the boxes", (40, 46.5)),
}
# Of the present detector: birds found at its own threshold, and on average over eight rates of false positives.
PRESENT = 88.6
LEVELS = {
    "val2": ("second validation set", BLUE, 97.19),
    "dev": ("evaluation photos", ORANGE, 88.84),
    "flocks": ("flocks", AQUA, 85.19),
}
DAMAGE, RESTART = 7.12, 6.8  # million samples


def rows(name: str) -> list[dict]:
    lines = (HERE / "results" / f"{name}.jsonl").read_text().splitlines()
    return [row for row in map(json.loads, lines) if "args" not in row]


def curve(axes, name: str, loss: str, start: float, color: str) -> None:
    said = [row for row in rows(name) if loss in row]
    seen = np.array([row["photos"] for row in said]) / 1e6 + start
    values = np.array([row[loss] for row in said])
    axes.plot(seen, values, color=color, alpha=0.3, linewidth=0.8)
    axes.plot(seen, running_median(values, 9), color=color)


@plot("detector/training")
def small_detector_training():
    """The losses of all four trainings, and the birds found on the validation photos."""
    fig, grid = figure(4, 2, height=11, sharex="col", width_ratios=(1, 2))
    for (loss, (title, limits)), (left, right) in zip(
        LOSSES.items(), grid, strict=False
    ):
        curve(left, "first-1", loss, 0, BLUE)
        curve(left, "first-2", loss, 0.6, BLUE)
        curve(right, "second-long", loss, 0, BLUE)
        curve(right, "second-end", loss, RESTART, ORANGE)
        left.set_title(title)
        for axes in (left, right):
            axes.set_ylim(*limits)
        right.tick_params(labelleft=False)
    left, right = grid[3]
    left.set_title("Birds found (%)")
    right.set_title("Birds found (%), average over eight thresholds")
    for name, start in (("first-1", 0), ("first-2", 0.6)):
        said = [r for r in rows(name) if "dev" in r]
        x = [r["photos"] / 1e6 + start for r in said]
        left.plot(x, [r["dev"]["all"] for r in said], "o-", color=BLUE, markersize=4)
    left.axhline(PRESENT, color=GRAY, linewidth=1, linestyle=(0, (2, 2)))
    label(left, 0.65, PRESENT, "present detector", dx=0, dy=8, color=GRAY, ha="left")
    left.set_ylim(77, 90)
    for key, (name, color, present) in LEVELS.items():
        for run, start in (("second-long-dev", 0), ("second-end-dev", RESTART)):
            said = rows(run)
            x = [r["photos"] / 1e6 + start for r in said]
            y = [r["levels"][key] for r in said]
            style = {} if start == 0 else {"markerfacecolor": "white"}
            right.plot(x, y, "o-", color=color, markersize=4, **style)
        right.axhline(present, color=color, linewidth=1, linestyle=(0, (2, 2)))
        at = {"val2": 94.6, "dev": 89.6, "flocks": 83.9}[key]
        label(right, 1.0, at, name, dx=0, color=color, ha="left")
    right.set_ylim(80.5, 99)
    label(right, 8.55, 91.8, "dashed: present detector", dx=0, color=GRAY, ha="right")
    for axes in grid[:, 0]:
        axes.axvline(0.6, color=GRAY, linewidth=1, linestyle=(0, (5, 4)))
        axes.set_xlim(0, 2.15)
    for axes in grid[:, 1]:
        axes.axvline(DAMAGE, color=GRAY, linewidth=1, linestyle=(0, (5, 4)))
        axes.set_xlim(0, 8.6)
    top = LOSSES["vfl"][1][1]
    for axes, x, text in (
        (grid[0, 0], 0.62, "first attempt; at the\nline, more photos"),
        (grid[0, 1], 0.1, "second attempt"),
    ):
        label(axes, x, top, text, dx=2, dy=-2, color=GRAY, va="top", ha="left")
    what = "at the line, scores overflow in 16 bits\nand this loss rises to 6.8"
    label(grid[0, 1], DAMAGE, 4.65, what, dx=-6, color=GRAY)
    label(grid[1, 1], RESTART, 2.36, "new end, from the\nintact weights", dx=-6, color=ORANGE)  # fmt: skip
    fig.supxlabel("Samples (millions)", color=GRAY, fontsize=12)
    return fig


if __name__ == "__main__":
    plots.main()
