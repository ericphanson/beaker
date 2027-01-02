#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.10.8", "numpy>=2"]
# ///
"""Plot the training of the head for joints from the logs in ../results/, in the style of ../../../../tools/plots.py.

models/detector/training/joints/plots.py joints-training [--png DIR]       makes models/detector/training/joints/joints-training.svg
models/detector/training/joints/plots.py joints-second-training           makes models/detector/training/joints/joints-second-training.svg
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(
    0, str(HERE.parents[3] / "tools")
)  # before this directory, which has a plots.py too
import plots  # noqa: E402
from plots import AQUA, BLUE, GRAY, ORANGE, dot, figure, label, plot  # noqa: E402

VIEWS = {"whole": BLUE, "close": AQUA}


def rows(name: str) -> list[dict]:
    lines = (HERE.parent / "results" / f"{name}.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def by_epoch(losses, errors, name: str) -> None:
    """The losses and the errors on dev of three seeds."""
    for seed in range(3):
        _, *said = rows(f"{name}-{seed}")  # the first line has the options
        epochs = [row["epoch"] for row in said]
        losses.plot(epochs, [row["loss"] for row in said], color=ORANGE, linewidth=1)
        losses.plot(epochs, [row["dev"] for row in said], color=BLUE, linewidth=1)
        for view, color in VIEWS.items():
            near = [row[view]["<10%"] for row in said]
            errors.plot(epochs, near, color=color, linewidth=1)
    losses.set_title("Loss")
    losses.set_ylim(0.4, 1.8)
    label(losses, 118, 1.08, "dev", dx=0, color=GRAY, ha="right", va="bottom")
    label(losses, 118, 0.68, "training", dx=0, color=GRAY, ha="right", va="bottom")
    errors.set_title("Within 10% on dev (%)")
    errors.set_ylim(80, 96)
    lines = [errors.lines[k] for k in (0, 1)]
    errors.legend(lines, ["whole photo", "close-up"], loc="lower right")
    for axes in (losses, errors):
        axes.set_xlabel("Epoch")
        axes.set_xlim(0, 121)
        axes.set_xticks([0, 40, 80, 120])


@plot("detector/training/joints")
def joints_second_training():
    """The same for the head of the second round, and the loss of the teacher."""
    fig, (teacher, losses, errors) = figure(1, 3, height=3.9)
    said = rows("joints-teacher")
    epochs = [row["step"] / 54 for row in said]  # steps of an epoch
    teacher.plot(epochs, [row["loss"] for row in said], color=ORANGE, linewidth=1)
    teacher.set_title("Loss of the teacher")
    teacher.set_xlabel("Epoch")
    teacher.set_xlim(0, 81)
    teacher.set_ylim(0, 1)
    by_epoch(losses, errors, "joints-second")
    losses.set_title("Loss of the head")
    return fig


@plot("detector/training/joints")
def joints_training():
    """The losses and the errors on dev by epoch for three seeds, and the errors by the number of birds."""
    fig, (losses, errors, curve) = figure(1, 3, height=3.9)
    by_epoch(losses, errors, "joints")
    # The same recipe with fewer birds and as many steps.
    recipe = {"random": 12, "width": 96, "dropout": 0.3, "dilations": [1, 2, 4, 1]}
    runs = [r for r in rows("joints-variants") if recipe.items() <= r.items()]
    counts = sorted({row["birds"] for row in runs})
    for view, color in VIEWS.items():
        last = [[r[view]["<10%"] for r in runs if r["birds"] == n] for n in counts]
        curve.plot(counts, [np.mean(each) for each in last], color=color)
        for count, each in zip(counts, last):
            dot(curve, [count] * len(each), each, color, size=6)
    curve.set_title("By training birds (%)")
    curve.set_xlabel("Labeled birds for training")
    curve.set_xlim(100, 600)
    curve.set_xticks([150, 300, 550])
    curve.set_ylim(80, 96)
    return fig


if __name__ == "__main__":
    plots.main()
