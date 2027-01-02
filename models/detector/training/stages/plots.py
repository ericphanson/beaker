#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.10.8", "numpy>=2"]
# ///
"""Plot the training of the head for surfaces from the logs in ../results/, in the style of ../../../../tools/plots.py.

models/detector/training/stages/plots.py stages-training [--png DIR]       makes models/detector/training/stages/stages-training.svg
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(
    0, str(HERE.parents[3] / "tools")
)  # before this directory, which has a plots.py too
import plots
from plots import BLUE, GRAY, ORANGE, dot, figure, label, plot


def rows(name: str) -> list[dict]:
    lines = (HERE.parent / "results" / f"{name}.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


@plot("detector/training/stages")
def stages_training():
    """The losses by epoch for two seeds, the cells that are right by the number of photos, and the birds in a wrong place by
    how certain the head has to be."""
    fig, (losses, curve, limits) = figure(1, 3, height=3.9)
    for seed in range(2):
        _, *said = rows(f"stages-{seed}")  # the first line has the options
        epochs = [row["epoch"] for row in said]
        losses.plot(epochs, [row["loss"] for row in said], color=ORANGE, linewidth=1)
        losses.plot(epochs, [row["val"] for row in said], color=BLUE, linewidth=1)
    losses.set_title("Loss")
    losses.set_ylim(0.2, 0.5)
    losses.set_xlabel("Epoch")
    losses.set_xlim(0, 12.2)
    losses.set_xticks([0, 4, 8, 12])
    last = {"dx": 0, "ha": "right"}
    label(losses, 12, 0.25, "val2017", color=BLUE, va="bottom", **last)
    label(losses, 12, 0.224, "training", color=ORANGE, va="top", **last)
    runs = sorted(
        (r["photos"], r["right"]) for r in rows("stages-variants") if r["curve"]
    )
    curve.plot(*zip(*runs), color=BLUE)
    for count, right in runs:
        dot(curve, count, right, BLUE)
    curve.set_xscale("log")
    curve.set_xticks([600, 2500, 12000], ["600", "2,500", "12,000"])
    curve.minorticks_off()
    curve.set_xlabel("Training photos")
    curve.set_title("Correct cells of val2017 (%)")
    found = rows("stages-limits")
    limits.plot([r["bands"] for r in found], [r["wrong"] for r in found], color=BLUE)
    for r in found:
        dot(limits, r["bands"], r["wrong"], BLUE)
        label(
            limits,
            r["bands"],
            r["wrong"],
            f"{r['sure']:.0%}",
            dx=6,
            color=GRAY,
            va="bottom" if r["sure"] == 0 else "top",
        )
    limits.set_xlabel("Photos with a band (%)")
    limits.set_title("Birds in a wrong place (%)")
    limits.set_ylim(0, None)
    return fig


if __name__ == "__main__":
    plots.main()
