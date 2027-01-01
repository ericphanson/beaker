#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.10.8", "numpy>=2"]
# ///
"""Plot the training of the head for surfaces from the logs in ../results/, in the style of ../../tools/plots.py.

detector_model/stages/plots.py stages-training [--png DIR]       makes docs/models/stages-training.svg
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(
    0, str(HERE.parent.parent / "tools")
)  # before this directory, which has a plots.py too
import plots
from plots import BLUE, GRAY, ORANGE, dot, figure, label, plot


def rows(name: str) -> list[dict]:
    lines = (HERE.parent / "results" / f"{name}.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


@plot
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
    label(losses, 12, said[-1]["val"] + 0.012, "val2017", dx=0, ha="right", va="bottom")
    label(losses, 12, said[-1]["loss"] - 0.012, "training", dx=0, ha="right", va="top")
    runs = sorted(
        (r["photos"], r["right"]) for r in rows("stages-variants") if r["curve"]
    )
    curve.plot(*zip(*runs), color=BLUE)
    for count, right in runs:
        dot(curve, count, right, BLUE)
    curve.set_xscale("log")
    curve.set_xticks(
        [600, 1250, 2500, 5000, 12000], ["600", "1,250", "2,500", "5,000", "12,000"]
    )
    curve.minorticks_off()
    curve.set_xlabel("Training photos")
    curve.set_title("Cells of val2017 that are right (%)")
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
            va="top",
        )
    limits.set_xlabel("Photos of val2017 with a band (%)")
    limits.set_title("Birds in a wrong place (%)")
    limits.set_ylim(0, None)
    return fig


if __name__ == "__main__":
    plots.main()
