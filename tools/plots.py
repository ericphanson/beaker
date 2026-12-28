#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.10.8", "numpy>=2"]
# ///
"""Make the plots of the model documentation in docs/models.

    tools/plots.py                             make all plots
    tools/plots.py detector-training           make some of them
    tools/plots.py --png DIR ...               also write PNG files to DIR, to check the result

All data comes from files in this repository, so the plots can be made again without the photos or the models.

To add a plot, write a function that returns a figure, and put `@plot` above it. A function called `detector_training`
makes `docs/models/detector-training.svg`. Start with `figure()`, which sets the width and the background, and take the
colors from `COLORS`, in that order. Text is always gray, so use `label()` or a legend to say which line is which.
Then look at the PNG file: labels must not touch lines, other labels or the edge.
"""

import argparse
import csv
import io
import json
from collections.abc import Callable
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("svg")
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "models"
PLOTS: dict[str, Callable[[], Figure]] = {}

# Shared style -------------------------------------------------------------------------------------------

# Neighbors in this order can also be told apart with color blindness. Use at most four in one panel.
BLUE, ORANGE, AQUA, YELLOW = COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600")
LIGHT_BLUE = "#84b9f3"  # a second version of what is blue
INK, GRAY, AXIS, GRID = "#191919", "#666666", "#c2c2c2", "#e7e7e7"
WIDTH = 8.85  # inches, which are 850 pixels in a browser

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",  # matplotlib includes this font, so the result is the same everywhere
        "font.size": 12,
        "text.color": INK,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": GRAY,
        "axes.titlecolor": INK,
        "axes.titlesize": 12,
        "axes.titlelocation": "left",
        "axes.titlepad": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.75,
        "xtick.color": AXIS,
        "ytick.color": AXIS,
        "xtick.labelcolor": GRAY,
        "ytick.labelcolor": GRAY,
        "lines.linewidth": 1.5,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "legend.frameon": False,
        "legend.labelcolor": INK,
        "svg.fonttype": "path",
        "svg.hashsalt": "beaker",  # otherwise, the IDs in the file are random
    }
)


def plot(function: Callable[[], Figure]) -> Callable[[], Figure]:
    """Registers a function that makes a plot."""
    PLOTS[function.__name__.replace("_", "-")] = function
    return function


def figure(rows: int = 1, columns: int = 1, height: float = 4, **options):
    """A figure with the width of a page on GitHub, and its axes. `height` is in inches."""
    return plt.subplots(
        rows, columns, figsize=(WIDTH, height), layout="constrained", **options
    )


def label(axes: Axes, x: float, y: float, text: str, dx=6, dy=0, **options) -> None:
    """Writes a text next to a point of the plot. `dx` and `dy` are the distance in points."""
    options = {"ha": "left" if dx >= 0 else "right", "va": "center"} | options
    axes.annotate(text, (x, y), (dx, dy), textcoords="offset points", **options)


def dot(axes: Axes, x, y, color: str, size: float = 9, **options) -> None:
    """Draws points with a white ring, so that they stay visible on top of a line or of each other."""
    style = {"markeredgecolor": "white", "markeredgewidth": 1.5, "zorder": 3}
    axes.plot(x, y, "o", color=color, markersize=size, **style | options)


def running_median(values: np.ndarray, window: int) -> np.ndarray:
    """The median of the `window` values around each value. At the start, it uses fewer values on both sides, so that it
    follows a steep start. At the end, there are only values on the left."""
    half = [min(window // 2, i) for i in range(len(values))]
    return np.array([np.median(values[i - h : i + h + 1]) for i, h in enumerate(half)])


def save(figure: Figure, name: str, png: Path | None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # The computed layout varies by tiny amounts from run to run, which would change the file.
    figure.canvas.draw()
    figure.set_layout_engine("none")
    for axes in figure.axes:
        axes.set_position([round(x, 4) for x in axes.get_position().bounds])
    # Without the date and the version, the file only changes if the plot changes. The pre-commit hook doesn't allow
    # spaces at the end of a line.
    text = io.StringIO()
    figure.savefig(text, format="svg", metadata={"Date": None, "Creator": None})
    lines = [line.rstrip() for line in text.getvalue().splitlines()]
    (OUT / f"{name}.svg").write_text("\n".join(lines) + "\n")
    if png:
        png.mkdir(parents=True, exist_ok=True)
        figure.savefig(png / f"{name}.png", dpi=96)
    plt.close(figure)


# Detector -----------------------------------------------------------------------------------------------


@plot
def detector_training() -> Figure:
    """The training loss of the three runs behind the detector."""
    runs = []
    for number in (1, 2, 3):
        path = ROOT / "detector" / "results" / f"training-{number}.jsonl"
        about, *rows = map(json.loads, path.read_text().splitlines())
        # The first run used an older version of train.py, which logged only steps. All its batches had the same size.
        batch = int(about["args"]["batch"])
        seen = np.array([row.get("photos", row["step"] * batch) for row in rows])
        runs.append((seen / 1000, rows))
    losses = {
        "loss_ce": "Classification loss",
        "loss_giou": "Box overlap loss",
        "loss_bbox": "Box distance loss",
        "loss_orient": "Direction loss",
    }
    fig, grid = figure(
        4, 2, height=9.6, sharey="row", sharex="col", width_ratios=(1, 2)
    )
    second_starts = runs[0][0][-1]
    for (name, title), (left, right) in zip(losses.items(), grid, strict=True):
        for axes, (seen, rows), start, window in (
            (left, runs[0], 0, 5),
            (left, runs[1], second_starts, 5),
            (right, runs[2], 0, 15),
        ):
            values = np.array([row[name] for row in rows])
            axes.plot(seen + start, values, color=BLUE, alpha=0.35, linewidth=0.8)
            axes.plot(seen + start, running_median(values, window), color=BLUE)
        left.axvline(second_starts, color=GRAY, linewidth=1, linestyle=(0, (5, 4)))
        left.set_title(title)
        left.set_xlim(0, 108)
        left.set_xticks([0, 50, 100])
        right.set_xlim(0, 755)
        left.locator_params(axis="y", nbins=5)
    grid[3, 0].set_ylim(bottom=0)
    top = 0.675
    grid[0, 0].set_ylim(top=top)
    for axes, x, text in (
        (grid[0, 0], 0, "run 1"),
        (grid[0, 0], second_starts, "run 2"),
        (grid[0, 1], 0, "run 3, with the labels added by the teacher"),
    ):
        label(axes, x, top, text, dy=-2, color=GRAY, va="top")
    fig.supxlabel("Photos seen in training (thousands)", color=GRAY, fontsize=12)
    return fig


@plot
def detector_precision_recall() -> Figure:
    """Precision and recall on photos from other datasets, with the thresholds of beaker."""
    curves = {}
    with (ROOT / "evaluation" / "detector" / "curves.csv").open() as file:
        for row in csv.DictReader(file):
            if row["split"] == "test1" and float(row["precision"] or "nan") > 0:
                point = [float(row[k]) for k in ("threshold", "recall", "precision")]
                curves.setdefault((row["class"], row["photos"]), []).append(point)
    fig, (birds, parts) = figure(1, 2, height=4.6, sharey=True)
    lines = (
        # axes, class, photos, threshold, color, name
        (birds, "bird", "with birds", 0.5, LIGHT_BLUE, "photos with birds"),
        (birds, "bird", "all", 0.5, BLUE, "all photos"),
        (parts, "head", "with birds", 0.42, ORANGE, "heads"),
        (parts, "eye", "with birds", 0.36, AQUA, "eyes"),
        (parts, "beak", "with birds", 0.25, YELLOW, "beaks"),
    )
    for axes, kind, photos, threshold, color, name in lines:
        t, recall, precision = np.array(curves[kind, photos]).T
        at = int(np.argmin(abs(t - threshold)))
        name = f"{name}, {threshold}"
        dot(axes, recall, precision, color, linestyle="-", markevery=[at], label=name)
    for axes, title in ((birds, "Birds"), (parts, "Heads, eyes and beaks")):
        axes.set_title(title)
        axes.set_xlim(50, 100)
        axes.set_ylim(50, 101)
        axes.set_xlabel("Recall (%)")
        axes.legend(
            loc="lower left", title="Dots: beaker's threshold", alignment="left"
        )
    birds.set_ylabel("Precision (%)")
    return fig


@plot
def detector_v1_v2() -> Figure:
    """The detector of beaker 0.6 (v1) and the current one (v2) on the test sets."""
    results = json.loads((ROOT / "detector" / "results" / "test.json").read_text())
    groups = {
        "Birds found (higher is better)": (
            ("Single large birds (CUB)", "cub", "recall"),
            ("Field photos (iNaturalist 2017)", "inat17", "recall"),
            ("Everyday scenes (COCO)", "coco-bird", "recall"),
            ("Flocks (iNaturalist)", "flocks", "recall"),
        ),
        "Parts found at the right place (higher is better)": (
            ("Heads (CUB)", "cub parts", "head within 0.1 head"),
            ("Eyes (CUB)", "cub parts", "eye within 0.1 head"),
            ("Beaks (CUB)", "cub parts", "beak within 0.1 head"),
        ),
        "Photos without birds in which a bird is detected (lower is better)": (
            ("Other animals (iNaturalist)", "nonbirds", "with a bird box"),
            ("Everyday scenes (COCO)", "coco-nobird", "with a bird box"),
        ),
    }
    sizes = [len(rows) for rows in groups.values()]
    fig, grid = figure(len(groups), 1, height=6.4, sharex=True, height_ratios=sizes)
    fig.get_layout_engine().set(h_pad=0.09)
    for axes, (title, rows) in zip(grid, groups.items(), strict=True):
        axes.set_title(title)
        axes.set_yticks(range(len(rows)), [name for name, *_ in rows])
        axes.set_ylim(len(rows) - 0.5, -0.5)
        axes.tick_params(axis="y", length=0, labelcolor=INK)
        axes.spines["left"].set_visible(False)
        axes.grid(axis="y", visible=False)
        for y, (_, source, metric) in enumerate(rows):
            old, new = (results[v][source][metric] * 100 for v in ("v1", "v2"))
            axes.plot([old, new], [y, y], color=AXIS, linewidth=2, zorder=1)
            dot(axes, old, y, ORANGE, size=10, label="v1 (beaker 0.6)")
            dot(axes, new, y, BLUE, size=10, label="v2 (current)")
            texts = f"{old:.0f}", f"{new:.{int(new < 10)}f}"
            away = 9 if new >= old else -9
            if abs(new - old) < 1:  # the points cover each other
                label(axes, new, y, f"both {texts[1]}", dx=-9)
            else:
                label(axes, old, y, texts[0], dx=-away)
                label(axes, new, y, texts[1], dx=away)
    axes.set_xlim(-11, 107)
    axes.set_xticks(range(0, 101, 20))
    axes.set_xlabel("Percentage of the birds, parts or photos")
    handles, names = axes.get_legend_handles_labels()
    fig.legend(
        handles[:2], names[:2], loc="outside upper left", ncols=2, handletextpad=0.2
    )
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "names", nargs="*", metavar="NAME", help=f"plots to make: {', '.join(PLOTS)}"
    )
    parser.add_argument("--png", type=Path, metavar="DIR", help="also write PNG files")
    args = parser.parse_args()
    if unknown := set(args.names) - set(PLOTS):
        parser.error(f"unknown plot: {', '.join(sorted(unknown))}")
    for name in args.names or PLOTS:
        save(PLOTS[name](), name, args.png)
        print(f"docs/models/{name}.svg")


if __name__ == "__main__":
    main()
