#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.10.8", "numpy>=2"]
# ///
"""Make the plots in models/, each beside the page that shows it.

    tools/plots.py                             make all plots
    tools/plots.py detector-training           make some of them
    tools/plots.py --png DIR ...               also write PNG files to DIR, to check the result

All data comes from files in this repository, so the plots can be made again without the photos or the models.

To add a plot, write a function that returns a figure, and put `@plot` with a folder of models/ above it. For example,
`@plot("detector/training")` and a function called `detector_training` make
`models/detector/training/detector-training.svg`. Start with `figure()`, which sets the width and the background, and take the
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
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
# The function of each plot, and the folder that it belongs to
PLOTS: dict[str, tuple[Callable[[], Figure], Path]] = {}

# Shared style -------------------------------------------------------------------------------------------

# Neighbors in this order can also be told apart with color blindness. Use at most four in one panel.
BLUE, ORANGE, AQUA, YELLOW = COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600")
LIGHT_BLUE = "#84b9f3"  # a second version of what is blue
# For heat maps, from 0 to 100%. A cell with 0% is still visible on the white background.
BLUES = LinearSegmentedColormap.from_list(
    "blues", ("#f1f6fd", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e")
)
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


def plot(folder: str):
    """Registers a function that makes a plot for this folder of models/."""

    def register(function: Callable[[], Figure]) -> Callable[[], Figure]:
        PLOTS[function.__name__.replace("_", "-")] = function, MODELS / folder
        return function

    return register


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


def save(figure: Figure, path: Path, png: Path | None) -> None:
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
    path.write_text("\n".join(lines) + "\n")
    if png:
        png.mkdir(parents=True, exist_ok=True)
        figure.savefig(png / f"{path.stem}.png", dpi=96)
    plt.close(figure)


# Detector -----------------------------------------------------------------------------------------------


@plot("detector/training")
def detector_training() -> Figure:
    """The training loss of the three runs behind the detector."""
    runs = []
    for number in (1, 2, 3):
        path = ROOT / "archive" / "detector_v2" / "results" / f"training-{number}.jsonl"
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
    logged, smoothed = grid[0, 1].lines
    grid[0, 1].legend(
        (logged, smoothed),
        ("values in the log", "running median"),
        loc="upper right",
        bbox_to_anchor=(1, 0.93),
    )
    fig.supxlabel("Photos seen in training (thousands)", color=GRAY, fontsize=12)
    return fig


@plot("detector/evaluation")
def detector_precision_recall() -> Figure:
    """Precision and recall on photos from other datasets, with the thresholds of beaker."""
    curves = {}
    with (MODELS / "detector/evaluation/curves.csv").open() as file:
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


@plot("detector/evaluation")
def detector_v1_v2() -> Figure:
    """The detector of beaker 0.6 (v1) and the current one (v2) on the test sets."""
    results = json.loads(
        (ROOT / "archive" / "detector_v2" / "results" / "test.json").read_text()
    )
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


# Cutout model, pose and habitat --------------------------------------------------------------------------


@plot("cutout/training")
def cutout_training() -> Figure:
    """The losses of the cutout model, and its results on validation photos during training."""
    folder, batch = MODELS / "cutout/training/results", 32
    lines = (folder / "training.jsonl").read_text().splitlines()
    log = [json.loads(line) for line in lines]
    with (folder / "checkpoints.csv").open() as file:
        checks = [
            {k: float(v or "nan") for k, v in row.items()}
            for row in csv.DictReader(file)
        ]
    rows = (
        (BLUE, "Training", log)
        + (
            ("cross", "Cross-entropy", 0.38, 2),
            ("overlap", "Overlap loss", 0.38, 2),
            ("edge", "Edge loss", 0.38, 2),
        ),
        (ORANGE, "Validation", checks)
        + (
            ("failed", "Failures (%)", 14, 2),
            ("hazy", "Hazy photos (%)", 14, 1),
            ("outline_error", "Error at the outline", 0.28, 3),
        ),
    )
    fig, grid = figure(2, 3, height=5.2, sharex=True)
    for line, (color, kind, points, *panels) in zip(grid, rows, strict=True):
        seen = [row["step"] * batch / 1000 for row in points]
        for axes, (name, title, top, digits) in zip(line, panels, strict=True):
            values = [row[name] for row in points]
            dot(axes, seen, values, color, clip_on=False)
            first, last = (f"{values[i]:.{digits}f}" for i in (0, -1))
            above = {"dx": 0, "dy": 13, "ha": "center"}
            # The curves of the first row are steep at the start, so there is only space on the right
            beside = {"dx": 8} if kind == "Training" else above
            label(axes, seen[0], values[0], first, **beside)
            label(axes, seen[-1], values[-1], last, **above)
            axes.set_title(title)
            axes.set_ylim(0, top)
            axes.locator_params(axis="y", nbins=4)
        line[0].set_ylabel(kind)
    grid[0, 0].set_xlim(0, 1450)
    grid[0, 0].set_xticks([0, 500, 1000])
    fig.supxlabel("Crops seen in training (thousands)", color=GRAY, fontsize=12)
    return fig


@plot("cutout/evaluation")
def cutout_comparison() -> Figure:
    """Failure rate against download size and run time, for the cutout models in the final test."""
    with (MODELS / "cutout/training/results" / "test.csv").open() as file:
        rows = list(csv.DictReader(file))
    fig, (size, time) = figure(1, 2, height=4.6, sharey=True)
    for row in rows:
        ours = row["model"] in ("This model", "MobileNetV4, 512 pixels")
        color, kind = (BLUE, "trained by us") if ours else (ORANGE, "existing models")
        rate, low, high = (float(row[k]) for k in ("failed", "low", "high"))
        for axes, name in ((size, "megabytes"), (time, "seconds_4_threads")):
            x = float(row[name])
            axes.plot([x, x], [low, high], color=color)
            dot(axes, x, rate, color, label=kind)
            # MobileNetV4 is so close that there is only space for one of the names above
            y, dy = (low, -10) if row["model"] == "This model" else (high, 10)
            label(axes, x, y, row["model"].split(",")[0], 0, dy, ha="center")
    for axes, title, ticks, limits in (
        (size, "Download size (MB)", (1, 3, 10, 30, 100, 300), (0.7, 500)),
        (time, "Time per bird (seconds, 4 threads)", (0.01, 0.03, 0.1, 0.3, 1, 3, 10), (0.01, 10)),
    ):  # fmt: skip
        axes.set_xscale("log")
        axes.set_xlim(limits)
        axes.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
        axes.set_xticks([], minor=True)
        axes.set_xlabel(title)
    size.set_ylim(0, 48)
    size.set_ylabel("Failures on the test photos (%)")
    handles = dict(zip(*size.get_legend_handles_labels()[::-1], strict=True))
    size.legend(handles.values(), handles.keys(), loc="lower left", handletextpad=0.2)
    return fig


def confusion_matrix(task: str, names: tuple[str, ...], hidden: tuple[str, ...]):
    """A heat map with a row for each label, and a column for each answer. The classes in `hidden` are never shown, so they
    have no column."""
    counts = {}
    with (MODELS / "detector/evaluation/pose/confusion.csv").open() as file:
        for row in csv.DictReader(file):
            if row["task"] == task:
                counts[row["label"], row["answer"]] = int(row["photos"])
    labels, answers = names + hidden, (*names, "none")
    table = np.array([[counts.get((x, y), 0) for y in answers] for x in labels])
    photos = table.sum(1)
    assert photos.sum() == sum(counts.values())
    percent = 100 * table / photos[:, None]
    fig, axes = figure(height=1.35 + 0.46 * len(labels))
    # The last column and the rows of the hidden classes are set apart a bit
    left = [*range(len(names)), len(names) + 0.15]
    top = [i + 0.15 * (i >= len(names)) for i in range(len(labels))]
    for y, row in zip(top, zip(table, percent, strict=True), strict=True):
        for x, count, value in zip(left, *row, strict=True):
            axes.add_patch(
                plt.Rectangle((x, y), 1, 1, facecolor=BLUES(value / 100), edgecolor="white", linewidth=2)
            )  # fmt: skip
            text = "" if not count else "<1" if value < 0.5 else f"{value:.0f}"
            color = "white" if value > 65 else INK
            axes.text(
                x + 0.5, y + 0.5, text, color=color, ha="center", va="center_baseline"
            )
    axes.set_xlim(0, left[-1] + 1)
    axes.set_ylim(top[-1] + 1, 0)
    words = [" ".join(x.split("_")).rsplit(" ", 1) for x in (*names, "no_answer")]
    words = ["\n".join(some) for some in words]
    axes.set_xticks([x + 0.5 for x in left], words)
    words = [
        f"{x.replace('_', ' ')} ({n})" for x, n in zip(labels, photos, strict=True)
    ]
    axes.set_yticks([y + 0.5 for y in top], words)
    axes.xaxis.tick_top()
    axes.xaxis.set_label_position("top")
    axes.tick_params(length=0, labelcolor=INK)
    axes.grid(visible=False)
    axes.spines[:].set_visible(False)
    axes.set_xlabel("Answer of the model (percentage of the row)", labelpad=8)
    axes.set_ylabel("Label (number of photos)")
    return fig


@plot("detector/evaluation/pose")
def pose_confusion() -> Figure:
    """The poses that the model gives to the test photos, by label."""
    names = ("flying", "in_water", "on_ground", "in_vegetation", "on_structure")
    return confusion_matrix("pose", names, ("in_hand",))


@plot("detector/evaluation/pose")
def habitat_confusion() -> Figure:
    """The habitats that the model gives to the test photos, by the first choice of the labeler."""
    water = ("open_water", "wetland", "shore")
    land = ("forest", "open_land", "rock_or_snow", "town_or_garden")
    return confusion_matrix("habitat", water + land, ("sky", "captive", "no_scene"))


# Species model ------------------------------------------------------------------------------------------


def read_species_results() -> dict:
    path = MODELS / "species/training/results" / "results.json"
    return json.loads(path.read_text())


@plot("species/training")
def species_training() -> Figure:
    """The training of the image network, as far as its progress is known, and its learning rate."""
    # Image size, number of steps, and the settings in models/species/training/README.md: batch size, warm-up and learning rate
    stages = ((224, 23437, 384, 1000, 1e-3), (336, 11875, 160, 300, 3e-4))
    photos = 779_386  # in the training set, without the ones in which the detector found no bird
    fig, (loss, accuracy, rate) = figure(
        3, 1, height=8.4, sharex=True, height_ratios=(5, 5, 3)
    )
    top, start = 4.0, 0.0
    for side, steps, batch, warmup, peak in stages:
        path = MODELS / "species/training/results" / f"training-{side}px.jsonl"
        *rows, last = map(json.loads, path.read_text().splitlines())
        # Each value is the average over the 200 steps before it, so it belongs to the middle of them.
        seen = start + np.array([row["step"] - 100 for row in rows]) * batch / 1e6
        end = start + steps * batch / 1e6
        for axes in (loss, accuracy, rate):
            for x in np.arange(start, end, photos / 1e6)[1:]:
                axes.axvline(x, color=GRID, linewidth=1, zorder=0)
            if start:
                axes.axvline(start, color=GRAY, linewidth=1, linestyle=(0, (5, 4)))
        dot(loss, seen, [row["loss"] for row in rows], BLUE, size=7)
        right = [100 * row["right"] for row in rows]
        dot(accuracy, seen, right, BLUE, size=7, label="training photos")
        score = 100 * last["dev"]["top1"]
        dot(accuracy, end, score, ORANGE, size=10, label="validation photos")
        label(accuracy, end, score, f"{score:.1f}%", dx=-8, dy=-9)
        step = np.arange(steps)
        factor = 0.01 + 0.99 * 0.5 * (1 + np.cos(np.pi * step / steps))
        factor *= np.minimum(1, (step + 1) / warmup)
        rate.plot(start + step * batch / 1e6, factor * peak * 1000, color=BLUE)
        label(loss, start, top, f"{side} px", dy=-2, color=GRAY, va="top")
        if (
            rows[0]["loss"] > top
        ):  # the first value would hide the changes of the others
            label(loss, seen[0], 3.72, f"↑ first value: {rows[0]['loss']:.1f}", dx=0)
            label(accuracy, seen[0], 43, f"↓ first value: {right[0]:.0f}%", dx=0)
        start = end
    text = "Vertical lines: another pass through\nall training photos begins"
    label(loss, 4.75, 3.3, text, dx=0, color=GRAY)
    for axes, title in (
        (loss, "Loss"),
        (accuracy, "Species correct (%)"),
        (rate, "Learning rate of the last layer (× 10⁻³), computed and not from a log"),
    ):
        axes.set_title(title)
        axes.grid(axis="x", visible=False)
    loss.set_ylim(1.5, top)
    accuracy.set_ylim(40, 100)
    rate.set_ylim(0, 1.05)
    rate.set_xlim(0, start + 0.25)
    rate.set_xticks(range(0, 11, 2))
    rate.set_xlabel("Photos seen in training (millions)")
    handles, names = accuracy.get_legend_handles_labels()
    accuracy.legend(handles[:2], names[:2], loc="lower center", handletextpad=0.2)
    return fig


@plot("species/training")
def species_small_training() -> Figure:
    """The training of the smaller image network, which imitates that of version 1."""
    path = MODELS / "species/training/results" / "small" / "training.jsonl"
    about, *rows = map(json.loads, path.read_text().splitlines())
    batch = int(about["args"]["batch"])
    log = [row for row in rows if "loss" in row]
    checks = [row for row in rows if "dev" in row and "step" in row]
    # Each value is the average over the 200 steps before it, so it belongs to the middle of them.
    seen = np.array([row["step"] - 100 for row in log]) * batch / 1e6
    version_1 = 88.4  # version 1 on the same validation photos, see models/species/training/README.md
    fig, (right, loss) = figure(2, 1, height=7.2, sharex=True)
    for key, color, name in (
        ("teacher_right", LIGHT_BLUE, "version 1, training photos"),
        ("right", BLUE, "small network, training photos"),
    ):
        values = running_median(np.array([100 * row[key] for row in log]), 5)
        right.plot(seen, values, color=color, label=name)
    ends = [row["step"] * batch / 1e6 for row in checks]
    scores = [100 * row["dev"]["top1"] for row in checks]
    right.plot(ends, scores, color=ORANGE)
    dot(right, ends, scores, ORANGE, size=7, label="small network, validation photos")
    label(right, ends[-1], scores[-1], f"{scores[-1]:.1f}%", dx=-4, dy=-12, ha="center")
    right.axhline(version_1, color=GRAY, linewidth=1, linestyle=(0, (5, 4)))
    text = f"version 1, validation photos: {version_1}%"
    label(right, 0.2, version_1, text, dx=0, dy=8, color=GRAY)
    for (key, name), color in zip(
        (
            ("label", "label of the photo"),
            ("teacher", "answers of version 1"),
            ("features", "features of version 1"),
        ),
        (AQUA, BLUE, YELLOW),
        strict=True,
    ):
        values = running_median(np.array([row[key] for row in log]), 5)
        loss.plot(seen, values, color=color, label=name)
    for x in np.arange(0, seen[-1], about["photos"] / 1e6)[1:]:
        for axes in (right, loss):
            axes.axvline(x, color=GRID, linewidth=1, zorder=0)
    right.set_title("Species correct (%)")
    loss.set_title("Loss")
    right.set_ylim(74, 94)
    loss.set_ylim(0, 1.8)
    loss.set_xlim(0, 12.2)
    loss.set_xlabel("Samples seen in training (millions)")
    right.legend(loc="lower right")
    loss.legend(loc="upper right")
    for axes in (right, loss):
        axes.grid(axis="x", visible=False)
    return fig


def read_species_curves(folder: str = "") -> dict[tuple[str, str], np.ndarray]:
    """For each kind of test photo and `with` or `without` location: threshold, photos, named, correct, expected."""
    curves = {}
    with (MODELS / "species/training/results" / folder / "curves.csv").open() as file:
        for sample, location, *numbers in list(csv.reader(file))[1:]:
            curves.setdefault((sample, location), []).append([*map(float, numbers)])
    return {key: np.array(rows).T for key, rows in curves.items()}


@plot("species/evaluation")
def species_confidence() -> Figure:
    """How often the species is correct at each confidence, and how often each confidence occurs."""
    curves = read_species_curves()
    fig, (right, often) = figure(1, 2, height=4.6)
    right.plot([0, 100], [0, 100], color=GRAY, linewidth=1, linestyle=(0, (5, 4)))
    edges = np.arange(0, 100, 10)
    for i, (location, color) in enumerate((("without", ORANGE), ("with", BLUE))):
        threshold, photos, *counts = curves["natural", location]
        above = np.array(counts)[:, np.isin(threshold, edges / 100)]
        named, correct, expected = above - np.c_[above[:, 1:], np.zeros(3)]
        some = named >= 100
        x, y = 100 * expected[some] / named[some], 100 * correct[some] / named[some]
        name = f"{location} location"
        dot(right, x, y, color, linestyle="-", label=name)
        share = 100 * named / photos[0]
        often.bar(edges + 3 + 4 * i, share, 3.6, color=color, label=name)
        side = "left" if i else "right"
        label(often, 95, share[-1], f"{share[-1]:.0f}", 0, 8, ha=side)
    label(right, 62, 62, "confidence\n= accuracy", dx=9, dy=-26, color=GRAY)
    right.set_title("Species correct (%)")
    often.set_title("Photos with this confidence (%)")
    for axes in (right, often):
        axes.set_xlabel("Confidence (%)")
        axes.set_xlim(0, 101)
        axes.set_ylim(0, 101)
        axes.legend(loc="upper left")
    often.grid(axis="x", visible=False)
    return fig


def plot_thresholds(curves: dict, settings: dict, start: int = 50) -> Figure:
    """What different confidence thresholds mean for species that the model covers and for others. `settings` has the
    percentages for the three settings of `--accuracy`: photos that get a species name, how many of the names are
    correct, and photos of other species that get one. `start` is the left end of the x-axis."""
    fig, (known, unknown) = figure(1, 2, height=4.8, sharex=True)
    for location, color in (("without", ORANGE), ("with", BLUE)):
        _, photos, named, correct, _ = curves["natural", location]
        _, others, wrong, *_ = curves["unlisted", location]
        name = f"{location} location"
        x = 100 * named / photos
        known.plot(x, 100 * correct / named, color=color, label=name)
        unknown.plot(x, 100 * wrong / others, color=color, label=name)
        for target in ("90%", "95%", "98%"):
            x, right, other = settings[location, target]
            for axes, y in ((known, right), (unknown, other)):
                dot(axes, x, y, color)
                text = target
                if axes == known and target == "98%":
                    text += " (default)"
                # The labels are on the side on which the other curve isn't.
                side = 1 if location == "with" else -1
                up = side if axes == known else -side
                label(axes, x, y, text, dx=8 * side, dy=8 * up)
    known.set_title("Species names that are correct (%)")
    unknown.set_title("Other species that get a wrong name (%)")
    for axes in (known, unknown):
        axes.set_xlabel("Photos that get a species name (%)")
    known.set_xlim(start, 109)
    known.set_xticks(range(start, 101, 10))
    known.set_ylim(86, 100)
    unknown.set_ylim(0, 101)
    known.legend(loc="lower left")
    return fig


@plot("species/evaluation")
def species_thresholds() -> Figure:
    """The thresholds of the larger species model."""
    results, settings = read_species_results(), {}
    for location in ("without", "with"):
        test = results[f"test, {location} place"]
        for target in ("90%", "95%", "98%"):
            answer = test["natural"]["answers"][target]["species"]
            other = test["species without a label"]["answers"][target]["species"]
            values = answer["named"], answer["right"], other["named"]
            settings[location, target] = [100 * value for value in values]
    return plot_thresholds(read_species_curves(), settings)


@plot("species/evaluation")
def species_small_thresholds() -> Figure:
    """The thresholds of the small species model, after they were raised."""
    path = MODELS / "species/evaluation/results" / "test-small-raised.json"
    results, settings = json.loads(path.read_text()), {}
    for location in ("without", "with"):
        for target in ("90%", "95%", "98%"):
            named, wrong, other = (
                results[f"{question} at {target}, {photos}, {location} location"]["new"]
                for question, photos in (
                    ("gets a species", "natural"),
                    ("wrong species names", "natural"),
                    ("gets a species", "unlisted"),
                )
            )
            settings[location, target] = named, 100 - wrong, other
    return plot_thresholds(read_species_curves("small"), settings, start=40)


@plot("species/evaluation")
def species_difficulty() -> Figure:
    """The accuracy for different kinds of birds and photos, without and with the location."""
    results = read_species_results()
    groups = {
        "Longer side of the bird (pixels)": (
            ("under 60", "0-60 px"),
            ("60 to 120", "60-120 px"),
            ("120 to 240", "120-240 px"),
            ("240 to 480", "240-480 px"),
            ("480 or more", "480+ px"),
        ),
        "Birds in the photo": (
            ("1", "1-2 birds"),
            ("2 to 4", "2-5 birds"),
            ("5 or more", "5+ birds"),
        ),
        "Observations of the species worldwide": (
            ("30 to 100", "30-100 observations"),
            ("100 to 300", "100-300 observations"),
            ("300 to 1,000", "300-1000 observations"),
            ("1,000 to 10,000", "1000-10000 observations"),
            ("more than 10,000", "10000+ observations"),
        ),
    }
    kinds = (
        "longer side of the bird",
        "birds in the photo",
        "observations of the species",
    )
    sizes = [len(rows) for rows in groups.values()]
    fig, grid = figure(len(groups), 1, height=7.4, sharex=True, height_ratios=sizes)
    fig.get_layout_engine().set(h_pad=0.09)
    for axes, kind, (title, rows) in zip(grid, kinds, groups.items(), strict=True):
        axes.set_title(title)
        axes.set_yticks(range(len(rows)), [name for name, _ in rows])
        axes.set_ylim(len(rows) - 0.5, -0.5)
        axes.tick_params(axis="y", length=0, labelcolor=INK)
        axes.spines["left"].set_visible(False)
        axes.grid(axis="y", visible=False)
        for y, (_, key) in enumerate(rows):
            without, with_location = (
                100
                * results[f"test, {name} place"]["balanced"]["by"][kind][key]["top1"]
                for name in ("without", "with")
            )
            axes.plot(
                [without, with_location], [y, y], color=AXIS, linewidth=2, zorder=1
            )
            dot(axes, without, y, ORANGE, size=10, label="without location")
            dot(axes, with_location, y, BLUE, size=10, label="with location")
            # 0.7685 * 100 is a bit less than 76.85, which would be rounded down
            label(axes, without, y, f"{without + 1e-6:.1f}", dx=-9)
            label(axes, with_location, y, f"{with_location + 1e-6:.1f}", dx=9)
    axes.set_xlim(50, 100)
    axes.set_xlabel("Species correct (%)")
    handles, names = axes.get_legend_handles_labels()
    fig.legend(
        handles[:2], names[:2], loc="outside upper left", ncols=2, handletextpad=0.2
    )
    return fig


# Quality ------------------------------------------------------------------------------------------------


@plot("quality/training")
def quality_training() -> Figure:
    """How closely the small quality model copied the present one during training, on validation photos."""
    folder, batch = MODELS / "quality/training/results", 256
    fig, (left, right) = figure(1, 2, height=3.6, sharex=True)
    runs = (
        ("training-1.jsonl", ORANGE, "MobileNetV4 small", 13),
        ("training-2.jsonl", BLUE, "HGNetV2 b0", 0),
    )
    for name, color, title, dy in runs:
        lines = (folder / name).read_text().splitlines()
        log = [row for row in map(json.loads, lines) if "step" in row]
        seen = [row["step"] * batch / 1e6 for row in log]
        for axes, key, digits in ((left, "rank", 3), (right, "off", 2)):
            values = [row[key] for row in log]
            axes.plot(seen, values, color=color, label=title)
            dot(axes, seen[-1], values[-1], color, clip_on=False)
            label(axes, seen[-1], values[-1], f"{values[-1]:.{digits}f}", dy=dy)
    left.set_title("Rank correlation with PaQ-2-PiQ")
    right.set_title("Mean difference (points)")
    left.set_ylim(0.94, 0.98)
    right.set_ylim(0.4, 1)
    left.set_xlim(0, 10)
    left.legend(loc="lower right")
    fig.supxlabel("Samples seen in training (millions)", color=GRAY, fontsize=12)
    return fig


# Rounding -----------------------------------------------------------------------------------------------


def read_rounding(model: str) -> list[tuple]:
    """The file before, those with the new rounding from the largest to the smallest, and for two models the 32-bit weights: megabytes
    with Zstandard, result on the validation photos, and the ends of its interval."""
    folder = MODELS / "smaller-files/evaluation"
    results = {
        "detector": ("dev: mean recall at equal false positives, evaluation photos", "e-7 e-12 e-20 e-30 32-bit"),
        "species": ("species right, all, without location", "s-2 s-3 s-5 s-7 32-bit"),
        "cutouts": ("mean_change_of_255", "c-01 c-02 c-05 c-1"),
        "quality": ("mean_difference", "q-01 q-02 q-05 q-1"),
    }  # fmt: skip
    measure, names = results[model]
    with (folder / "candidates.csv").open() as file:
        rows = [row for row in csv.DictReader(file) if row["model"] == model]
    sizes = {row["name"]: int(row["zstandard"] or 0) / 1e6 for row in rows}
    names = ["released", *names.split()]
    if model in ("detector", "species"):
        found = json.loads((folder / f"{model}-dev.json").read_text())[measure]
        return [(sizes.get(n), found[n]["change"], found[n]["interval"]) for n in names]
    with (folder / f"{model}.csv").open() as file:
        found = {row["name"]: float(row[measure]) for row in csv.DictReader(file)}
    return [(sizes[name], found[name], None) for name in names]


@plot("smaller-files")
def smaller_files() -> Figure:
    """The results of all four models against the size of the download, for more and more rounding."""
    fig, grid = figure(2, 2, height=6.4)
    # The last two of each are the distances of the texts from their points
    for axes, (model, title, measure, limits, new, old) in zip(
        grid.flat,
        (
            ("detector", "Detector", "Recall (points)", (0, 10, -0.2, 1.5), (18, 11), (0, 15)),
            ("species", "Species", "Correct species (points)", (0, 14, -0.45, 0.25), (8, -14), (0, -15)),
            ("cutouts", "Cutouts", "Change of the opacity (of 255)", (0, 2.5, 0, 0.9), (-10, -10), (0, 15)),
            ("quality", "Quality", "Change of the score (of 100)", (0, 2, 0, 0.3), (0, 15), (0, 15)),
        ),
        strict=True,
    ):  # fmt: skip
        before, *points = read_rounding(model)
        if points[-1][0] is None:
            y = points.pop()[1]
            axes.axhline(y, color=GRAY, linestyle=(0, (4, 3)), linewidth=1)
            label(axes, 0, y, "32-bit weights", 6, 9, color=GRAY)
        for x, _, interval in points:
            if interval:
                axes.plot([x, x], interval, color=LIGHT_BLUE)
        axes.plot(*zip(*(point[:2] for point in points), strict=True), color=BLUE)
        chosen = points.pop(1)
        for x, y, _ in points:
            dot(axes, x, y, BLUE, 7)
        dot(axes, *chosen[:2], BLUE, 12)
        dot(axes, *before[:2], ORANGE, 12)
        label(axes, *chosen[:2], "new file", *new)
        label(axes, *before[:2], "before", *old, ha="center")
        axes.axis(limits)
        axes.set_title(title)
        axes.set_ylabel(measure)
        axes.locator_params(axis="y", nbins=5)
    fig.supxlabel("Download (MB)", color=GRAY, fontsize=12)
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
        function, folder = PLOTS[name]
        path = folder / f"{name}.svg"
        save(function(), path, args.png)
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
