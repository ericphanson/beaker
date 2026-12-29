# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "opencv-python-headless>=4.10", "polars>=1.17", "scipy>=1.14"]
# ///
"""Which separate pieces does a rule remove: background, or parts of a bird? The failure rate cannot tell, as most of them
are smaller than 1% of the bird.

    pieces.py measure --data DATA --part dev FIRST RUN [RUN ...]   reads DATA/runs/RUN/PART/masks, writes pieces.parquet
    pieces.py report --data DATA --part dev FIRST RUN [RUN ...]    compares every run with the first one

FIRST is a run that removes no pieces. The unit is a bird with an outline that is at least 32 pixels long and that the
detector found. All shares are of the area inside its outline.

- `loose`: a separate piece of the cutout, at an opacity of 50%, is mostly background and covers at least 0.1%. It lies
  farther than 2% of the bird's length from every outline (half of its pixels do), and belongs to the bird that is nearest.
  Only photos in which all birds have an outline count. `loose 1%` is the same for pieces of at least 1%.
- `lost 0.1%`, `lost 0.3%`, `lost 1%`, `lost 3%`: a connected part of the bird of at least this size is in FIRST but not in the run.

Photos that the judges rejected do not count.
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score  # noqa: E402
import thin  # noqa: E402

LOOSE = {"loose": 0.001, "loose 1%": 0.01}
LOST = {"lost 0.1%": 0.001, "lost 0.3%": 0.003, "lost 1%": 0.01, "lost 3%": 0.03}


def largest_piece(shape: np.ndarray) -> int:
    stats = cv2.connectedComponentsWithStats(shape.astype(np.uint8), connectivity=8)[2]
    return int(stats[1:, cv2.CC_STAT_AREA].max(initial=0))


def loose_pieces(label: np.ndarray, seen: np.ndarray, numbers: list[int]) -> dict:
    """The area of the largest piece of background that belongs to each bird."""
    birds = np.isin(label, numbers)
    away, nearest = cv2.distanceTransformWithLabels(
        (~birds).astype(np.uint8),
        cv2.DIST_L2,
        cv2.DIST_MASK_5,
        labelType=cv2.DIST_LABEL_PIXEL,
    )
    # The number of the bird that each of OpenCV's labels stands for
    of_bird = np.zeros(int(nearest.max()) + 1, np.int64)
    of_bird[nearest[birds]] = label[birds]
    lengths = {}
    for number in numbers:
        x0, y0, x1, y1 = score.box_of(label == number)
        lengths[number] = max(x1 - x0, y1 - y0)
    count, pieces, stats, _ = cv2.connectedComponentsWithStats(
        seen.astype(np.uint8), connectivity=8
    )
    found = dict.fromkeys(numbers, 0)
    for k in range(1, count):
        left, top, width, height, area = stats[k]
        window = np.s_[top : top + height, left : left + width]
        inside = pieces[window] == k
        if (label[window][inside] == 0).mean() < 0.5:
            continue
        number = int(np.bincount(of_bird[nearest[window][inside]]).argmax())
        band = max(score.LEAST_BAND, score.BAND * lengths[number])
        if np.median(away[window][inside]) > band:
            found[number] = max(found[number], int(area))
    return found


def judge(
    label: np.ndarray, seen: list[np.ndarray], complete: bool, boxes
) -> list[dict]:
    """A row for each run and each bird that is long enough and was detected. The first of the masks is that of the run
    that removes nothing."""
    outlines = sorted(set(np.unique(label).tolist()) - {0, score.BOX_ONLY, score.OPEN})
    if not outlines:
        return []
    inside = np.zeros(label.shape, bool)
    for x1, y1, x2, y2, *_ in boxes:
        inside[
            max(int(y1), 0) : int(np.ceil(y2)), max(int(x1), 0) : int(np.ceil(x2))
        ] = True
    loose = [loose_pieces(label, m, outlines) if complete else None for m in seen]
    found = []
    for number in outlines:
        shape = label == number
        x0, y0, x1, y1 = score.box_of(shape)
        length, area = max(x1 - x0, y1 - y0), int(shape.sum())
        if length < score.TINY or inside[shape].mean() < 0.5:
            continue
        window = np.s_[y0:y1, x0:x1]
        for run, (mask, background) in enumerate(zip(seen, loose)):
            gone = seen[0][window] & ~mask[window] & shape[window]
            share = None if background is None else background[number] / area
            row = dict(run=run, number=number, length=length)
            found.append(row | dict(lost=largest_piece(gone) / area, loose=share))
    return found


def measure_one(job) -> list[dict]:
    row, label, masks, boxes = job
    cv2.setNumThreads(1)
    seen = [score.read(mask) >= 127.5 for mask in masks]
    about = {k: row[k] for k in ("id", "source", "group", "birds", *KINDS)}
    birds = judge(score.read(label), seen, row["complete"], boxes)
    return [about | bird for bird in birds]


KINDS = ("occluded", "branches", "water", "neighbour", "cut_off")


def measure(args):
    boxes = {row["id"]: row["boxes"] for row in score.jsonl(args.boxes)}
    labels = args.data / args.part / "labels"
    folders = [args.data / "runs" / run / args.part for run in args.runs]
    jobs = [
        (row, str(labels / f"{row['id']}.png"),
         [str(folder / "masks" / f"{row['id']}.png") for folder in folders],
         boxes[row["id"]])
        for row in thin.photos(args.data, args.part).to_dicts()
        if boxes.get(row["id"])  # Without a bird, beaker writes no cutout.
    ]  # fmt: skip
    with ProcessPoolExecutor(args.jobs) as pool:
        found = pool.map(measure_one, jobs, chunksize=8)
        table = pl.DataFrame(
            [r for rows in found for r in rows], infer_schema_length=None
        )
    for k, (run, folder) in enumerate(zip(args.runs, folders)):
        rows = table.filter(pl.col("run") == k).drop("run")
        rows.write_parquet(folder / "pieces.parquet")
        print(run, len(rows), "birds in", rows["id"].n_unique(), "photos", flush=True)


def cells(frames: list[pl.DataFrame], first: int = 0) -> list[list[str]]:
    """A row for each run: every measure, and its difference from the run `first`."""
    draw = score.Groups(frames[0]["group"].to_numpy())
    rows = []
    for k, frame in enumerate(frames):
        row = []
        for name, least in (LOOSE | LOST).items():
            column = name.split(" ")[0]
            mine, base = (
                (f[column] >= least).cast(pl.Float64).fill_null(float("nan")).to_numpy()
                for f in (frame, frames[first])
            )
            text = f"{100 * draw.mean(mine)[0]:.1f}%"
            if k != first:
                point, low, high = (
                    100 * v for v in draw.mean(mine - base, is_change=True)
                )
                text += f" ({point:+.1f}: {low:+.2f} to {high:+.2f})"
            row.append(text)
        rows.append(row)
    return rows


def report(args):
    frames = [
        pl.read_parquet(args.data / "runs" / run / args.part / "pieces.parquet")
        for run in args.runs
    ]
    keys = ["id", "number"]
    if any(not frame.select(keys).equals(frames[0].select(keys)) for frame in frames):
        raise SystemExit("the runs have different birds")
    heads = [*LOOSE, *LOST]
    named = [f"`{run}`" for run in args.runs]
    first = frames[0]
    print(
        f"{len(first)} birds in {first['id'].n_unique()} photos;"
        f" {first['loose'].count()} in photos where all birds have an outline.\n"
    )
    for against in range(len(frames)) if args.pairs else [0]:
        rows = cells(frames, against)
        print(f"Differences from {named[against]}, in percentage points:\n")
        print(score.table(["", *heads], [[n, *row] for n, row in zip(named, rows)]))
        print()
    if args.kinds:
        rows = []
        length = pl.col("length")
        kinds = {
            **{f"source {s}": pl.col("source") == s for s in sorted(first["source"].unique())},
            "one bird": pl.col("birds") == 1,
            "several birds": pl.col("birds") > 1,
            "up to 100 pixels long": length <= 100,
            "101 to 300 pixels": (length > 100) & (length <= 300),
            "over 300 pixels": length > 300,
            **{kind: pl.col(kind).cast(pl.Boolean) for kind in KINDS},
        }  # fmt: skip
        for kind, chosen in kinds.items():
            few = [frame.filter(chosen) for frame in frames]
            if len(few[0]) < 50:
                continue
            for name, row in zip(named[1:], cells(few)[1:]):
                rows.append([f"{kind} ({len(few[0])})", name, *row])
        print(score.table(["Birds", "", *heads], rows))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("what", choices=("measure", "report"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--part", default="dev")
    parser.add_argument("--boxes", type=Path, help="JSON lines with the detected boxes")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--pairs", action="store_true", help="compare all runs")
    parser.add_argument("--kinds", action="store_true", help="also by kind of photo")
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    measure(args) if args.what == "measure" else report(args)


if __name__ == "__main__":
    main()
