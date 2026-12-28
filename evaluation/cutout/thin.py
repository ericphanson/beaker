# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "opencv-python-headless>=4.10", "polars>=1.17", "scipy>=1.14"]
# ///
"""Do cutouts keep legs, beaks and tails? The failure rate cannot tell, as they are a few percent of a bird's area.

    thin.py measure --data DATA --part dev RUN [RUN ...]    reads DATA/runs/RUN/PART/masks, writes thin.parquet
    thin.py report --data DATA --part dev RUN [RUN ...]     compares every run with the first one

A thin part is what an opening with a disk removes from a bird's outline, if it stands out from the rest of the bird by
at least 4% of the bird's length. The disk is 4% of the bird's length wide. A pixel of a thin part is kept if the cutout
has a pixel within 0.5% of the bird's length (at least one pixel) of it, because outlines are not more precise than that.

- `kept`: the share of a bird's thin pixels that the cutout keeps.
- `lost`: a thin part that is 8% of the bird's length or longer has less than half of its pixels in the cutout.
- `legs`: the same for the thin parts whose middle is in the lowest third of the bird's box, which are mostly legs.
- `added`: thin parts of the cutout that lie farther than 2% of the bird's length from every bird, in percent of the
  birds' area, and `extra`: one of them is 8% of the bird's length or longer.

Birds count from a length of 150 pixels on, if the detector found them. A bird behind twigs or grass that cut its outline
into strips does not count: its thin parts are neither legs nor beaks. Photos count for `added` only if all their birds
have outlines.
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

LEAST = 150  # pixels
WIDTH, OUT, LONG = 0.04, 0.04, 0.08  # of the bird's length
SLACK, NEAR = 0.005, score.BAND


def disk(across: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (across | 1, across | 1))


def distance_to(shape: np.ndarray) -> np.ndarray:
    if not shape.any():
        return np.full(shape.shape, 1e6, np.float32)
    return cv2.distanceTransform(
        (~shape).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
    )


def thin_parts(shape: np.ndarray, length: int) -> list[tuple[np.ndarray, float]]:
    """The thin parts of a shape, each with how far it stands out, in units of `length`."""
    solid = shape.astype(np.uint8)
    solid = cv2.morphologyEx(solid, cv2.MORPH_OPEN, disk(round(WIDTH * length))) > 0
    if not solid.any():
        return []
    away = distance_to(solid) / length
    count, numbers = cv2.connectedComponents(
        (shape & ~solid).astype(np.uint8), connectivity=8
    )
    parts = []
    for k in range(1, count):
        part = numbers == k
        reach = float(away[part].max())
        if reach >= OUT:
            parts.append((part, reach))
    return parts


def judge(label: np.ndarray, alpha: np.ndarray, complete: bool, boxes) -> list[dict]:
    """A row for each bird that is large enough and has been detected."""
    seen = alpha >= 127.5
    known = label == score.BOX_ONLY
    rows, inside = [], np.zeros(label.shape, bool)
    for x1, y1, x2, y2, *_ in boxes:
        inside[
            max(int(y1), 0) : int(np.ceil(y2)), max(int(x1), 0) : int(np.ceil(x2))
        ] = True
    numbers = sorted(set(np.unique(label).tolist()) - {0, score.BOX_ONLY, score.OPEN})
    birds = np.isin(label, numbers)
    open_ = label == score.OPEN
    for number in numbers:
        shape = label == number
        x0, y0, x1, y1 = score.box_of(shape)
        length = max(x1 - x0, y1 - y0)
        if length < LEAST or inside[shape].mean() < 0.5:
            continue
        room = round(0.1 * length)
        window = np.s_[max(y0 - room, 0) : y1 + room, max(x0 - room, 0) : x1 + room]
        slack = max(1, round(SLACK * length))
        close = cv2.dilate(seen[window].astype(np.uint8), disk(2 * slack + 1)) > 0
        solid = cv2.morphologyEx(
            shape[window].astype(np.uint8), cv2.MORPH_OPEN, disk(round(WIDTH * length))
        )
        pieces = cv2.connectedComponentsWithStats(solid)[2][1:, cv2.CC_STAT_AREA]
        if (
            not len(pieces)
            or pieces.max() < 0.8 * pieces.sum()
            or pieces.sum() < 0.65 * shape.sum()
        ):
            continue
        row = dict(number=number, length=length, there=float(seen[shape].mean()))
        parts = thin_parts(shape[window], length)
        pixels = sum(int(part.sum()) for part, _ in parts)
        row |= dict(thin=pixels, area=int(shape.sum()), parts=len(parts))
        row["kept"] = (
            sum(int(close[p].sum()) for p, _ in parts) / pixels if parts else None
        )
        long = [float(close[p].mean()) for p, reach in parts if reach >= LONG]
        row["lost"] = min(long) < 0.5 if long else None
        floor = y1 - (y1 - y0) / 3 - window[0].start
        low = [
            float(close[p].mean())
            for p, reach in parts
            if reach >= LONG and p.nonzero()[0].mean() > floor
        ]
        row["legs"] = min(low) < 0.5 if low else None
        if complete:
            rest = ~birds[window] & ~known[window] & ~open_[window]
            far = distance_to(birds[window]) > max(score.LEAST_BAND, NEAR * length)
            more, extra = 0, False
            # What stands out of the cutout, and thin pieces apart from the bird
            around = seen[window]
            for part, reach in thin_parts(around, length):
                beyond = part & far & rest
                more += int(beyond.sum())
                extra |= bool(beyond.any()) and span(beyond) >= LONG * length
            row |= dict(added=100 * more / int(shape.sum()), extra=extra)
        else:
            row |= dict(added=None, extra=None)
        rows.append(row)
    return rows


def span(shape: np.ndarray) -> int:
    """The longer side of the largest piece."""
    stats = cv2.connectedComponentsWithStats(shape.astype(np.uint8))[2][1:]
    return (
        int(stats[:, [cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT]].max(1).max())
        if len(stats)
        else 0
    )


def measure_one(job) -> list[dict]:
    row, label, mask, boxes = job
    if not Path(mask).exists():
        return []
    cv2.setNumThreads(1)
    found = judge(score.read(label), score.read(mask), row["complete"], boxes)
    return [
        dict(id=row["id"], source=row["source"], group=row["group"]) | bird
        for bird in found
    ]


def photos(data: Path, part: str) -> pl.DataFrame:
    files = score.listed(part).filter(pl.col("birds") > 0)
    for name in (part, f"{part}-food"):
        checked = score.HERE / "checks" / f"{name}.csv"
        if checked.exists():
            rejected = pl.read_csv(checked).filter("rejected")
            files = files.filter(~pl.col("id").is_in(rejected["id"].implode()))
    return files.sort("id")


def measure(args):
    boxes = {row["id"]: row["boxes"] for row in score.jsonl(args.boxes)}
    files = photos(args.data, args.part).to_dicts()
    labels = args.data / args.part / "labels"
    with ProcessPoolExecutor(args.jobs) as pool:
        for run in args.runs:
            folder = args.data / "runs" / run / args.part
            jobs = [
                (row, str(labels / f"{row['id']}.png"), str(folder / "masks" / f"{row['id']}.png"),
                 boxes.get(row["id"], []))
                for row in files
            ]  # fmt: skip
            rows = [
                bird
                for birds in pool.map(measure_one, jobs, chunksize=16)
                for bird in birds
            ]
            pl.DataFrame(rows, infer_schema_length=None).write_parquet(
                folder / "thin.parquet"
            )
            print(run, len(rows), "birds", flush=True)


def report(args):
    frames = {}
    for run in args.runs:
        frames[run] = pl.read_parquet(
            args.data / "runs" / run / args.part / "thin.parquet"
        )
        if args.source:
            frames[run] = frames[run].filter(pl.col("source") == args.source)
    first = next(iter(frames.values()))
    keys = ["id", "number"]
    for run, frame in frames.items():
        frames[run] = frame = first.select(keys).join(
            frame, on=keys, how="left", maintain_order="left"
        )
        if len(frame) != len(first) or frame["length"].null_count():
            raise SystemExit(f"{run} has other birds")
    draw = score.Groups(first["group"].to_numpy())
    columns = dict(
        kept="thin pixels kept",
        lost="birds that lost a part",
        legs="birds that lost a leg",
        added="added",
        extra="birds with an extra part",
    )
    counts = [f"{first[name].count()} birds" for name in columns]
    rows = []
    for run, frame in frames.items():
        cells = []
        for name in columns:
            mine, base = (
                f[name].cast(pl.Float64).fill_null(float("nan")).to_numpy()
                for f in (frame, first)
            )
            scale = 1 if name == "added" else 100
            text = "{:.1f}%" if scale == 100 else "{:.2f}%"
            cells.append(text.format(scale * draw.mean(mine)[0]))
            if frame is not first:
                point, low, high = (
                    scale * v for v in draw.mean(mine - base, is_change=True)
                )
                cells[-1] += (
                    f" ({point:+.1f}: {low:+.1f} to {high:+.1f})"
                    if scale == 100
                    else f" ({point:+.2f}: {low:+.2f} to {high:+.2f})"
                )
        rows.append([f"`{run}`", *cells])
    print(
        score.table(
            ["", *(f"{text}, {n}" for text, n in zip(columns.values(), counts))], rows
        )
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("what", choices=("measure", "report"))
    parser.add_argument(
        "--data", type=Path, default=score.DATA if hasattr(score, "DATA") else None
    )
    parser.add_argument("--part", default="dev")
    parser.add_argument("--boxes", type=Path, help="JSON lines with the detected boxes")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--source", help="report only on photos of this source")
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    measure(args) if args.what == "measure" else report(args)


if __name__ == "__main__":
    main()
