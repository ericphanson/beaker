"""Choose the numbers for export.py by the rules of ../../evaluation/detector/PLAN-small.md.

    python choose.py --data DIR NAME ...        reads dev-NAME.parquet and val2-NAME.parquet, and dev-now and val2-now

The tables are those of dev.py, with the scores that the network gives: without --others and --birds of export.py. `now` is
the present detector. No more than five false boxes of a photo count.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(HERE.parent),
    str(HERE.parents[1] / "evaluation" / "detector" / "small"),
]
import dev  # noqa: E402
import metrics  # noqa: E402
import teachers  # noqa: E402
from data import CLASSES, Labels  # noqa: E402
from val2 import photos as second  # noqa: E402

OTHERS = (0, 0.25, 0.5, 0.75, 1)


def false_boxes(wrong: pd.DataFrame) -> np.ndarray:
    """The scores of the false boxes that count, from high to low."""
    wrong = wrong.sort_values("score", ascending=False)
    return wrong.score[wrong.groupby("id").cumcount() < dev.MOST].to_numpy()


def birds(found: pd.DataFrame, others: float) -> pd.DataFrame:
    found = found[found.kind == 0].copy()
    found["score"] *= 1 - others * found.other
    return found


def at_present(photos: list[dict], now: pd.DataFrame, new: pd.DataFrame, limit: float):
    """The birds with their scores, and the threshold that gives as many false boxes as the present detector at `limit`."""
    many = (false_boxes(teachers.results(photos, birds(now, 0))[1]) >= limit).sum()
    seen, wrong = teachers.results(photos, new)
    return seen, false_boxes(wrong)[many - 1 : many + 1].mean(), many


def part_thresholds(found: pd.DataFrame, data: Path) -> list[float]:
    """Those with the best F1 on the validation photos of CUB, for all classes."""
    pack = pd.read_parquet(data / "train-parts.parquet")
    pack = pack[(pack.split == "dev") & (pack.source == "cub")]
    by_photo, photos = dict(tuple(found.groupby("id"))), []
    for r in pack.itertuples():
        mine, size = by_photo.get(r.id, found[:0]), [r.width, r.height] * 2
        labels = Labels(r.boxes, r.classes, r.orient, r.ignore, r.ignore_classes)
        boxes = mine[["x0", "y0", "x1", "y1"]].to_numpy() * size
        photos.append(
            {
                "boxes": boxes,
                "scores": mine.score.to_numpy(),
                "classes": mine.kind.to_numpy(),
                "labels": labels,
            }
        )
    return [round(metrics.best_threshold(photos, k), 2) for k in range(len(CLASSES))]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("names", nargs="+", metavar="NAME")
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    first, more = teachers.photos(args.data), second(args.data / "val2")
    read = lambda part, name: pd.read_parquet(args.data / f"{part}-{name}.parquet")  # noqa: E731
    for name in args.names:
        print(name)
        best = {}
        for others in OTHERS:
            new = birds(read("dev", name), others)
            seen, limit, many = at_present(first, read("dev", "now"), new, 0.5)
            own = ~seen.set.str.startswith("pack ") & (seen.set != "flocks")
            hit, small = seen.score > limit, seen["size"] < 0.1
            groups = own & small, own & ~small, seen.set == "flocks"
            line = [100 * hit[g].mean() for g in groups]
            best[others] = np.mean(line)
            print(
                f"  --others {others}: {best[others]:.2f} (small {line[0]:.1f}, large {line[1]:.1f}, flocks {line[2]:.1f})"
                f" at {limit:.3f}, with {many} false boxes on dev"
            )
        others = max(best, key=best.get)
        new, limits = birds(read("val2", name), others), []
        for goal in (0.5, 0.7):
            seen, limit, many = at_present(more, read("val2", "now"), new, goal)
            limits.append(limit)
            found = 100 * (seen.score > limit).groupby(seen.set).mean()
            present = teachers.results(more, birds(read("val2", "now"), 0))[0]
            before = 100 * (present.score >= goal).groupby(present.set).mean()
            print(
                f"  second set, {many} false boxes at {limit:.3f}: finds {found.mean():.2f}, the present detector {before.mean():.2f}"
            )
        parts = part_thresholds(read("dev", name), args.data)
        print(
            f"  --others {others} --birds {limits[0]:.3f} {limits[1]:.3f} --thresholds 0.5",
            *parts[1:],
        )


if __name__ == "__main__":
    main()
