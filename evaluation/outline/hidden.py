# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "opencv-python-headless", "pillow", "polars", "scikit-learn>=1.6"]
# ///
"""Question C of PLAN.md: does the outline tell which birds are cut off or hidden better than the detector's numbers?

    uv run --with-requirements hidden.py python -I hidden.py DATA DETECTED [--draws N]

DATA is the folder of models/cutout/evaluation, with the photos and outlines of its development part and BiRefNet's masks in
runs/after/dev/masks. DETECTED is what `beaker detect --json` printed for those photos.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import polars as pl
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold

HERE = Path(__file__).resolve().parent
ALIKE = (
    0.5  # overlap of the detector's box with the bounds of the outline drawn by people
)
AT_EDGE = 0.01  # of the longer side of the box, as in cutout.rs
MOST = 0.10  # of the other birds flagged
SPLITS, FOLDS = 10, 5
LEVEL = 97.5  # percent, because there are two labels
LABELS = {"cut off": "cut_off", "hidden": "occluded"}


# ── What is known of a bird ──────────────────────────────────


def corners(box: dict) -> np.ndarray:
    return np.array([box[k] for k in ("x1", "y1", "x2", "y2")], float)


def iou(a, b) -> float:
    both = np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])
    both = both.clip(0).prod()
    return both / ((a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - both)


def bounds(mask: np.ndarray) -> np.ndarray:
    rows, columns = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    return np.array([columns[0], rows[0], columns[-1] + 1, rows[-1] + 1], float)


def direction(found) -> list[float]:
    if found is None:
        return [np.nan, np.nan]
    angle = np.radians(found)
    return [np.cos(angle), np.sin(angle)]


def free(bird: dict, width: int, height: int) -> list[float]:
    x0, y0, x1, y1 = box = corners(bird["bbox"])
    w, h = x1 - x0, y1 - y0
    out = [bird["confidence"], np.log(w / h), w * h / (width * height)]
    out += [x0 / w, y0 / h, (width - x1) / w, (height - y1) / h]
    out += direction(bird.get("angle_degrees"))
    head = bird.get("head")
    if not head:
        return [*out, 0, *[np.nan] * 6]
    at = corners(head["bbox"])
    middle = ((at[:2] + at[2:]) / 2 - box[:2]) / (w, h)
    size = np.sqrt((at[2:] - at[:2]).prod() / (w * h))
    return [
        *out,
        1,
        head["confidence"],
        *middle,
        size,
        *direction(head.get("angle_degrees")),
    ]


def shape(opacity: np.ndarray, box: np.ndarray, soft: bool) -> list[float]:
    """What an outline says. `opacity` is that of the whole photo, 0 to 255"""
    mask = (opacity >= 128).astype(np.uint8)
    area = int(mask.sum())
    if not area:
        return [np.nan] * (7 + soft)
    x0, y0, x1, y1 = np.rint(box).astype(int)
    contours, levels = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    outer = [c for c, level in zip(contours, levels[0]) if level[3] < 0]
    points = np.concatenate(outer)[:, 0]
    hull = cv2.contourArea(cv2.convexHull(np.concatenate(outer)))
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    height, width = mask.shape
    x, y = points.T
    at_edge = (x == 0) | (y == 0) | (x == width - 1) | (y == height - 1)
    out = [
        mask[max(y0, 0) : y1, max(x0, 0) : x1].sum() / max((x1 - x0) * (y1 - y0), 1),
        area / max(hull, 1),
        count - 1,
        1 - stats[1:, cv2.CC_STAT_AREA].max() / area,
        len(contours) - len(outer),
        len(points) / np.sqrt(area),
        at_edge.mean(),
    ]
    if soft:
        out.append(((opacity > 12) & (opacity < 243)).sum() / area)
    return out


def birds(data: Path, detected: Path) -> dict:
    files = pl.read_parquet(
        HERE.parents[1] / "models/cutout/evaluation/files.parquet"
    ).filter(
        pl.col("split") == "dev",
        pl.col("birds") == 1,
        pl.col("occluded").is_not_null(),
        pl.col("cut_off").is_not_null(),
    )
    lines = {}
    for line in detected.open():
        row = json.loads(line)
        lines[Path(row["photo"]).stem] = row
    left = {
        "no answer of the detector": 0,
        "no bird": 0,
        "another place": 0,
        "no mask": 0,
    }
    rows = []
    for entry in files.iter_rows(named=True):
        name = entry["id"]
        if name not in lines:
            left["no answer of the detector"] += 1
            continue
        found = lines[name].get("birds") or []
        if not found:
            left["no bird"] += 1
            continue
        bird = max(found, key=lambda b: b["confidence"])
        drawn = np.asarray(Image.open(data / f"dev/labels/{name}.png"))
        drawn = np.where((drawn > 0) & (drawn < 254), 255, 0).astype(np.uint8)
        box = corners(bird["bbox"])
        if iou(box, bounds(drawn > 0)) < ALIKE:
            left["another place"] += 1
            continue
        path = data / f"runs/after/dev/masks/{name}.png"
        if not path.exists():
            left["no mask"] += 1
            continue
        height, width = drawn.shape
        gaps = [box[0], box[1], width - box[2], height - box[3]]
        rows.append(
            {
                "group": entry["group"],
                "cut off": entry["cut_off"],
                "hidden": entry["occluded"],
                "free": free(bird, width, height),
                "BiRefNet": shape(np.asarray(Image.open(path)), box, True),
                "people": shape(drawn, box, False),
                "at the edge": min(gaps) <= AT_EDGE * max(box[2:] - box[:2]),
            }
        )
    print(f"{len(files)} photos, {len(rows)} used; left out: {left}")
    return {key: np.array([row[key] for row in rows]) for key in rows[0]}


# ── The measure ──────────────────────────────────────────────


def ranked(score, truth, weight):
    """Shares of the other birds flagged and of the wanted ones found, limit by limit"""
    order = np.argsort(-score, kind="stable")
    last = np.append(np.diff(score[order]) != 0, True)
    wanted = np.cumsum(weight[order] * truth[order])[last]
    others = np.cumsum(weight[order] * ~truth[order])[last]
    return (
        np.concatenate([[0], others / max(others[-1], 1)]),
        np.concatenate([[0], wanted / max(wanted[-1], 1)]),
    )


def numbers(score, truth, weight) -> np.ndarray:
    """Found on average up to MOST flagged, found at 5% flagged, area under the curve"""
    flagged, found = ranked(score, truth, weight)
    grid = np.linspace(0, MOST, 101)
    at = found[np.searchsorted(flagged, grid + 1e-12, side="right") - 1]
    half = found[np.searchsorted(flagged, 0.05 + 1e-12, side="right") - 1]
    return np.array([at.mean(), half, np.trapezoid(found, flagged)])


def predicted(numbers_, truth, group, split: int) -> np.ndarray:
    """Out of fold"""
    out = np.zeros(len(truth))
    folds = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=split)
    for learn, test in folds.split(numbers_, truth, group):
        forest = RandomForestClassifier(
            500, min_samples_leaf=5, random_state=split, n_jobs=1
        )
        forest.fit(numbers_[learn], truth[learn])
        out[test] = forest.predict_proba(numbers_[test])[:, 1]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("data", type=Path)
    parser.add_argument("detected", type=Path)
    parser.add_argument("--draws", type=int, default=2000)
    options = parser.parse_args()
    cv2.setNumThreads(1)
    table = birds(options.data, options.detected)
    group = np.unique(table["group"], return_inverse=True)[1]
    inputs = {
        "free": table["free"],
        "free and BiRefNet's outline": np.hstack([table["free"], table["BiRefNet"]]),
        "free and people's outline": np.hstack([table["free"], table["people"]]),
        "BiRefNet's outline alone": table["BiRefNet"],
    }
    draws = [np.ones(len(group))]
    rng = np.random.default_rng(0)
    for _ in range(options.draws):
        times = np.bincount(
            rng.integers(group.max() + 1, size=group.max() + 1),
            minlength=group.max() + 1,
        )
        draws.append(times[group].astype(float))
    saved = []
    for label in LABELS:
        truth = table[label].astype(bool)
        print(
            f"\n## {label}: {truth.sum()} of {len(truth)}, {group.max() + 1} photographers\n"
        )
        print(
            "| Input | Found, averaged up to 10% flagged | More than free | Found at 5% flagged | Area under the curve |"
        )
        print("|---|---|---|---|---|")
        results = {}
        for name, values in inputs.items():
            scores = [predicted(values, truth, group, s) for s in range(SPLITS)]
            results[name] = np.array(
                [np.mean([numbers(s, truth, w) for s in scores], 0) for w in draws]
            )
        for name, r in results.items():
            more = r[:, 0] - results["free"][:, 0]
            wide = (50 - LEVEL / 2, 50 + LEVEL / 2)
            ends = np.percentile(r[1:], (2.5, 97.5), axis=0).T
            low, high = np.percentile(more[1:], wide)
            cells = [
                f"{100 * v:.1f}% ({100 * a:.1f} to {100 * b:.1f})"
                for v, (a, b) in zip(r[0], ends)
            ]
            ahead = (
                ""
                if name == "free"
                else f"{100 * more[0]:+.1f} ({100 * low:.1f} to {100 * high:.1f})"
            )
            print(f"| {name} | {cells[0]} | {ahead} | {cells[1]} | {cells[2]} |")
            saved.append(
                [label, int(truth.sum()), len(truth), name]
                + [
                    f"{v:.4f}"
                    for v in (r[0, 0], *ends[0], more[0], low, high, *r[0, 1:])
                ]
            )
        edge = table["at the edge"].astype(bool)
        print(f"\nThe box ends at an edge of the photo: {(edge & truth).sum() / truth.sum():.1%} of the {label}, "
              f"{(edge & ~truth).sum() / (~truth).sum():.1%} of the others")  # fmt: skip
        more = results["free and BiRefNet's outline"][:, 0] - results["free"][:, 0]
        low = np.percentile(more[1:], 50 - LEVEL / 2)
        print(
            "Verdict:",
            "worth building" if more[0] >= 0.05 and low > 0 else "not worth building",
        )
    with (HERE / "results/hidden.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            "label birds photos input found low high more more_low more_high found_at_5 auc".split()
        )
        out.writerows(saved)


if __name__ == "__main__":
    main()
