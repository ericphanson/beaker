# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.2", "pandas==3.0.3", "pyarrow==25.0.0", "torch==2.16.0", "opencv-python-headless==4.13.0.92"]
# ///
"""Compares detectors on the same photos, from the tables of detect.py.

    uv run compare_detectors.py DATA TABLES FIRST OTHER... --set dev|test --out OUT.json

DATA is the directory of the detector's training data (models/detector/training/README.md). FIRST and OTHER are names of detectors, and all changes are
in comparison with FIRST. Recall is the mean over eight rates of false positives, as in models/detector/training/dev.py. The intervals come from random
samples of the photographers. Where a photographer is unknown, as for all photos of flocks, each photo counts as one of its own, so these
intervals may be too narrow."""

import argparse
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path += [
    str(ROOT / "models/detector" / name) for name in ("training", "evaluation/small")
]

import metrics
import teachers
from data import Labels
from val2 import photos as second_set

RATES = np.geomspace(0.05, 0.3, 8)  # false positives per photo
MOST = 5  # false positives that count in one photo
DRAWS, DRAWS_OF_PARTS = 1000, 200
BOX = ["x0", "y0", "x1", "y1"]
PARTS = {  # name in metrics.py, and the factor for percent
    "heads, AP50": ("head AP50", 100),
    "eyes within 0.1 heads": ("eye within 0.1 head", 100),
    "beaks within 0.1 heads": ("beak within 0.1 head", 100),
    "direction of the body, median error": ("body direction, median error in degrees", 1),
    "direction of the head, median error": ("head direction, median error in degrees", 1),
    "direction of the body within 30 degrees": ("body direction within 30 degrees", 100),
    "direction of the head within 30 degrees": ("head direction within 30 degrees", 100),
}  # fmt: skip


def in_processes(work, count: int) -> list:
    """work(0), work(1), ..., in processes that share the memory of this one."""
    global WORK
    WORK = work
    with get_context("fork").Pool() as pool:
        return pool.map(one_of_the_work, range(count), chunksize=4)


def one_of_the_work(k: int):
    return WORK(k)


def test_photos(data: Path) -> list[dict]:
    """The photos of test2 and those of the test part of the detector's data, like teachers.photos."""
    found = []
    for r in pd.read_parquet(data / "test.parquet").itertuples():
        size = np.array([r.width, r.height] * 2, float)
        birds = np.asarray(r.classes, int) == 0
        unclear = np.isin(np.asarray(r.ignore_classes, int), (0, -1))
        found.append(
            {
                "id": r.id,
                "set": f"pack {r.source}",
                "birds": np.reshape(r.boxes, (-1, 4))[birds] / size,
                "skip": np.reshape(r.ignore, (-1, 4))[unclear] / size,
                "whole": True,
            }
        )
    folder = ROOT / "models/detector/evaluation"
    files = pd.read_parquet(folder / "files.parquet")
    files = files[(files.split == "test2") & (files.source != "commons")]
    labels = pd.read_parquet(folder / "labels.parquet")
    judged = pd.read_csv(folder / "judged.csv", dtype=str, keep_default_na=False)
    for key, truth in teachers.truths(files, labels, judged).items():
        size = np.array([truth.photo["width"], truth.photo["height"]] * 2, float)
        found.append(
            {
                "id": key,
                "set": truth.photo["source"],
                "birds": truth.birds[~truth.skip] / size,
                "skip": truth.birds[truth.skip] / size,
                "whole": truth.birds_complete,
            }
        )
    return found


def folder_of(photo: dict, part: str) -> str:
    if part == "val2":
        return "val2"
    if part == "test":
        return "pack" if photo["set"].startswith("pack ") else "test2"
    return "flocks" if photo["set"] == "flocks" else "photos"


def groups_of(birds: pd.DataFrame, part: str) -> dict[str, np.ndarray]:
    if part == "val2":
        names = ("val2 everyday", "val2 nature")
        return {name: (birds.set == name).to_numpy() for name in names}
    own = ~birds.set.str.startswith("pack ") & (birds.set != "flocks")
    flocks = (
        ("flocks", "flocks") if part == "dev" else ("flocks of the pack", "pack flocks")
    )
    groups = {
        "evaluation photos": own,
        "of these, 10% or larger": own & (birds["size"] >= 0.1),
        flocks[0]: birds.set == flocks[1],
    }
    return {name: rows.to_numpy() for name, rows in groups.items()}


def fits(photos: list[dict], boxes: pd.DataFrame) -> np.ndarray:
    """For each labeled bird, the IoU of its best box, and whether the size is right to within 20%."""
    by_photo = dict(tuple(boxes[boxes.score >= 0.3].groupby("id")))
    rows = []
    for photo in photos:
        birds, near = photo["birds"], by_photo.get(photo["id"])
        if near is None or not len(birds):
            rows += [(np.nan, np.nan)] * len(birds)
            continue
        near = near[BOX].to_numpy()
        both = teachers.iou(birds, near)
        best = near[both.argmax(1)]
        sizes = [
            np.sqrt((box[:, 2:] - box[:, :2]).prod(1)).clip(1e-6)
            for box in (best, birds)
        ]
        right = abs(np.log(sizes[0] / sizes[1])) < np.log(1.2)
        for overlap, is_right in zip(both.max(1), right):
            rows.append(
                (overlap, float(is_right)) if overlap >= 0.5 else (np.nan, np.nan)
            )
    return np.array(rows).reshape(-1, 2)


def mean(values: np.ndarray, weights: np.ndarray) -> float:
    good = ~np.isnan(values)
    total = weights[good].sum()
    return float((values[good] * weights[good]).sum() / total) if total else np.nan


class Report:
    def __init__(self, names: list[str]):
        self.names, self.result = names, {}

    def add(self, title: str, values: np.ndarray, draws: np.ndarray) -> None:
        """`values` has a number for each detector, and `draws` the same for random samples."""
        entry = {}
        for k, name in enumerate(self.names):
            apart = np.nanpercentile(draws[:, k] - draws[:, 0], [2.5, 97.5])
            entry[name] = {
                "value": round(float(values[k]), 2),
                "change": round(float(values[k] - values[0]), 2),
                "interval": [round(float(v), 2) for v in apart],
            }
            print(title, name, entry[name])
        self.result[title] = entry


def birds_found(
    report: Report, tables: dict, photos: list[dict], part: str, person: dict
) -> None:
    order = {photo["id"]: k for k, photo in enumerate(photos)}
    owner = pd.factorize(
        pd.Series([person.get(photo["id"], photo["id"]) for photo in photos])
    )[0]
    whole = np.array([photo["whole"] for photo in photos], float)
    detectors = []
    for name in report.names:
        table = tables[name]
        table = table[
            ((table.folder == "val2") == (part == "val2")) & (table.kind == 0)
        ]
        boxes = table[table.id.isin(order)]
        birds, wrong = teachers.results(photos, boxes)
        wrong = wrong.sort_values("score", ascending=False)
        counted = wrong[wrong.groupby("id").cumcount() < MOST]
        fit = fits(photos, boxes)
        detectors.append(
            {
                "photo": birds.id.map(order).to_numpy(),
                "score": birds.score.to_numpy(),
                "groups": groups_of(birds, part),
                "iou": fit[:, 0],
                "size": fit[:, 1],
                "counted": counted.id.map(order).to_numpy(),
                "limits": np.append(counted.score.to_numpy(), 0.0),
                "sure": wrong[wrong.score >= 0.5].id.map(order).to_numpy(),
            }
        )

    def measures(draw: int) -> list[dict[str, float]]:
        """With all photos for 0, otherwise with a random sample of the photographers."""
        count = owner.max() + 1
        times = np.ones(count)
        if draw:
            chosen = np.random.default_rng(draw).integers(0, count, count)
            times = np.bincount(chosen, minlength=count).astype(float)
        weights = times[owner]
        rows = []
        for d in detectors:
            allowed = np.searchsorted(
                np.cumsum(weights[d["counted"]]), RATES * (weights @ whole)
            )
            limits = np.sort(d["limits"][np.minimum(allowed, len(d["limits"]) - 1)])
            hits = np.searchsorted(limits, d["score"], side="left") / len(RATES)
            row = {}
            for group, rows_of in d["groups"].items():
                own = weights[d["photo"][rows_of]]
                for title, values in {
                    "mean recall at equal false positives": hits,
                    "birds found at 0.5": (d["score"] >= 0.5).astype(float),
                    "mean IoU of the boxes": d["iou"],
                    "box size within 20%": d["size"],
                }.items():
                    row[f"{part}: {title}, {group}"] = 100 * mean(values[rows_of], own)
            wrong = weights[d["sure"]].sum() / (weights @ whole)
            row[f"{part}: false boxes per 100 photos at 0.5"] = 100 * wrong
            rows.append(row)
        return rows

    draws = in_processes(measures, DRAWS + 1)
    for title in draws[0][0]:
        values = np.array([[row[title] for row in rows] for rows in draws])
        report.add(title, values[0], values[1:])


def parts_found(report: Report, tables: dict, data: Path, part: str, seen: set) -> None:
    """Heads, eyes, beaks and directions, on the photos of CUB-200-2011."""
    file, folder = (
        ("test.parquet", "pack") if part == "test" else ("train-parts.parquet", "photos")
    )  # fmt: skip
    truth = pd.read_parquet(data / file)
    truth = truth[(truth.split == part) & (truth.source == "cub")]
    truth = truth[[(folder, key) in seen for key in truth.id]]
    answers = {}
    for name in report.names:
        table = tables[name]
        by_photo = dict(tuple(table[table.folder == folder].groupby("id")))
        answers[name] = []
        for r in truth.itertuples():
            found = by_photo.get(r.id, table[:0])
            answers[name].append(
                {
                    "boxes": found[BOX].to_numpy() * ([r.width, r.height] * 2),
                    "scores": found.score.to_numpy(),
                    "classes": found.kind.to_numpy(),
                    "angles": found.angle.to_numpy(),
                    "labels": Labels(
                        r.boxes, r.classes, r.orient, r.ignore, r.ignore_classes
                    ),
                    "width": r.width,
                    "height": r.height,
                }
            )
    limits = [metrics.best_threshold(answers[report.names[0]], k) for k in range(4)]

    def measures(draw: int) -> list[list[float]]:
        count = len(truth)
        chosen = np.random.default_rng(draw - 1).integers(0, count, count) if draw else range(count)  # fmt: skip
        rows = []
        for name in report.names:
            found = metrics.parts_report([answers[name][k] for k in chosen], limits)
            rows.append([factor * found[key] for key, factor in PARTS.values()])
        return rows

    draws = np.array(in_processes(measures, DRAWS_OF_PARTS + 1))
    for k, title in enumerate(PARTS):
        report.add(f"CUB {part}: {title}", draws[0, :, k], draws[1:, :, k])


def poses_and_habitats(report: Report, tables: dict, habitats: dict) -> None:
    """How many of the birds of the first detector keep their pose, and how many photos their habitat."""
    first, *others = report.names
    key = ["folder", "id"]
    birds = tables[first][(tables[first].kind == 0) & (tables[first].score >= 0.5)]
    for name in others:
        table = tables[name][(tables[name].kind == 0) & (tables[name].score >= 0.2)]
        by_photo = dict(tuple(table.groupby(key)))
        same, turns = [], []
        for photo, ours in birds.groupby(key):
            theirs = by_photo.get(photo)
            if theirs is None:
                continue
            both = teachers.iou(ours[BOX].to_numpy(), theirs[BOX].to_numpy())
            match, good = both.argmax(1), both.max(1) >= 0.5
            same += list((ours.pose.to_numpy() == theirs.pose.to_numpy()[match])[good])
            turn = (ours.angle.to_numpy() - theirs.angle.to_numpy()[match])[good]
            turns += list(np.degrees(abs(np.arctan2(np.sin(turn), np.cos(turn)))))
        pair = habitats[first].merge(habitats[name], on=key)
        entry = {
            "birds": len(same),
            "pose": round(100 * float(np.mean(same)), 2),
            "median_turn": round(float(np.median(turns)), 2),
            "turn_90": round(float(np.percentile(turns, 90)), 2),
            "habitat": round(100 * float((pair.habitat_x == pair.habitat_y).mean()), 2),
        }
        print(f"same as {first}: {name}", entry)
        report.result[f"same as {first}: {name}"] = entry


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("data", type=Path)
    parser.add_argument("tables", type=Path)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--set", choices=["dev", "test"], default="dev")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    tables = {n: pd.read_parquet(args.tables / f"{n}.parquet") for n in args.names}
    habitats = {
        n: pd.read_parquet(args.tables / f"{n}-habitat.parquet") for n in args.names
    }
    first = habitats[args.names[0]]
    seen = set(zip(first.folder, first.id))
    files = pd.read_parquet(ROOT / "models/detector/evaluation/files.parquet")
    person = dict(zip(files.id, files.source + files.group.astype(str)))
    if args.set == "test":
        sets = {"test": test_photos(args.data)}
    else:
        sets = {
            "dev": teachers.photos(args.data),
            "val2": second_set(args.data / "val2"),
        }
    report = Report(args.names)
    for part, photos in sets.items():
        photos = [p for p in photos if (folder_of(p, part), p["id"]) in seen]
        if photos:
            birds_found(report, tables, photos, part, person)
    parts_found(report, tables, args.data, args.set, seen)
    poses_and_habitats(report, tables, habitats)
    if args.out:
        args.out.write_text(json.dumps(report.result, indent=1) + "\n")


if __name__ == "__main__":
    main()
