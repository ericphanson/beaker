# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "opencv-python-headless", "pandas", "pyarrow", "scipy"]
# ///
"""Judge the photos in which a detector reports birds that have no label, so that no detector is punished for finding them.

    uv run evaluation/detector/disagree.py make --data DIR --part dev NAME NAME [--limit 6]
    uv run evaluation/detector/disagree.py collect --data DIR --part dev ANSWERS.csv [SECOND.csv [THIRD.csv]]

NAME is a run of score.py. `make` draws sheets with question 3 of INSTRUCTIONS.md about all photos in which one of the runs has
a false bird and which nobody has judged. The runs are mixed, and nothing shows which one drew an outline. A tenth of the
items comes twice, and there are controls. The questions are:

photo   (Open Images) as in sheets.py: the labeled bird, or one false box of a photo without birds, is outlined
extra   (PASCAL VOC, Doñana) one false box is outlined: at most three of a photo

`collect` adds the answers to judged.csv. A photo with a living bird that has no label no longer counts for false birds, for
any detector.
"""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from score import (
    HERE,
    answers,
    boxes_of,
    compare,
    iou,
    photos_of,
    share_inside,
    truths,
)
from sheets import (
    ITEMS,
    TWICE,
    Item,
    controls,
    draw_sheet,
    judged_row,
    majority,
    read_answers,
    right,
    shuffled,
)

CONTROLS = 5  # of each kind


def disagreements(args) -> tuple[list[Item], pd.DataFrame, pd.DataFrame]:
    files = photos_of(args.part)
    labels = pd.read_parquet(HERE / "labels.parquet")
    labels = labels[labels.id.isin(files.id)]
    judged = pd.read_csv(args.judged, dtype=str, keep_default_na=False)
    asked = set(judged[judged.question.isin(["photo", "whole", "extra"])].id)
    truth = truths(files, labels, judged)
    runs = [
        answers(args.data / "runs" / name / args.part / "plain.jsonl")
        for name in args.runs
    ]
    items = []
    for p in files.itertuples():
        t = truth[p.id]
        if not t.birds_complete or p.id in asked:
            continue
        false = []
        for run in runs:
            said = compare(t, run[p.id])["said"]
            false += [
                [round(float(v), 1) for v in run[p.id].birds[j]]
                for j, row in enumerate(said)
                if row["false"] and row["counts"]
            ]
        if not false:
            continue
        false = shuffled(false, f"boxes {p.id}")
        if p.source == "openimages":  # the labeled bird, and what else there is
            items.append(
                Item("photo", p.id, p.source, [t.birds[0].round(1).tolist()], tag="new")
            )
        elif p.source == "oi-no-bird":
            items.append(Item("photo", p.id, p.source, false[:1], tag="new"))
        else:
            apart = []
            for box in false:
                inside = share_inside(boxes_of(box), t.birds).max(initial=0)
                near = iou(boxes_of(box), boxes_of(apart)).max(initial=0)
                # A piece of a labeled bird is an error, whatever a judge says.
                if inside < 0.5 and near < 0.5:
                    apart.append(box)
            items += [
                Item("photo", p.id, p.source, [box], kind="extra", tag="new")
                for box in apart[:3]
            ]
    return items, files, labels


def folder_of(args) -> tuple[Path, Path]:
    name = hashlib.sha256(f"{args.part} {' '.join(args.runs)}".encode()).hexdigest()
    return args.data / "sheets" / name[:6], args.data / f"key-{args.part}.json"


def make(args) -> None:
    items, files, labels = disagreements(args)
    known = controls(files, labels)["photo"]
    asked = {item.id for item in items}
    chance, few = random.Random("order"), defaultdict(int)
    for item in known:
        few[item.tag] += item.id not in asked
        if item.id not in asked and few[item.tag] <= CONTROLS:
            items.append(item)
    again = chance.sample(items, round(TWICE * len(items)))
    items += [Item(**asdict(item) | {"copy": 1}) for item in again]
    rows = [[] for _ in range(-(-len(items) // ITEMS["photo"]))]
    for item in shuffled(items, "places"):
        free = [r for r in rows if len(r) < ITEMS["photo"]]
        apart = [r for r in free if all(o.id != item.id for o in r)]
        min(apart or free, key=len).append(item)
    folder, key = folder_of(args)
    folder.mkdir(parents=True, exist_ok=True)
    told = []
    for number, row in enumerate(rows, 1):
        sheet = f"{number:03d}"
        cv2.imwrite(
            str(folder / f"{sheet}.jpg"),
            draw_sheet(args.data, sheet, row),
            [cv2.IMWRITE_JPEG_QUALITY, 90],
        )
        for n, item in enumerate(row, 1):
            item.sheet, item.item = sheet, n
            told.append(asdict(item))
    key.write_text(json.dumps(told, indent=0))
    print(
        f"{folder}: {len(rows)} sheets, {len(told)} items, {len(again)} of them twice"
    )


def collect(args) -> None:
    key = json.loads((args.data / f"key-{args.part}.json").read_text())
    judges = [read_answers(path, key, n > 1) for n, path in enumerate(args.answers)]
    known = [k for k in key if k["truth"]]
    for n, judge in enumerate(judges[:2], 1):
        good = sum(right(k, judge[k["sheet"], k["item"]]) for k in known)
        twice = defaultdict(list)
        for k in key:
            twice[k["id"], str(k["boxes"])].append(judge[k["sheet"], k["item"]])
        pairs = [a for a in twice.values() if len(a) == 2]
        same = np.sum([[a == b for a, b in zip(*p, strict=True)] for p in pairs], 0)
        print(
            f"judge {n}: {good} of {len(known)} controls right; of {len(pairs)} items"
        )
        print(f"    twice, {same[0]} got the same kind and {same[1]} the same number")
    rows, open_ = [], []
    for k in key:
        if k["truth"] or k["copy"]:
            continue
        place = k["sheet"], k["item"]
        said = majority([judge[place] for judge in judges if place in judge])
        if said is None:
            open_.append("/".join(map(str, place)))
            continue
        row = judged_row(args.part, k, said)
        if k["kind"] == "extra":
            row |= {"question": "extra", "kind": ""}
        rows.append(row)
    if open_:
        print(f"{len(open_)} items need a third judge: {' '.join(open_)}")
        return
    new, old = (
        pd.DataFrame(rows),
        pd.read_csv(args.judged, dtype=str, keep_default_na=False),
    )
    print(new.groupby(["question", "answer", "more"]).size())
    table = pd.concat([old, new]).drop_duplicates(
        ["part", "id", "question", "kind", "boxes"]
    )
    table.sort_values(["part", "question", "id"], kind="stable").to_csv(
        args.judged, index=False
    )
    print(f"{len(table) - len(old)} answers added to {args.judged}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    draw, take = commands.add_parser("make"), commands.add_parser("collect")
    draw.add_argument("runs", nargs="+")
    take.add_argument("answers", nargs="+", type=Path)
    for command in (draw, take):
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--part", required=True)
        command.add_argument("--judged", type=Path, default=HERE / "judged.csv")
    args = parser.parse_args()
    {"make": make, "collect": collect}[args.command](args)


if __name__ == "__main__":
    main()
