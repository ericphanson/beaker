#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.2", "pandas==2.3.3", "pyarrow==22.0.0"]
# ///
"""Choose the thresholds of the small detector for poses and habitats, by the rule at the end of ../PLAN-small.md.

    scenes.py LABELS FOUND.jsonl [--split calibration|test] [--without FILE] [--thresholds POSE FLYING HABITAT]

LABELS is `labels.parquet` of models/detector/evaluation/pose. FOUND has the records of `beaker detect --json` for its part R, with a copy
of the model whose three thresholds are 0. Without `--thresholds`, the script chooses them on these photos. It prints how
often answers are shown and right with these thresholds and those of version 2.1.0. `--without` has photos to leave out.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

VERSION_2 = (0.589, 0.61, 0.464)


def names() -> dict[str, str]:
    """The name in beaker of each pose and habitat in the labels. archive/detector_v2/heads.py has them, but needs PyTorch."""
    code = (Path(__file__).parents[4] / "archive/detector_v2/heads.py").read_text()
    groups, renamed = (
        dict(
            re.findall(
                r'"(\w+)": "(\w+)"',
                re.search(rf"^{k} = {{(.*?)^}}", code, re.DOTALL | re.MULTILINE)[1],
            )
        )
        for k in ("GROUPS", "NAMES")
    )
    return renamed | {k: renamed.get(v, v) for k, v in groups.items()}


def lowest(right: np.ndarray, sure: np.ndarray, bar: float) -> float:
    """The lowest threshold at which this share of the answers above it is right."""
    order = np.argsort(-sure, kind="stable")
    precision = np.cumsum(right[order]) / np.arange(1, len(order) + 1)
    enough = np.flatnonzero((precision >= bar) & (sure[order] > 0))
    return round(float(sure[order][enough.max()]), 3)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("labels", type=Path)
    parser.add_argument("found", type=Path)
    parser.add_argument("--split", default="calibration")
    parser.add_argument("--without", type=Path)
    parser.add_argument("--thresholds", nargs=3, type=float)
    args = parser.parse_args()
    labels = pd.read_parquet(args.labels)
    labels = labels[(labels.split == args.split) & (labels.part == "R")].set_index(
        "item"
    )
    records = {Path(r["photo"]).stem: r for r in map(json.loads, args.found.open())}
    assert set(records) == set(labels.index)

    found = [records[item] for item in labels.index]
    poses = [(r.get("birds") or [{}])[0].get("pose") for r in found]
    habitats = [r.get("habitat") for r in found]
    name_of = names()

    def told(answers: list[dict | None]) -> tuple[np.ndarray, np.ndarray]:
        name = np.array([a["name"] if a else "-" for a in answers])
        return name, np.array([a["confidence"] if a else 0 for a in answers])

    def called(labels: pd.Series) -> np.ndarray:
        return labels.map(lambda label: name_of.get(label, label)).to_numpy()

    pose, sure = told(poses)
    pose_right = (pose == called(labels.perch)) & (pose != "-")
    habitat, habitat_sure = told(habitats)
    habitat_right = habitat == called(labels.habitat)
    habitat_right |= habitat == called(labels.habitat_alt.fillna(""))
    habitat_right &= habitat != "-"
    flying = pose == "flying"
    chosen = args.thresholds
    if not chosen:
        flight = lowest(pose_right[flying], sure[flying], 0.96)
        rest = lowest(pose_right, np.where(flying & (sure < flight), 0, sure), 0.94)
        chosen = (rest, max(flight, rest), lowest(habitat_right, habitat_sure, 0.87))
    print("Thresholds for a pose, for `flying` and for a habitat:", *chosen)

    parts = {"all": np.ones(len(labels), bool)}
    if args.without:
        parts["without some"] = ~labels.index.isin(args.without.read_text().split())
    print(
        "| Thresholds | Photos | n | | Shown, % | Right, of those shown, % | Shown and right, % |"
    )
    print("|---|---|---|---|---|---|---|")
    for title, (rest, flight, place) in (
        ("version 2.1.0", VERSION_2),
        ("chosen", chosen),
    ):
        shown_pose = (sure > 0) & (sure >= np.where(flying, flight, rest))
        shown_habitat = (habitat_sure > 0) & (habitat_sure >= place)
        for part, rows in parts.items():
            for what, shown, right in (
                ("Pose", shown_pose, pose_right),
                ("Flying", shown_pose & flying, pose_right),
                ("Habitat", shown_habitat, habitat_right),
            ):
                both = shown & right
                numbers = [
                    shown[rows].mean(),
                    both[rows].sum() / shown[rows].sum(),
                    both[rows].mean(),
                ]
                cells = [
                    title,
                    part,
                    str(rows.sum()),
                    what,
                    *(f"{100 * x:.1f}" for x in numbers),
                ]
                print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
