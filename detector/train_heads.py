"""Fit the pose and habitat heads that are added to the detector.

    python train_heads.py DATA --out heads.npz

`heads.json` says what they are: the inputs, the head and the thresholds that `evaluation/pose/develop.py` chose on the
development half. DATA has

- `meta/dev.parquet`: the labels, one photo a row;
- `meta/pool.parquet`: more photos without labels, with the habitats that a vision-language model gives them;
- `features/{whole,mirror,part}.npz`: `features.py` on the labeled photos, on their mirror images and on parts of them;
- `pool/pool-*.npz` and `pool/teacher-*.npz`: `features.py` and `pose_teacher.py` on the photos of the pool.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from heads import (
    GROUPS,
    HABITATS,
    HIDDEN,
    POSES,
    Features,
    Head,
    best_strength,
    fit,
)

CLASSES = {"pose": POSES, "habitat": HABITATS}
VIEWS = ("whole", "mirror", "part")
# Beaker does not report birds below this confidence.
SURE = 0.5


def pose_targets(table: pd.DataFrame) -> np.ndarray:
    return np.array([[p == c for c in POSES] for p in table.perch], np.float32)


def habitat_targets(table: pd.DataFrame) -> np.ndarray:
    """Half each for the first and the second choice."""
    rows = np.zeros((len(table), len(HABITATS)), np.float32)
    for k, (first, second) in enumerate(
        zip(table.habitat, table.habitat_alt, strict=True)
    ):
        for name in (first, second or first):
            rows[k, HABITATS.index(GROUPS[name])] += 0.5
    return rows


class Labels:
    """The labeled photos in all three views."""

    def __init__(self, data: Path, task: str):
        self.task = task
        self.table = pd.read_parquet(data / "meta" / "dev.parquet")
        make = pose_targets if task == "pose" else habitat_targets
        self.y = make(self.table)
        self.groups = self.table.photographer.to_numpy()
        self.views = {
            view: Features(data / "features" / f"{view}.npz") for view in VIEWS
        }
        names = self.views["whole"].photos
        at = pd.Series(np.arange(len(names)), names)
        self.rows = at.loc[self.table.item].to_numpy()

    def x(self, inputs: str, view: str = "whole") -> np.ndarray:
        return self.views[view].get(inputs)[self.rows]

    def usable(self, view: str = "whole") -> np.ndarray:
        """Photos to learn from: for a pose there must be a bird."""
        if self.task == "habitat":
            return np.ones(len(self.rows), bool)
        return self.views[view].score[self.rows] >= 0.3


class Pool:
    """Photos without labels, with the answers of larger models in their place.

    The habitats are those of bioclip2-mobile's fine-tuned vision-language model. The poses come from a linear head on
    BioCLIP 2's patches around the bird, which learns from the same labels as our own.
    """

    def __init__(self, data: Path, labels: Labels):
        self.labels = labels
        table = pd.read_parquet(data / "meta" / "pool.parquet")
        self.features = Features(*sorted((data / "pool").glob("pool-*.npz")))
        table = table.set_index(table.photo.astype(str))
        self.rows = np.flatnonzero(np.isin(self.features.photos, table.index))
        if labels.task == "pose":
            self.rows = self.rows[self.features.score[self.rows] >= SURE]
        names = self.features.photos[self.rows]
        table = table.loc[names]
        self.groups = table.photographer.to_numpy()
        if labels.task == "habitat":
            self.y = np.zeros((len(table), len(HABITATS)), np.float32)
            for name, group in GROUPS.items():
                self.y[:, HABITATS.index(group)] += table[f"p_{name}"].to_numpy()
            self.y /= self.y.sum(1, keepdims=True)
            return
        self.teacher = seen(sorted((data / "pool").glob("teacher-pool-*.npz")), names)
        self.known = seen([data / "pool" / "teacher-photos.npz"], labels.table.item)
        self.has = self.known.any(1)

    def x(self, inputs: str) -> np.ndarray:
        return self.features.get(inputs)[self.rows]

    def answers(self, use: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """The labels of the pool, learned from the labeled photos `use`; and the teacher's for all labeled photos."""
        if self.labels.task == "habitat":
            return self.y, None
        use = use & self.has
        x, y, groups = self.known[use], self.labels.y[use], self.labels.groups[use]
        ones = np.ones(len(x), np.float32)
        [head] = fit(x, y, ones, (best_strength(x, y, groups, ones),))
        return head(self.teacher), head(self.known)


def seen(files: list[Path], names) -> np.ndarray:
    """What `pose_teacher.py` stored for these photos; zeros for a photo without a bird."""
    files = [np.load(file) for file in files]
    stored = np.concatenate([f["photo"] for f in files])
    values = np.concatenate([f["boxring"] for f in files])
    at = pd.Series(np.arange(len(stored)), stored).reindex(names, fill_value=-1)
    return np.where(at.to_numpy()[:, None] >= 0, values[at], 0).astype(np.float32)


def training_set(labels: Labels, pool: Pool, inputs: str, use: np.ndarray, away=()):
    """Inputs, targets, and how many rows are labeled: three views of each photo, then the pool.

    `away` names photographers whose photos of the pool stay out.
    """
    answers, own = pool.answers(use)
    take = {view: use & labels.usable(view) for view in VIEWS}
    other = ~np.isin(pool.groups, away)
    x = [labels.x(inputs, view)[rows] for view, rows in take.items()]
    y = [labels.y[rows] for rows in take.values()]
    x = np.concatenate([*x, pool.x(inputs)[other]])
    y = np.concatenate([*y, answers[other]])
    return x, y, sum(rows.sum() for rows in take.values()), own


def row_weights(count: int, labeled: int, pool_weight: float) -> np.ndarray:
    """A labeled photo counts 1 over its three views, one of the pool `pool_weight`."""
    weights = np.full(count, pool_weight, np.float32)
    weights[:labeled] = 1 / len(VIEWS)
    return weights


def train(data: Path, task: str, choice: dict) -> Head:
    labels = Labels(data, task)
    pool = Pool(data, labels)
    use = np.ones(len(labels.y), bool)
    x, y, labeled, _ = training_set(labels, pool, choice["inputs"], use)
    weights = row_weights(len(x), labeled, choice["pool_weight"])
    print(f"{task}: {labeled} looks at labeled photos, {len(x) - labeled} of the pool")
    [head] = fit(x, y, weights, (choice["strength"],), choice["hidden"])
    return head


def stored(task: str, head: Head, choice: dict) -> dict[str, np.ndarray]:
    classes = CLASSES[task]
    facts = {
        "inputs": np.array(choice["inputs"]),
        "classes": np.array(classes),
        "shown": np.array([c for c in classes if c not in HIDDEN]),
        "mean": head.mean.cpu().numpy(),
        "scale": head.scale.cpu().numpy(),
    }
    for name in choice:
        if name.endswith("threshold"):
            facts[name] = np.array(choice[name])
    for k, (weight, bias) in enumerate(head.layers):
        facts[f"weight{k}"] = weight.cpu().numpy()
        facts[f"bias{k}"] = bias.cpu().numpy()
    return {f"{task}_{name}": value for name, value in facts.items()}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    choices = json.loads((Path(__file__).parent / "heads.json").read_text())
    facts = {}
    for task, choice in choices.items():
        facts |= stored(task, train(args.data, task, choice), choice)
    np.savez(args.out, **facts)


if __name__ == "__main__":
    main()
