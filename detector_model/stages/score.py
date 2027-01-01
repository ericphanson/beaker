"""How good a stage a photo is: a linear model on the means of the detector's maps, fitted on photos that were judged by eye.

    python score.py CELLS --judged JUDGED.csv --birds BIRDS.jsonl... --out score.json

CELLS has the cells of these photos from cells.py. JUDGED.csv has the columns `photo`, `who` (the photographer), `of` (the split in
CELLS) and `good`: 1 for a good stage, 0.5 for one with little room, and 0 for none. BIRDS.jsonl is the output of
`beaker detect --json`.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from bands import boxes_of

# Photos in which a bird takes up this much of a side are never offered.
TOO_LARGE = 0.5
LIMITS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


def largest(boxes: list) -> float:
    return max((max(x1 - x0, y1 - y0) for x0, y0, x1, y1 in boxes), default=0.0)


def means(cells: Path, split: str) -> dict[str, np.ndarray]:
    """For each photo the mean of each component, in the order of the input of the head."""
    names = pd.read_parquet(cells / f"{split}.parquet").photo
    fine, coarse = (
        np.load(cells / f"{split}-{k}.npy", "r") for k in ("fine", "coarse")
    )
    return {
        name: np.concatenate([a.mean((1, 2)), b.mean((1, 2))]) / 32
        for name, a, b in zip(names, fine, coarse)
    }


def logistic(x: np.ndarray, y: np.ndarray, decay: float) -> np.ndarray:
    """The weights for values of any size, with the constant at the end. Newton's method."""
    mean, spread = x.mean(0), x.std(0) + 1e-6
    z = np.column_stack([(x - mean) / spread, np.ones(len(x))])
    keep = np.diag([*np.full(x.shape[1], decay), 1e-6])
    w = np.zeros(z.shape[1])
    for _ in range(12):
        p = 1 / (1 + np.exp(-z @ w))
        curve = (z * (p * (1 - p))[:, None]).T @ z + keep
        w -= np.linalg.solve(curve, z.T @ (p - y) + keep @ w)
    weights = w[:-1] / spread
    return np.append(weights, w[-1] - weights @ mean)


def scores(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-(x @ weights[:-1] + weights[-1])))


def ranked(score: np.ndarray, good: np.ndarray) -> float:
    """How often a good stage has a higher score than a photo that is none (the area under the ROC curve)."""
    a, b = score[good == 1][:, None], score[good == 0][None]
    return float(((a > b) + 0.5 * (a == b)).mean())


def crossed(x: np.ndarray, y: np.ndarray, who: pd.Series, decay: float) -> np.ndarray:
    """The score of each photo from weights that were fitted without its photographer."""
    person = who.astype("category").cat.codes.to_numpy()
    fold = np.random.default_rng(0).permutation(person.max() + 1)[person] % 5
    found = np.zeros(len(x))
    for k in range(5):
        found[fold == k] = scores(
            x[fold == k], logistic(x[fold != k], y[fold != k], decay)
        )
    return found


def table(found: np.ndarray, good: np.ndarray) -> pd.DataFrame:
    rows = {}
    for limit in LIMITS:
        offered = found >= limit
        rows[limit] = {
            "offered": offered.mean(),
            "good": (good[offered] == 1).mean(),
            "none": (good[offered] == 0).mean(),
            "of the good ones": offered[good == 1].mean(),
        }
    return pd.DataFrame(rows).T


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("cells", type=Path)
    parser.add_argument("--judged", type=Path, required=True)
    parser.add_argument("--birds", type=Path, nargs="+", required=True)
    parser.add_argument("--decay", type=float, default=30)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    judged = pd.read_csv(args.judged, dtype={"photo": str, "who": str})
    values = {}
    for split in judged["of"].unique():
        values |= means(args.cells, split)
    records = [json.loads(line) for path in args.birds for line in path.open()]
    sides = {Path(r["photo"]).stem: largest(boxes_of(r)) for r in records}
    judged = judged[judged.photo.map(sides) < TOO_LARGE].reset_index(drop=True)
    x, good = np.array([values[name] for name in judged.photo]), judged.good.to_numpy()
    found = crossed(x, good, judged.who, args.decay)
    print(f"{len(x)} photos of {judged.who.nunique()} people, {(good == 1).sum()} good")
    print(f"ranked right: {ranked(found, good):.3f}")
    for split, part in judged.groupby("of"):
        print(
            f"\n{split}: ranked right {ranked(found[part.index], good[part.index]):.3f}"
        )
        print(table(found[part.index], good[part.index]).round(2).to_string())
    judged.assign(score=found.round(4)).to_csv(
        args.out.with_suffix(".csv"), index=False
    )
    weights = logistic(x, good, args.decay)
    args.out.write_text(json.dumps({"weights": np.round(weights, 5).tolist()}) + "\n")


if __name__ == "__main__":
    main()
