"""How good a stage a photo is, from a few numbers of its map: a logistic model, fitted on photos that were judged by eye.

    python score.py STAGES.json... --judged JUDGED.csv --out score.json

STAGES.json is the output of stages.py, and JUDGED.csv has the columns `photo`, `who` (the photographer) and `good` (0 or 1).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from bands import GROUND, REST, SKY, WATER, covered

NAMES = ["free water", "free ground", "free sky", "rest", "band", "largest bird"]
# Photos in which a bird takes up this much of a side are never offered.
TOO_LARGE = 0.5


def numbers(kinds: np.ndarray, stage: dict) -> list[float]:
    """What the score is computed from. All are fractions."""
    hidden = covered(stage["birds"], *kinds.shape)
    free = [
        float(((kinds == kind) & ~hidden).mean()) for kind in (WATER, GROUND, SKY, REST)
    ]
    left, right = stage["across"]
    high = [band[1] - band[0] for band in (stage["water"], stage["ground"]) if band]
    sides = [max(x1 - x0, y1 - y0) for x0, y0, x1, y1 in stage["birds"]]
    found = [*free, float(sum(high) * (right - left)), max(sides, default=0.0)]
    return [round(value, 4) for value in found]


def logistic(x: np.ndarray, y: np.ndarray, decay: float) -> np.ndarray:
    """The weights, with the constant at the end. Newton's method."""
    x = np.column_stack([x, np.ones(len(x))])
    keep = np.diag([*np.full(x.shape[1] - 1, decay), 1e-6])
    w = np.zeros(x.shape[1])
    for _ in range(12):
        p = 1 / (1 + np.exp(-x @ w))
        curve = (x * (p * (1 - p))[:, None]).T @ x + keep
        w -= np.linalg.solve(curve, x.T @ (p - y) + keep @ w)
    return w


def score(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    values = np.asarray(values, float)
    chance = 1 / (1 + np.exp(-(values @ weights[:-1] + weights[-1])))
    return np.where(values[:, -1] >= TOO_LARGE, 0, chance)


def ranked(score: np.ndarray, good: np.ndarray) -> float:
    """How often a good stage has a higher score than another photo (the area under the ROC curve)."""
    a, b = score[good][:, None], score[~good][None]
    return float(((a > b) + 0.5 * (a == b)).mean())


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("stages", type=Path, nargs="+")
    parser.add_argument("--judged", type=Path, required=True)
    parser.add_argument("--decay", type=float, default=0.3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    stages = {
        s["name"]: s for path in args.stages for s in json.loads(path.read_text())
    }
    judged = pd.read_csv(args.judged, dtype={"photo": str, "who": str})
    judged = judged[judged.photo.isin(stages)].reset_index(drop=True)
    x = np.array([stages[name]["numbers"] for name in judged.photo])
    good = judged.good.to_numpy(bool)
    # Each fifth of the photographers is judged by the weights of the others.
    fold = judged.who.astype("category").cat.codes.to_numpy()
    fold = np.random.default_rng(0).permutation(fold.max() + 1)[fold] % 5
    found = np.zeros(len(x))
    for k in range(5):
        found[fold == k] = score(
            x[fold == k], logistic(x[fold != k], good[fold != k], args.decay)
        )
    print(
        f"{len(x)} photos, {good.sum()} good, ranked right: {ranked(found, good):.3f}"
    )
    for k, name in enumerate(NAMES):
        print(f"  {name:14} alone {ranked(x[:, k], good):.3f}")
    for limit in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        offered = found >= limit
        print(
            f"  from {limit}: {offered.sum()} offered, {good[offered].mean():.0%} of them good, "
            f"{offered[good].mean():.0%} of the good ones"
        )
    judged.assign(score=found.round(4)).to_csv(
        args.out.with_suffix(".csv"), index=False
    )
    weights = logistic(x, good, args.decay)
    args.out.write_text(json.dumps(dict(zip([*NAMES, "constant"], weights.round(4)))))


if __name__ == "__main__":
    main()
