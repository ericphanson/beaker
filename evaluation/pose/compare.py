"""Compare the heads with bioclip2-mobile's, which run on BioCLIP 2, on the same test photos.

    python compare.py DATA --pose predictions.csv --habitat test_probs.csv

The first file is of its Experiment 064, the second of 062. Reads what `score.py DATA test` stored. A photo in which
the detector finds no bird counts as wrong for our heads. Both are also compared at the same share of photos shown.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[2] / "detector"))
from heads import GROUPS, HABITATS, HIDDEN, POSES  # noqa: E402


def interval(photographers: np.ndarray, ours: np.ndarray, theirs: np.ndarray) -> str:
    """The difference of two shares, resampling photographers."""
    codes, _ = pd.factorize(photographers)
    n = codes.max() + 1
    counts = np.bincount(codes)
    gaps = np.bincount(codes, ours.astype(float) - theirs)
    draws = np.random.default_rng(0).integers(0, n, (10_000, n))
    low, high = np.percentile(
        gaps[draws].sum(1) / counts[draws].sum(1) * 100, [2.5, 97.5]
    )
    gap = 100 * (ours.mean() - theirs.mean())
    return f"{gap:+.1f} points [{low:+.1f}, {high:+.1f}]"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("data", type=Path)
    parser.add_argument("--pose", type=Path, required=True)
    parser.add_argument("--habitat", type=Path, required=True)
    args = parser.parse_args()
    labels = pd.read_parquet(args.data / "meta" / "test.parquet").set_index("item")
    for task, classes in (("pose", POSES), ("habitat", HABITATS)):
        rows = pd.read_csv(args.data / f"scored-test-{task}.csv").set_index("item")
        rows = rows[rows.part == "R"]
        other = pd.read_csv(getattr(args, task))
        other = other.set_index(other.columns[0]).loc[rows.index]
        if task == "pose":
            p = other[[f"p_{c}" for c in classes]].to_numpy()
            answer = np.array(classes)[p.argmax(1)]
            right = answer == rows.label.to_numpy()
        else:
            p = np.zeros((len(other), len(classes)))
            for name, group in GROUPS.items():
                p[:, classes.index(group)] += other[f"p_{name}"].to_numpy()
            answer = np.array(classes)[p.argmax(1)]
            known = labels.loc[rows.index]
            second = known.habitat_alt.where(known.habitat_alt != "", known.habitat)
            right = (answer == known.habitat.map(GROUPS)) | (
                answer == second.map(GROUPS)
            )
            right = right.to_numpy()
        ours = (rows.right & rows.found).to_numpy()
        most = pd.Series(rows.label).value_counts(normalize=True)
        print(f"{task}, {len(rows)} photos of part R")
        print(f"  always {most.index[0]}: {most.iloc[0]:.1%}")
        print(
            f"  best answer right: {ours.mean():.1%}, on BioCLIP 2 {right.mean():.1%}"
        )
        print(f"  {interval(rows.photographer.to_numpy(), ours, right)}")
        sure = np.where(np.isin(answer, HIDDEN), 0, p.max(1))
        some = np.argsort(-sure, kind="stable")[: rows.shown.sum()]
        print(
            f"  right among the {rows.shown.mean():.1%} shown: {rows.right[rows.shown].mean():.1%}, "
            f"on BioCLIP 2 {right[some].mean():.1%}"
        )


if __name__ == "__main__":
    main()
