# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pandas", "pyarrow"]
# ///
"""Compute how often beaker would name a species, and how often that name is correct, at every confidence threshold.

    uv run models/species/training/curves.py --eval DIR

DIR is the output directory of evaluate.py, which contains the best answer and its confidence for each test photo. The
script writes `results/curves.csv`, which tools/plots.py uses. This is one row per kind of test photo (see evaluate.py)
and threshold, without and with the location. The columns are:

  photos    number of test photos
  named     number of photos in which the confidence of the most likely species is at least the threshold
  correct   how many of these names are correct
  expected  how many of them should be correct according to their confidences, which is the sum of the confidences

Don't use this table to choose thresholds. evaluate.py chooses them on the validation set.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
THRESHOLDS = [*np.arange(100) / 100, 0.995, 0.998, 0.999]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE / "results" / "curves.csv")
    args = parser.parse_args()
    samples = pd.read_parquet(args.eval / "test-photos.parquet")["sample"].to_numpy()
    rows = []
    for location, name in (("without", "plain"), ("with", "place")):
        result = pd.read_parquet(args.eval / f"test-{name}.parquet")
        for sample in ("natural", "balanced", "unlisted"):
            some = result[samples == sample]
            sure = some.species_sure.to_numpy(float)
            right = some.species_right.to_numpy()
            for threshold in THRESHOLDS:
                named = sure >= threshold
                counts = len(some), named.sum(), right[named].sum()
                expected = f"{sure[named].sum():.1f}"
                rows.append((sample, location, f"{threshold:.3f}", *counts, expected))
    names = [
        "sample",
        "location",
        "threshold",
        "photos",
        "named",
        "correct",
        "expected",
    ]
    pd.DataFrame(rows, columns=names).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
