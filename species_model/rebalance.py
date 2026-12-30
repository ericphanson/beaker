"""Correct a network from distill.py for the different numbers of training photos per species.

    python rebalance.py count --data DIR --before photos.parquet --out photos-per-species.csv
    python rebalance.py apply final.pth --photos photos-per-species.csv --out balanced.pth

The teacher was trained with up to 130 photos per species, and the student with up to 300. So a common species was more than
twice as frequent in the training of the student, while there were no new photos of rare species. The student therefore prefers
common species. To undo this, `apply` subtracts log(photos now / photos of the teacher) from the bias of each species in the
classifier. This is the usual correction for a different frequency of the classes (logit adjustment), without a parameter to
choose. The temperature and the thresholds have to be fitted afterwards.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from data import read


def count(data: Path, before: Path, out: Path) -> None:
    now = read(data)
    now = now[now.split == "train"]
    first = pd.read_parquet(before, columns=["photo", "split"])
    first = now[now.photo.isin(first[first.split == "train"].photo)]
    species = pd.read_parquet(data / "species.parquet").set_index("label").sort_index()
    table = pd.DataFrame({"species": species.scientific})
    table["teacher"] = first.label.value_counts()
    table["now"] = now.label.value_counts()
    table.fillna(0).astype({"teacher": int, "now": int}).to_csv(out)


def apply(file: Path, photos: Path, out: Path) -> None:
    saved = torch.load(file, map_location="cpu", weights_only=False)
    table = pd.read_csv(photos).set_index("label").sort_index()
    bias = saved["ema"]["head.bias"]
    assert len(table) == len(bias)
    change = np.log(table.now.clip(lower=1) / table.teacher.clip(lower=1))
    change = torch.from_numpy((change - change.mean()).to_numpy(np.float32))
    print(f"changes the bias by {-change.max():.2f} to {-change.min():+.2f}")
    saved["ema"]["head.bias"] = bias - change
    torch.save(saved, out)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("count")
    one.add_argument("--data", type=Path, required=True)
    one.add_argument(
        "--before", type=Path, required=True, help="the photos of the teacher"
    )
    two = commands.add_parser("apply")
    two.add_argument("file", type=Path)
    two.add_argument("--photos", type=Path, required=True)
    for command in (one, two):
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "count":
        count(args.data, args.before, args.out)
    else:
        apply(args.file, args.photos, args.out)


if __name__ == "__main__":
    main()
