"""How often the two passes over the CC0 and other photos gave the same labels.

    python agree.py

`labels/photos-a.csv` was made before the heads ran and is what `score.py` compares them with. `labels/photos-b.csv`
was made afterwards from sheets in another order (`sheets.py --shuffle`), with the habitats already as groups.
"""

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[3] / "archive" / "detector_v2"))
from heads import GROUPS  # noqa: E402


def main() -> None:
    first, second = (
        pd.read_csv(HERE / "labels" / f"photos-{k}.csv", dtype=str).fillna("")
        for k in "ab"
    )
    for name, alt in (
        ("habitat", "habitat_group"),
        ("habitat_alt", "habitat_group_alt"),
    ):
        first[alt] = first[name].map(GROUPS).fillna("")
    photos = pd.read_csv(HERE / "photos.csv")[["item", "set"]]
    both = photos.merge(first, on="item").merge(second, on="item", suffixes=("", "_b"))
    for name, rows in [*both.groupby("set"), ("all", both)]:
        posed = rows[(rows.pose != "") & (rows.pose_b != "")]
        same = (posed.pose == posed.pose_b).mean()
        either = [
            b in (h, alt)
            for b, h, alt in zip(
                rows.habitat_group_b,
                rows.habitat_group,
                rows.habitat_group_alt,
                strict=True,
            )
        ]
        print(
            f"{name}: same pose {same:.1%} of {len(posed)}, "
            f"habitat among the first pass's two {sum(either) / len(rows):.1%} of {len(rows)}"
        )


if __name__ == "__main__":
    main()
