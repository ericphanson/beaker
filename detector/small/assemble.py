"""Join the labels of the first attempt and the new ones into one table for train.py, and leave out what is too close to
the evaluation photos.

    python assemble.py --photos small-photos.parquet --labels old.parquet new-a.parquet new-b.parquet --soft old-soft.parquet \\
        --val2 val2-a.parquet val2-b.parquet --copies copies.json --left-out left-out.json --out DIR

It writes small.parquet, small-val2.parquet (the second validation set) and shares.json. All photos are in small.bin.
A source with a name on -hard has the photos on which the first small detector made a mistake.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# What each source should be of the photos that the training sees.
SHARES = {
    # Boxes by people
    "openimages": 0.05,
    "openimages-2": 0.035,
    "openimages-2-hard": 0.045,
    "coco-bird": 0.007,
    "coco-bird-2": 0.008,
    "coco-bird-2-hard": 0.015,
    "cub": 0.03,
    "inat17": 0.13,
    # Boxes by both teachers
    "inat-flocks": 0.04,
    "inat-flocks-2": 0.09,
    "inat-birds": 0.06,
    "inat-birds-hard": 0.08,
    "openimages-said": 0.03,
    "openimages-said-hard": 0.06,
    "camera-traps": 0.01,
    "camera-traps-hard": 0.025,
    # No birds
    "openimages-nobird": 0.02,
    "openimages-nobird-hard": 0.02,
    "openimages-nobird-2": 0.015,
    "openimages-nobird-2-hard": 0.03,
    "openimages-other": 0.02,
    "openimages-other-hard": 0.04,
    "coco-nobird": 0.015,
    "coco-nobird-hard": 0.01,
    "coco-other": 0.01,
    "coco-other-hard": 0.015,
    "nonbirds": 0.01,
    "nonbirds-hard": 0.015,
    "inat-other": 0.02,
    "inat-other-hard": 0.045,
}
SAID = ("openimages-said", "inat-birds")  # people say that there is a bird
LABELS = [
    "boxes",
    "classes",
    "orient",
    "ignore",
    "ignore_classes",
    "trust",
    "pose",
    "habitat",
    "known",
    "soft",
]


def copies(table: pd.DataFrame, path: Path) -> set[str]:
    """Of two copies one stays: never a copy of an evaluation photo, rather an old photo than a new one."""
    split = dict(zip(table.id, table.split, strict=True))
    old = set(table.id[table.old])
    out = set()
    for one, other in json.loads(path.read_text()).items():
        if other not in split:  # a photo of an evaluation set
            out.add(one)
        elif "val2" in (split.get(one), split[other]):
            out.update(i for i in (one, other) if split.get(i) == "val2")
        elif not (one in old and other in old):
            out.add(other if one in old else one)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--labels", type=Path, nargs="+", required=True)
    parser.add_argument("--soft", type=Path, required=True)
    parser.add_argument("--val2", type=Path, nargs="+", required=True)
    parser.add_argument("--copies", type=Path, required=True)
    parser.add_argument("--left-out", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    # Later tables replace earlier ones.
    labels = [pd.read_parquet(p) for p in args.labels]
    if "what" not in labels[0]:
        labels[0]["what"] = ""
    was_old = set(labels[0].id)
    labels = pd.concat(labels, ignore_index=True).drop_duplicates("id", keep="last")
    old_soft = pd.read_parquet(args.soft).drop_duplicates("id").set_index("id").soft
    lacking = labels.soft.isna()
    labels.loc[lacking, "soft"] = labels.id[lacking].map(old_soft)
    photos = pd.read_parquet(args.photos).drop_duplicates("id").set_index("id")
    table = labels[labels.id.isin(photos.index)].reset_index(drop=True)
    print("labels", len(labels), "photos", len(photos), "both", len(table))
    size = photos.loc[table.id, ["width", "height"]].to_numpy()
    other_size = (size != table[["width", "height"]].to_numpy()).any(1)
    print("photos of another size than their labels:", int(other_size.sum()))
    table = table[~other_size].copy()
    for name in ("offset", "size"):
        table[name] = photos[name].loc[table.id].to_numpy()
    table["old"] = table.id.isin(was_old)
    double = copies(table, args.copies)
    apart = set(json.loads(args.left_out.read_text()))
    print("copies", len(double), "photographers of the evaluation", len(apart))
    # The validation photos of the first attempt all stay, so that results can be compared.
    table = table[~table.id.isin(double | apart) | (table.split == "dev")]
    # A photo that must have a bird, but in which no teacher is sure enough of one, would teach that there is none.
    said = table.source.isin(SAID) | (
        (table.source == "camera-traps") & table.what.fillna("").str.startswith("bird")
    )
    found = np.array([(np.asarray(c) == 0).any() for c in table.classes])
    lost = said & ~found & (table.split == "train")
    print("photos without their bird", table.source[lost].value_counts().to_dict())
    table = table[~lost]

    val2 = pd.concat([pd.read_parquet(p) for p in args.val2], ignore_index=True)
    val2 = val2.drop_duplicates("id").set_index("id")
    second = table[table.id.isin(val2.index)].copy()
    second["split"] = "val2"
    # Photos of a bird on which nobody could agree where it is
    unclear = (second.source == "inat-birds") & (
        second.id.map(val2.boxes).map(len) == 0
    )
    second = second[~unclear]
    # Some of its photos were taken from those for training: their photographers' other photos cannot be used.
    theirs = table.who.isin(set(second.who.dropna())) & ~table.id.isin(val2.index)
    print("photos by photographers of the second set:", int(theirs.sum()))
    table = table[~theirs & ~table.id.isin(val2.index)]
    val2 = val2.loc[second.id]
    second["boxes"], second["ignore"] = val2.boxes.to_numpy(), val2["skip"].to_numpy()
    second["classes"] = [np.zeros(len(b) // 4, np.int8) for b in second.boxes]
    second["ignore_classes"] = [
        np.full(len(b) // 4, -1, np.int8) for b in second["ignore"]
    ]
    second["orient"] = [np.full(len(b), np.nan, np.float32) for b in second.classes]
    second["trust"] = [np.ones(len(b), np.float32) for b in second.classes]
    second["pose"] = [np.full(6 * len(b), np.nan, np.float32) for b in second.classes]
    second["known"] = 1
    columns = ["id", "source", "split", "width", "height", "offset", "size", *LABELS]
    second = second[columns].reset_index(drop=True)
    second.to_parquet(args.out / "small-val2.parquet")

    table = table[table.split.isin(["train", "dev"])].copy()
    hard = (table.missed.fillna(0) + table.wrong.fillna(0)) > 0
    table["source"] = table.source.mask(
        hard & (table.split == "train"), table.source + "-hard"
    )
    table = table[[*columns, "missed", "wrong"]].reset_index(drop=True)
    table.to_parquet(args.out / "small.parquet")
    count = table.groupby(["source", "split"]).size().unstack(fill_value=0)
    count["share"] = pd.Series(SHARES)
    print(count.to_string())
    assert set(table.source[table.split == "train"]) == set(SHARES)
    assert abs(sum(SHARES.values()) - 1) < 1e-6, sum(SHARES.values())
    (args.out / "shares.json").write_text(json.dumps(SHARES, indent=1))
    birds = second.classes.map(len)
    kinds = pd.DataFrame({"photos": 1, "birds": birds, "empty": birds == 0})
    print(kinds.groupby(second.source).sum())


if __name__ == "__main__":
    main()
