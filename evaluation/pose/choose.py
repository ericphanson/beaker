# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas", "pyarrow"]
# ///
"""Choose the photos of the three smaller test sets, before they are labeled.

    uv run choose.py DATA

`birds.csv` contains up to three birds from each of 150 photos of flocks, and `photos.csv` 150 CC0 photos and 120 photos
from VOC 2012 and Wikimedia Commons. `sheets.py` creates the contact sheets for the labeler.

When we created `photos.csv` on 27 December 2026, this script did not exclude photographers of the development half from
the CC0 photos. 32 of the 150 photos are by such photographers, so `score.py` also reports the results without them. The
script now excludes them, which means that it would choose other photos if you ran it again.
"""

import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
SEED = 20261227
HOME = Path.home() / "beaker-data"


def birds(labels: pd.DataFrame) -> pd.DataFrame:
    """Birds of photos that share neither photo nor photographer with the development half."""
    known = set(labels[labels.split == "calibration"].observer)
    photos = pd.read_csv(HOME / "meta/flocks/MANIFEST.csv")
    photos = photos[
        ~photos.photo_id.isin(labels.photo_id) & ~photos.observer.isin(known)
    ]
    boxes = pd.read_parquet(HOME / "meta/flocks/boxes.parquet")
    boxes = boxes[~boxes.crowd & ~boxes.unsure & boxes.item_id.isin(photos.item_id)]
    count = boxes.groupby("item_id").size()
    chosen = photos[photos.item_id.isin(count[count >= 2].index)].sample(
        150, random_state=SEED
    )
    some = (
        boxes[boxes.item_id.isin(chosen.item_id)]
        .groupby("item_id", group_keys=False)
        .sample(n=3, replace=True, random_state=SEED)
    )
    some = some[~some.index.duplicated()].join(
        chosen.set_index("item_id")[["photo_id", "observer"]], on="item_id"
    )
    some["observer"] = pd.factorize(some.observer)[0]
    some = some.rename(columns={"photo_id": "photo", "observer": "photographer"})
    return some[["photo", "photographer", "x0", "y0", "x1", "y1"]].round(5)


def photos(labels: pd.DataFrame) -> pd.DataFrame:
    cc0 = pd.read_parquet(HOME / "cc0/photos.parquet")
    known = labels[labels.split == "calibration"].observer_id.dropna()
    cc0 = cc0[~cc0.observer.isin(known)].sample(150, random_state=SEED)
    rows = [
        {"set": "cc0", "file": f"{p.photo}.jpg", "photographer": p.observer}
        for p in cc0.itertuples()
    ]
    for name, folder, pattern in (
        ("voc", "eval/cutout/dev/photos", "voc-*"),
        ("commons", "eval/sharpness/dev/commons", "*"),
    ):
        files = sorted(p.name for p in (HOME / folder).glob(pattern))
        files = pd.Series(files).sample(60, random_state=SEED)
        rows += [{"set": name, "file": f, "photographer": f} for f in files]
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("data", type=Path)
    data = parser.parse_args().data
    labels = pd.read_parquet(data / "meta" / "labels.parquet")
    for name, table in (("birds", birds(labels)), ("photos", photos(labels))):
        table.insert(0, "item", [f"{name[0].upper()}{k:03}" for k in range(len(table))])
        table.to_csv(HERE / f"{name}.csv", index=False)
        print(name, len(table))


if __name__ == "__main__":
    main()
