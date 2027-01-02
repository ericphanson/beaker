"""Choose photos of COCO 2017 with pixel labels of COCO-Stuff, and download them.

    python surfaces.py STUFF --info annotations.zip --out DIR

STUFF is the unpacked stuffthingmaps_trainval2017.zip of https://github.com/nightrome/cocostuff, and annotations.zip is
annotations_trainval2017.zip of COCO. Both have a CC BY 4.0 license. Each photo has a license of its own. Writes
DIR/photos.parquet, and the photos to DIR/photos. Started again, it only downloads what is missing.
"""

import argparse
import json
import time
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from bands import GROUND, REST, SKY, WATER

# The value of a pixel is the number in labels.md of COCO-Stuff minus 1.
NUMBERS = {
    SKY: {"clouds": 106, "fog": 120, "sky-other": 157},
    WATER: {"river": 148, "sea": 155, "water-other": 178},
    GROUND: {
        "dirt": 111,
        "grass": 124,
        "gravel": 125,
        "ground-other": 126,
        "moss": 134,
        "mud": 136,
        "pavement": 140,
        "platform": 144,
        "playingfield": 145,
        "road": 149,
        "rock": 150,
        "sand": 154,
        "snow": 159,
    },
}
# Nobody can say what is behind a bird. Floors are ground for a bird, but not a stage, so they don't count either.
UNKNOWN = 255
SKIPPED = {
    "bird": 16,
    "floor-marble": 114,
    "floor-other": 115,
    "floor-stone": 116,
    "floor-tile": 117,
    "floor-wood": 118,
    "railroad": 147,
    "waterdrops": 179,
}
BIRD = 15
ANIMALS = range(16, 25)  # cat to giraffe
PLANTS = [93, 96, 118, 128, 141, 168]  # branch, bush, flower, leaves, plant, tree

TABLE = np.full(256, REST, "u1")
for kind, numbers in NUMBERS.items():
    TABLE[[number - 1 for number in numbers.values()]] = kind
TABLE[[number - 1 for number in SKIPPED.values()]] = UNKNOWN
TABLE[255] = UNKNOWN


def shares(path: Path) -> list:
    """The fraction of the photo for each of the four kinds, birds, other animals and plants."""
    pixels = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    count = np.bincount(pixels[::2, ::2].ravel(), minlength=256)
    count = count / count.sum()
    kinds = [count[TABLE == kind].sum() for kind in (SKY, WATER, GROUND, REST)]
    groups = [count[BIRD], count[list(ANIMALS)].sum(), count[PLANTS].sum()]
    return [int(path.stem), *pixels.shape[::-1], *kinds, *groups]


def chosen(table: pd.DataFrame) -> pd.DataFrame:
    """All photos with birds, many with water, other landscapes and animals, plants, and a few of anything else."""
    outside = table.sky + table.water + table.ground
    groups = [
        ("birds", table.bird > 0, None),
        ("water", (table.water > 0.12) & (outside > 0.3), 3500),
        ("animals", (table.animal > 0.02) & (table.ground > 0.15), 1500),
        ("landscapes", (outside > 0.5) & (table.sky > 0.05), 2000),
        ("plants", table.plant > 0.4, 1000),
        ("anything", table.sky >= 0, 800),
    ]
    found = []
    for name, fits, count in groups:
        taken = set(pd.concat(found).photo) if found else set()
        pool = table[fits & ~table.photo.isin(taken)]
        some = pool if count is None else pool.sample(count, random_state=1)
        found.append(some.assign(group=name))
    return pd.concat(found)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("stuff", type=Path)
    parser.add_argument("--info", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rate", type=float, default=8, help="photos per second")
    args = parser.parse_args()
    listed = args.out / "photos.parquet"
    if not listed.exists():
        parts = []
        names = [
            "photo",
            "width",
            "height",
            "sky",
            "water",
            "ground",
            "rest",
            "bird",
            "animal",
            "plant",
        ]
        for split in ("train", "val"):
            paths = sorted((args.stuff / f"{split}2017").glob("*.png"))
            with ProcessPoolExecutor(2) as pool:
                rows = list(pool.map(shares, paths, chunksize=200))
            table = pd.DataFrame(rows, columns=names).assign(split=split)
            with zipfile.ZipFile(args.info) as z:
                about = json.loads(z.read(f"annotations/instances_{split}2017.json"))
            licenses = {each["id"]: each["name"] for each in about["licenses"]}
            of = {each["id"]: licenses[each["license"]] for each in about["images"]}
            table["license"] = table.photo.map(of)
            if split == "train":
                table = chosen(table)
            else:
                outside = table.sky + table.water + table.ground
                table = table[outside > 0.4].assign(group="outside")
            parts.append(table)
        pd.concat(parts, ignore_index=True).to_parquet(listed)
    table = pd.read_parquet(listed)
    print(table.groupby(["split", "group"]).size())
    print(table.groupby("license").size())
    folder = args.out / "photos"
    folder.mkdir(exist_ok=True)
    start = time.time()

    def fetch(job) -> None:
        k, split, photo = job
        path = folder / f"{photo:012d}.jpg"
        if path.exists():
            return
        time.sleep(max(0, start + k / args.rate - time.time()))
        url = f"http://images.cocodataset.org/{split}2017/{path.name}"
        for wait in (1, 5, 20):
            try:
                path.write_bytes(urllib.request.urlopen(url, timeout=60).read())
                return
            except OSError as error:
                print(photo, error, flush=True)
                time.sleep(wait)

    missing = [
        row
        for row in table.itertuples()
        if not (folder / f"{row.photo:012d}.jpg").exists()
    ]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, [(k, r.split, r.photo) for k, r in enumerate(missing)]))
    print(len(list(folder.glob("*.jpg"))), "photos")


if __name__ == "__main__":
    main()
