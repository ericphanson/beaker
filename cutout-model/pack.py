"""Collect the crops of prepare.py that have good labels, at the size at which the model learns from them.

    python pack.py DIR --out PACK [--size 896]

Writes PACK/train.bin with a JPEG and a PNG for each crop, and PACK/train.parquet. Decoding both takes about a third of
the time that the originals take, so the CPU keeps up with the GPU.
"""

import argparse
import io
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from label import AGREE, SOLID, UNKNOWN


def table_of(folder: Path) -> pd.DataFrame:
    """The crops worth learning from, with their labels and weights."""
    crops = pd.read_parquet(folder / "crops.parquet")
    labels = []
    for path in sorted(folder.glob("labels*.parquet")):
        labels.append(pd.read_parquet(path).assign(file=path.with_suffix(".bin").name))
    labels = pd.concat(labels).drop_duplicates("crop").set_index("crop")
    table = crops.join(labels, how="inner")
    good = (table["unknown"] < 0.3) & (table["area"] > 0.02)
    good &= table["drawn"] | (table["agree"] >= AGREE)
    # A person's outline that neither model confirms is often of another bird, or wrong
    good &= ~table["drawn"] | (table[["agree", "sam"]].max(axis=1) >= 0.6)
    print(good.groupby([table["source"], table["drawn"]]).agg(["size", "mean"]).round(3).to_string())
    return table[good].reset_index(drop=True)


def smaller(job) -> tuple[bytes, bytes]:
    folder, size, row = job
    with (folder / "crops.bin").open("rb") as file:
        file.seek(row["offset"])
        picture = cv2.imdecode(np.frombuffer(file.read(row["size"]), np.uint8), 1)
    with (folder / row["file"]).open("rb") as file:
        file.seek(row["at"])
        label = cv2.imdecode(np.frombuffer(file.read(row["length"]), np.uint8), 0)
    shape = (size, size)
    picture = cv2.resize(picture, shape, interpolation=cv2.INTER_AREA)
    known = cv2.resize((label != UNKNOWN).astype(np.float32), shape, interpolation=cv2.INTER_AREA)
    label = cv2.resize(np.minimum(label, SOLID), shape, interpolation=cv2.INTER_AREA)
    label[known < 0.99] = UNKNOWN
    jpeg = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tobytes()
    return jpeg, cv2.imencode(".png", label, [cv2.IMWRITE_PNG_COMPRESSION, 3])[1].tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=896)
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    table = table_of(args.folder)
    jobs = ((args.folder, args.size, row) for row in table.to_dict("records"))
    offsets, sizes, outlines = [], [], []
    with (args.out / "train.bin").open("wb") as out, ProcessPoolExecutor(args.jobs) as pool:
        for jpeg, png in pool.map(smaller, jobs, chunksize=32):
            offsets.append(out.tell())
            sizes.append(len(jpeg))
            outlines.append(len(png))
            out.write(jpeg + png)
    table = table.drop(columns=["file", "at", "outline"])
    table = table.assign(offset=offsets, size=sizes, length=outlines)
    table.to_parquet(args.out / "train.parquet")
    print("done", len(table), f"{(args.out / 'train.bin').stat().st_size / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
