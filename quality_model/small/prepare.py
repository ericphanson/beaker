"""Download the photos of a list and store small versions of them for train.py.

    python prepare.py photos.parquet --out DIR [--split train]

The list has `id`, `source`, `split`, `url`, and `start` and `length` for photos that are part of a larger file. {PACK} in a
URL comes from the environment. DIR/<split>.npy gets two pictures of 224 x 224 pixels per photo: the whole photo, resized as
beaker does it, and a random crop. DIR/<split>.parquet lists the photos that could be downloaded.
"""

import argparse
import hashlib
import http.client
import io
import multiprocessing
import os
import ssl
import time
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

SIDE = 224
OPEN_IMAGES = "https://s3.amazonaws.com/open-images-dataset/train/{}.jpg"
links: dict[str, http.client.HTTPConnection] = {}


def read(url: str, start: int, length: int) -> bytes | None:
    parts = urlsplit(url)
    headers = {"User-Agent": "beaker-tools/0.1"}
    if length:
        headers["Range"] = f"bytes={start}-{start + length - 1}"
    for wait in (0.3, 2, 8, 0):
        try:
            link = links.pop(parts.netloc, None) or http.client.HTTPSConnection(
                parts.netloc, timeout=30, context=ssl.create_default_context()
            )
            link.request(
                "GET",
                parts.path + "?" * bool(parts.query) + parts.query,
                headers=headers,
            )
            answer = link.getresponse()
            data = answer.read()
            links[parts.netloc] = link
            if answer.status in (200, 206):
                return data
            if answer.status in (301, 302, 400, 403, 404, 410):
                return None
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(wait)
    return None


def crop(photo: Image.Image, key: str) -> tuple[float, float, float, float]:
    """A random part of the photo, with 15 to 100% of its area and a similar shape."""
    rng = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:12], 16))
    area, shape = rng.uniform(0.15, 1), np.exp(rng.uniform(-0.3, 0.3))
    width = min(np.sqrt(area * shape), 1) * photo.width
    height = min(np.sqrt(area / shape), 1) * photo.height
    left, top = (
        rng.uniform(0, photo.width - width),
        rng.uniform(0, photo.height - height),
    )
    return left, top, left + width, top + height


def pictures(job: tuple) -> np.ndarray | None:
    key, urls, start, length = job
    for url in urls:
        data = read(url, start, length)
        try:
            photo = ImageOps.exif_transpose(
                Image.open(io.BytesIO(data or b""))
            ).convert("RGB")
            size, smooth = (SIDE, SIDE), Image.Resampling.BILINEAR
            whole = photo.resize(size, smooth)
            part = photo.resize(size, smooth, box=crop(photo, key))
            return np.stack([np.asarray(whole), np.asarray(part)])
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            continue
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument(
        "--processes", type=int, default=4 * multiprocessing.cpu_count()
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    table = pd.read_parquet(args.photos)
    table = table[table.split == args.split].sample(frac=1, random_state=0)
    jobs = []
    for row in table.itertuples():
        urls = [row.url.replace("{PACK}", os.environ.get("PACK", ""))]
        if row.id.startswith("oi-") and not row.length:
            urls.insert(0, OPEN_IMAGES.format(row.id[3:]))
        jobs.append((row.id, list(dict.fromkeys(urls)), row.start, row.length))
    shape = (len(jobs), 2, SIDE, SIDE, 3)
    store = np.lib.format.open_memmap(
        args.out / f"{args.split}.npy", "w+", np.uint8, shape
    )
    kept, began = [], time.time()
    with multiprocessing.Pool(args.processes) as pool:
        for k, both in enumerate(pool.imap(pictures, jobs, chunksize=8)):
            if both is not None:
                store[len(kept)] = both
                kept.append(k)
            if (k + 1) % 5000 == 0:
                print(
                    k + 1,
                    "of",
                    len(jobs),
                    len(kept),
                    "kept",
                    round(time.time() - began),
                    "s",
                    flush=True,
                )
    table.iloc[kept][["id", "source", "split"]].to_parquet(
        args.out / f"{args.split}.parquet"
    )
    print(
        "done",
        len(kept),
        "of",
        len(jobs),
        table.iloc[kept].source.value_counts().to_dict(),
    )


if __name__ == "__main__":
    main()
