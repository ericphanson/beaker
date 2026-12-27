# /// script
# requires-python = ">=3.12"
# dependencies = ["httpx>=0.28", "pandas", "pyarrow"]
# ///
"""Fetch the photos and labels that the pose and habitat heads are trained and tested on.

    uv run --with-requirements fetch.py python -I fetch.py DATA

The labels are version 2 of the "habitat labels" of bioclip2-mobile, a private sibling project: 4,128 iNaturalist
photos with the place where the bird is and the habitat around it. Its storage is only read, through signed links;
the credentials come from the environment (see `.envrc.local.example`).

Writes `DATA/photos/<item>.jpg` and `DATA/meta/labels.parquet`, one row per photo in the order of the labels.
"""

import argparse
import base64
import hashlib
import io
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import httpx
import pandas as pd

LABELS = "bioclip2-mobile/datasets/habitat-labels/v2"
# Held out for other tests of that project: never to be opened here.
RESERVED = ("flocks-fresh", "one-bird-fresh", "user-flock")


def signed(path: str, hours: float = 6) -> str:
    """A link that can read one file of the storage until it expires."""
    if any(name in path for name in RESERVED):
        sys.exit(f"{path} is reserved")
    expires = int(time.time() + hours * 3600)
    text = f"{os.environ['BUNNY_AUTH_PRIVATE_TOKEN']}/{path}{expires}"
    token = base64.urlsafe_b64encode(hashlib.sha256(text.encode()).digest())
    host = os.environ["BUNNY_PULL_ENDPOINT"].removeprefix("https://").strip("/")
    return f"https://{host}/{quote(path)}?token={token.decode().rstrip('=')}&expires={expires}"


def read(http: httpx.Client, path: str) -> bytes:
    for attempt in range(5):
        try:
            response = http.get(signed(path))
            if response.status_code == 404:
                sys.exit(f"{path} does not exist")
            response.raise_for_status()
            return response.content
        except httpx.HTTPError as error:
            last = type(error).__name__
            time.sleep(2**attempt)
    sys.exit(f"cannot read {path}: {last}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("data", type=Path)
    data = parser.parse_args().data
    (data / "photos").mkdir(parents=True, exist_ok=True)
    (data / "meta").mkdir(exist_ok=True)
    limits = httpx.Limits(max_connections=16)
    with httpx.Client(timeout=60, limits=limits) as http:
        table = pd.read_csv(
            io.BytesIO(read(http, f"{LABELS}/LABELS.csv")), keep_default_na=False
        )
        print(f"{len(table)} labels: {list(table.columns)}")

        def photo(row) -> None:
            path = data / "photos" / f"{row.item}.jpg"
            if not path.exists():
                part = path.with_suffix(".part")
                part.write_bytes(read(http, row.image))
                part.rename(path)

        with ThreadPoolExecutor(16) as pool:
            list(pool.map(photo, table.itertuples()))
    table.to_parquet(data / "meta" / "labels.parquet")


if __name__ == "__main__":
    main()
