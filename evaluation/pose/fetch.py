# /// script
# requires-python = ">=3.12"
# dependencies = ["httpx>=0.28", "pandas", "pyarrow"]
# ///
"""Download the photos and labels that the pose and habitat heads are trained and tested on.

    uv run --with-requirements fetch.py python -I fetch.py DATA --labels DIR --flocks DIR --people MANIFEST.csv

The labels belong to a private project: 4,128 iNaturalist photos with the place where the bird is and the habitat around
it. The options are paths in the storage of that project: the directory with the labels, the directory with the photos of
flocks, and a list of photos with the numeric ids of their photographers. This script only reads that storage, through
signed links. The credentials come from the environment (see `.envrc.local.example`).

It writes `DATA/photos/<item>.jpg` and `DATA/meta/labels.parquet`, with one row per photo in the order of the labels. The
photos of flocks that are listed in `birds.csv` go to `DATA/flocks`.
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

HERE = Path(__file__).parent
# The project reserves some datasets for its own tests. This script refuses to open them.
RESERVED = ("fresh", "user-")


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
    parser.add_argument("--labels", required=True)
    parser.add_argument("--flocks", required=True)
    parser.add_argument("--people", required=True)
    args = parser.parse_args()
    data = args.data
    (data / "photos").mkdir(parents=True, exist_ok=True)
    (data / "meta").mkdir(exist_ok=True)
    limits = httpx.Limits(max_connections=16)
    with httpx.Client(timeout=60, limits=limits) as http:

        def table(name: str) -> pd.DataFrame:
            text = io.BytesIO(read(http, name))
            return pd.read_csv(text, keep_default_na=False)

        def photo(job: tuple[Path, str]) -> None:
            path, remote = job
            if not path.exists():
                part = path.with_suffix(".part")
                part.write_bytes(read(http, remote))
                part.rename(path)

        sample = table(f"{args.labels}/sample.csv")
        sample.to_csv(data / "meta" / "sample.csv", index=False)
        labels = table(f"{args.labels}/LABELS.csv").merge(
            sample[["item", "observer"]], on="item", validate="1:1"
        )
        people = table(args.people).drop_duplicates("photo_id").set_index("photo_id")
        known = pd.to_numeric(people.observer_id).reindex(labels.photo_id)
        labels["observer_id"] = known.astype("Int64").to_numpy()
        print(
            f"{labels.observer_id.notna().mean():.1%} of the photographers' ids known"
        )
        labels.to_parquet(data / "meta" / "labels.parquet")
        jobs = [
            (data / "photos" / f"{r.item}.jpg", r.image) for r in labels.itertuples()
        ]
        if (HERE / "birds.csv").exists():
            (data / "flocks").mkdir(exist_ok=True)
            photos = pd.read_csv(HERE / "birds.csv").photo.unique()
            jobs += [
                (data / "flocks" / f"{p}.jpg", f"{args.flocks}/{p}.jpg") for p in photos
            ]
        with ThreadPoolExecutor(16) as pool:
            list(pool.map(photo, jobs))
    print(f"{len(labels)} labels, {len(jobs)} photos")


if __name__ == "__main__":
    main()
