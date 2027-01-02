# /// script
# requires-python = ">=3.12"
# dependencies = ["httpx>=0.28", "numpy>=2", "opencv-python-headless>=4.11", "pillow>=11", "polars>=1.30", "fastexcel>=0.14"]
# ///
"""Download the photos of SPAQ that evaluation/sharpness doesn't use, and what people said about them.

    uv run models/quality/evaluation/fetch.py --out DIR

DIR gets `photos/00001.jpg` and so on, and `people.csv` with the mean score of each photo (`score`, from 0 to 100). SPAQ is for
research and education only. Its photos and scores are not in this repository.
"""

import argparse
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl

SHARPNESS = Path(__file__).resolve().parents[3] / "evaluation/sharpness"
sys.path.insert(0, str(SHARPNESS))
from fetch import big_file, client, member  # noqa: E402
from select_photos import HUB, zip_index  # noqa: E402

BASE = HUB + "IntMeGroup/IQA/resolve/main/"
VOLUME = 5_368_709_120


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=32)
    args = parser.parse_args()
    (args.out / "photos").mkdir(parents=True, exist_ok=True)
    web = client()
    notes = big_file(
        web, BASE + "Annotations-20230923T014400Z-001.zip", args.out / "annotations.zip"
    )
    with zipfile.ZipFile(notes) as file:
        table = pl.read_excel(
            file.read("Annotations/MOS and Image attribute scores.xlsx")
        )
    used = pl.read_parquet(SHARPNESS / "files.parquet").filter(
        pl.col("source") == "spaq"
    )
    table = table.filter(~pl.col("Image name").is_in(used["member"].to_list()))
    index = zip_index(
        web, [f"{BASE}SPAQ.z{i:02}" for i in range(1, 7)] + [BASE + "SPAQ.zip"]
    )

    def fetch(name: str) -> bool:
        path = args.out / "photos" / name
        if not path.exists():
            path.write_bytes(member(web, *index[f"TestImage/{name}"]))
        return True

    def whole(name: str) -> bool:
        """The archive has seven volumes, and a few photos are in two of them."""
        _, offset, packed = index.get(f"TestImage/{name}", ("", VOLUME, 0))
        return offset + packed + 2048 < VOLUME

    names = [n for n in table["Image name"].to_list() if whole(n)]
    with ThreadPoolExecutor(args.threads) as pool:
        for k, _ in enumerate(pool.map(fetch, names)):
            if (k + 1) % 1000 == 0:
                print(k + 1, "of", len(names), flush=True)
    table = table.filter(pl.col("Image name").is_in(names)).select(
        photo=pl.col("Image name").str.strip_suffix(".jpg"), score=pl.col("MOS")
    )
    table.write_csv(args.out / "people.csv")
    print(len(table), "photos;", len(used), "are left out because sharpness/ uses them")


if __name__ == "__main__":
    main()
