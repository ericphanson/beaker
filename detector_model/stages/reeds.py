"""Photos of reeds and other high grass from iNaturalist, on which a bird can't stand.

    python reeds.py DIR [--each 60]

COCO-Stuff has one class for grass, whether it is a lawn or as high as a person. In photos of these plants, what looks like
ground to a first head is mostly the plant. Writes DIR/photos.parquet, and the photos (CC0 or CC BY only) to DIR/photos.
"""

import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import pandas as pd

AGENT = {"User-Agent": "beaker-tools/0.1"}
PLANTS = [
    "Phragmites australis",
    "Typha latifolia",
    "Typha angustifolia",
    "Schoenoplectus",
    "Juncus effusus",
    "Sporobolus alterniflorus",
    "Ammophila",
    "Andropogon gerardi",
    "Panicum virgatum",
    "Cortaderia selloana",
    "Molinia caerulea",
    "Phalaris arundinacea",
    "Calamagrostis",
    "Cyperus papyrus",
]


def get(url: str) -> bytes:
    request = urllib.request.Request(url, headers=AGENT)
    return urllib.request.urlopen(request, timeout=60).read()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dir", type=Path)
    parser.add_argument("--each", type=int, default=60, help="photos of each plant")
    parser.add_argument("--without", type=Path, help="a CSV file with people in `who`")
    args = parser.parse_args()
    folder, rows = args.dir / "photos", []
    folder.mkdir(parents=True, exist_ok=True)
    known = set(pd.read_csv(args.without, dtype=str).who) if args.without else set()
    for plant in PLANTS:
        asked = {
            "taxon_name": plant,
            "photo_license": "cc0,cc-by",
            "quality_grade": "research",
            "per_page": 200,
        }
        page = "https://api.inaturalist.org/v1/observations?"
        found = json.loads(get(page + urllib.parse.urlencode(asked)))["results"]
        people: set[int] = set()
        for each in found:
            who, photo = each["user"]["id"], each["photos"][0]
            license_ = photo["license_code"]
            if who in people or str(who) in known or license_ not in ("cc0", "cc-by"):
                continue
            people.add(who)
            path = folder / f"{photo['id']}.jpg"
            if not path.exists():
                try:
                    path.write_bytes(get(photo["url"].replace("square", "large")))
                except OSError as error:
                    print(photo["id"], error)
                    continue
                time.sleep(0.5)
            size = cv2.imread(str(path)).shape
            rows.append(
                {
                    "photo": str(photo["id"]),
                    "split": "train",
                    "width": size[1],
                    "height": size[0],
                    "plant": plant,
                    "license": license_,
                    "observer": who,
                }
            )
            if len(people) == args.each:
                break
        print(plant, len(people), "of", len(found), flush=True)
        time.sleep(2)
    table = pd.DataFrame(rows).drop_duplicates("photo")
    table.to_parquet(args.dir / "photos.parquet")
    print(table.groupby("license").size())


if __name__ == "__main__":
    main()
