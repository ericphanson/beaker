"""Draw the photos for the test: one of each of many new photographers of iNaturalist and Flickr, without looking at any.

    python draw.py --inat candidates.parquet --flickr META --without LISTS... --seen SEEN... --out DIR

candidates.parquet has photos of iNaturalist with `observer` and `part`, of which "held" are new to the detector. META has
near-birds*.jsonl.gz from `evaluation/series/fetch.py list`. LISTS are parquet files with a column `observer` or `who`, whose people
are left out. SEEN are files with photo numbers of Flickr in them, whose people are left out, too. Downloads more photos than are
needed, because some show no bird. `python draw.py --choose BIRDS.jsonl --out DIR` then takes the first ones on which the
detector finds one, and writes test.csv.
"""

import argparse
import gzip
import hashlib
import json
import re
import time
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

AGENT = {"User-Agent": "beaker-tools/0.1"}
SEED = "beaker-stages-1"
FREE = {"by": "CC BY 2.0", "by-sa": "CC BY-SA 2.0"}
# The photographers on iNaturalist with lower numbers can be in iNaturalist 2017, from which the detector learned.
NEW = 1_000_000
# About an eighth of the birds on iNaturalist have long legs, but a quarter of the candidates do.
LONG_LEGS = [
    "Ardeidae",
    "Ciconiidae",
    "Threskiornithidae",
    "Gruidae",
    "Recurvirostridae",
    "Phoenicopteridae",
    "Burhinidae",
    "Jacanidae",
    "Aramidae",
    "Haematopodidae",
    "Scolopacidae",
    "Charadriidae",
    "Otididae",
    "Struthionidae",
    "Rheidae",
    "Cariamidae",
    "Sagittariidae",
    "Casuariidae",
    "Balaenicipitidae",
    "Scopidae",
    "Eurypygidae",
    "Rostratulidae",
    "Glareolidae",
    "Rallidae",
]


def key(*what) -> str:
    return hashlib.sha256(":".join([SEED, *map(str, what)]).encode()).hexdigest()


def who_of(uid: str) -> str:
    """The photographer as in the lists of `evaluation/series` and `evaluation/cull`."""
    return hashlib.sha256(f"beaker-series-1:flickr:{uid}".encode()).hexdigest()[:12]


def from_inat(path: Path, without: set[str], count: int) -> pd.DataFrame:
    table = pd.read_parquet(path)
    table = table[(table.part == "held") & (table.observer > NEW)]
    table = table[~table.observer.astype(str).isin(without)]
    table = table.assign(order=[key("inat", photo) for photo in table.photo])
    table = table.sort_values("order").drop_duplicates("observer")
    has_long_legs, few = table.family.isin(LONG_LEGS), count // 8
    table = pd.concat(
        [table[has_long_legs][:few], table[~has_long_legs][: count - few]]
    )
    root = "https://inaturalist-open-data.s3.amazonaws.com/photos"
    return pd.DataFrame(
        {
            "photo": [f"inat-{photo}" for photo in table.photo],
            "source": "iNaturalist",
            "who": table.observer.astype(str),
            "license": table.license,
            "page": [f"https://www.inaturalist.org/photos/{p}" for p in table.photo],
            "url": [
                f"{root}/{r.photo}/large.{r.extension}" for r in table.itertuples()
            ],
            "order": table.order,
        }
    ).sort_values("order")


def numbers_in(path: Path) -> set[str]:
    """All numbers in a file that can be those of a photo on Flickr."""
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if "instances" in n or "image_info" in n]
            text = " ".join(
                image["flickr_url"]
                for name in names
                for image in json.loads(z.read(name))["images"]
            )
    elif path.suffix == ".parquet":
        table = pd.read_parquet(path)
        columns = [c for c in ("id", "url", "path") if c in table]
        text = " ".join(str(value) for c in columns for value in table[c])
    else:
        text = path.read_text()
    return set(re.findall(r"(?<!\d)\d{7,11}(?!\d)", text))


def from_flickr(meta: Path, without: set[str], seen: set[str], count: int):
    photos = {}
    for path in sorted(meta.glob("near-birds*.jsonl.gz")):
        with gzip.open(path, "rt") as lines:
            photos |= {photo["photoid"]: photo for photo in map(json.loads, lines)}
    known = {photo["uid"] for photo in photos.values() if photo["photoid"] in seen}
    print(len(known), "people on Flickr are left out because of a photo in a list")
    rows = []
    for number, photo in photos.items():
        free = FREE.get(photo["licenseurl"].split("/")[-3])
        if not photo["bird"] or not free or photo["uid"] in known:
            continue
        if (who := who_of(photo["uid"])) in without:
            continue
        host = f"https://live.staticflickr.com/{photo['serverid']}"
        rows.append(
            {
                "photo": f"flickr-{number}",
                "source": "Flickr",
                "who": who,
                "license": free,
                "page": f"https://www.flickr.com/photo.gne?id={number}",
                "url": f"{host}/{number}_{photo['secret']}_b.jpg",
                "order": key("flickr", number),
            }
        )
    table = pd.DataFrame(rows).sort_values("order").drop_duplicates("who")
    print(len(table), "new people on Flickr")
    # Each person has the same chance, no matter how many photos they have.
    table["order"] = [key("person", who) for who in table.who]
    return table.sort_values("order").head(count)


def fetch(table: pd.DataFrame, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    gone = 0
    for row in table.itertuples():
        path = folder / f"{row.photo}.jpg"
        if path.exists():
            continue
        try:
            request = urllib.request.Request(row.url, headers=AGENT)
            path.write_bytes(urllib.request.urlopen(request, timeout=60).read())
        except OSError:
            gone += 1
        time.sleep(0.4)
    print(gone, "photos are gone")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--inat", type=Path)
    parser.add_argument("--flickr", type=Path)
    parser.add_argument("--without", type=Path, nargs="*", default=[])
    parser.add_argument("--seen", type=Path, nargs="*", default=[])
    parser.add_argument("--count", type=int, default=60, help="of each source")
    parser.add_argument("--choose", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    listed = args.out / "drawn.csv"
    if args.choose:
        table = pd.read_csv(listed, dtype=str)
        records = [json.loads(line) for line in args.choose.open()]
        birds = {Path(record["photo"]).stem for record in records if record["birds"]}
        table = table[table.photo.isin(birds)]
        found = pd.concat(
            part.head(args.count) for _, part in table.groupby("source", sort=False)
        )
        print(found.groupby(["source", "license"]).size())
        # In an order that says nothing about the source
        found["order"] = [key("page", photo) for photo in found.photo]
        found.sort_values("order").drop(columns="order").to_csv(
            args.out / "test.csv", index=False
        )
        return
    without = set()
    for path in args.without:
        table = pd.read_parquet(path)
        without |= set(table["who" if "who" in table else "observer"].astype(str))
    seen = set().union(*map(numbers_in, args.seen))
    print(len(without), "people and", len(seen), "numbers of photos are left out")
    args.out.mkdir(parents=True, exist_ok=True)
    table = pd.concat(
        [
            from_inat(args.inat, without, 2 * args.count),
            # Only half of the photos with the name of a bird show one.
            from_flickr(args.flickr, without, seen, 3 * args.count),
        ]
    )
    table.drop(columns="order").to_csv(listed, index=False)
    fetch(table, args.out / "photos")


if __name__ == "__main__":
    main()
