# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "pillow", "polars"]
# ///
"""The shoots that `cull` is evaluated on: runs of shots on Flickr from which nothing was held back.

    alias fetch="uv run --with-requirements fetch.py python -I fetch.py"
    fetch choose DIR META SEEN [--known FILE]   list, split and download them, and write shoots.parquet
    fetch photos DIR [--part shoots-dev]        download what is listed

META is the folder with near-birds*.jsonl.gz that `../series/fetch.py list` makes. SEEN is a JSON file of
runs that somebody has looked at. FILE has the `dhash` of the photos that beaker was trained on.
Photos land in DIR/photos/<part>/<run>/, one folder per run, with their capture time.
"""

import argparse
import datetime as dt
import gzip
import json
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parent
SERIES = HERE.parent / "series"
sys.path.insert(0, str(SERIES))
import fetch as flickr  # noqa: E402

LIST = HERE / "shoots.parquet"
PARTS = DEV, TEST = "shoots-dev", "shoots-test"
SHOTS = 4  # at least, in a run
PAUSE = 5  # seconds at most between two
# A title that is nothing but the camera's name for the file
NAME = r"^([A-Za-z_\- ]*?(?:\d{3}[_-])?[A-Za-z_]*)(\d{4,8})(?:\.jpe?g)?$"
CAMERA = re.compile(NAME, re.IGNORECASE)
COLUMNS = "id part run place who timed taken camera licence page url width height"
COLUMNS = [*COLUMNS.split(), "bytes", "sha256"]


def runs(meta: Path) -> list[list[dict]]:
    """Shots of one person and camera whose file numbers have no gap, at least one with a bird word"""
    by, seen = defaultdict(list), {}
    for path in sorted(meta.glob("near-birds*.jsonl.gz")):
        with gzip.open(path, "rt") as lines:
            seen |= {photo["photoid"]: photo for photo in map(json.loads, lines)}
    for photo in seen.values():
        if name := CAMERA.match(flickr.text(photo["title"])):
            try:
                photo["t"] = dt.datetime.fromisoformat(photo["datetaken"][:19])
            except ValueError:
                continue
            photo["number"] = int(name[2])
            by[photo["uid"], name[1], photo["capturedevice"]].append(photo)

    def unbroken(a, b):
        pause = (b["t"] - a["t"]).total_seconds()
        return pause <= PAUSE and b["number"] == a["number"] + 1

    found = []
    for shots in by.values():
        shots.sort(key=lambda p: (p["t"], p["number"]))
        found += flickr.runs(shots, unbroken)
    return [r for r in found if len(r) >= SHOTS and any(p["bird"] for p in r)]


def row(photo: dict, run: str, place: int) -> dict:
    where = f"{photo['serverid']}/{photo['photoid']}_{photo['secret']}_b.jpg"
    return {
        "id": f"flickr-{photo['photoid']}",
        "source": "flickr",
        "run": run,
        "place": place,
        "who": flickr.key("flickr", photo["uid"])[:12],
        "timed": flickr.was_timed(photo),
        "taken": photo["t"].isoformat(),
        "camera": flickr.text(photo["capturedevice"]),
        "licence": f"CC {photo['licenseurl'].split('/')[-3].upper()} 2.0",
        "page": f"https://www.flickr.com/photo.gne?id={photo['photoid']}",
        "url": f"https://live.staticflickr.com/{where}",
    }


def split(found: list[list[dict]], looked_at: set[str]):
    """Whoever is known goes to dev: from a part of ../series that was opened, or because somebody has
    looked at a shot. The others are for the test, with those of ../series' closed part."""
    listed = pl.read_parquet(SERIES / "files.parquet", columns=["who", "part"])
    part = dict(listed.unique().rows())
    known = {r[0]["who"] for r in found if any(p["id"] in looked_at for p in r)}
    known |= {who for who, where in part.items() if where != "test-3"}
    if closed := {who for who in known if part.get(who) == "test-3"}:
        raise SystemExit(f"somebody has looked at photos of the closed part: {closed}")
    for run in found:
        for photo in run:
            photo["part"] = DEV if photo["who"] in known else TEST


def folder(root: Path, photo: dict) -> Path:
    return root / "photos" / photo["part"] / photo["run"]


def download(root: Path, rows: list[dict]) -> list[dict]:
    """Those that came, two at a time"""

    def one(photo):
        path = folder(root, photo) / f"{photo['id']}.jpg"
        there = path.exists() and photo.get("sha256")
        return there or flickr.fetch_photo(photo, folder(root, photo))

    with ThreadPoolExecutor(2) as pool:
        came = list(pool.map(one, rows))
    print(f"{len(rows) - sum(map(bool, came))} of {len(rows)} photos are gone")
    return [photo for photo, ok in zip(rows, came) if ok]


def choose(options):
    looked_at = {
        f"flickr-{i}" for run in json.loads(options.seen.read_text()) for i in run
    }
    found = []
    for run in runs(options.meta):
        name = flickr.key("shoot", run[0]["photoid"])[:12]
        found.append([row(photo, name, i) for i, photo in enumerate(run)])
    split(found, looked_at)
    rows = download(options.dir, [photo for run in found for photo in run])
    came = Counter(photo["run"] for photo in rows)
    whole = {run[0]["run"] for run in found if came[run[0]["run"]] == len(run)}
    print(
        f"{len(whole)} of {len(found)} runs are whole, {len(came) - len(whole)} in part"
    )
    for photo in rows:
        if photo["run"] not in whole:
            (folder(options.dir, photo) / f"{photo['id']}.jpg").unlink()
    rows = [photo for photo in rows if photo["run"] in whole]
    if options.known:
        paths = [folder(options.dir, p) / f"{p['id']}.jpg" for p in rows]
        trained = pl.read_parquet(options.known)["dhash"].to_list()
        near = flickr.closest([flickr.dhash(path) for path in paths], trained)
        copies = {p["run"] for p, (bits, _) in zip(rows, near) if bits <= flickr.SAME}
        print(f"{len(copies)} runs have a photo like one beaker was trained on: out")
        for photo, path in zip(rows, paths):
            if photo["run"] in copies:
                path.unlink()
        rows = [p for p in rows if p["run"] not in copies]
    table = pl.DataFrame([{c: p[c] for c in COLUMNS} for p in rows])
    table = table.sort("part", "who", "run", "place")
    table.write_parquet(LIST, compression="zstd", compression_level=19)
    for part in PARTS:
        some = table.filter(part=part)
        print(f"{part}: {len(some)} photos, {some['run'].n_unique()} runs,", end=" ")
        print(f"{some['who'].n_unique()} people,", Counter(some["licence"]))


def photos(options):
    rows = pl.read_parquet(LIST).with_columns(source=pl.lit("flickr")).to_dicts()
    download(options.dir, [r for r in rows if options.part in (None, r["part"])])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=["choose", "photos"])
    parser.add_argument("dir", type=Path)
    parser.add_argument("meta", type=Path, nargs="?")
    parser.add_argument("seen", type=Path, nargs="?")
    parser.add_argument("--known", type=Path)
    parser.add_argument("--part", choices=PARTS)
    options = parser.parse_args()
    {"choose": choose, "photos": photos}[options.step](options)


if __name__ == "__main__":
    main()
