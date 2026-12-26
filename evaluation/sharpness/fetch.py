# /// script
# requires-python = ">=3.12"
# dependencies = ["httpx", "numpy", "opencv-python-headless", "polars"]
# ///
"""Download the photos of files.parquet and check that they are the ones that were chosen.

    uv run fetch.py FOLDER                      # everything
    uv run fetch.py FOLDER --split dev          # the photos that may be looked at
    uv run fetch.py FOLDER --split test1        # when that part is opened: write it in OPENED.md

Photos go to FOLDER/<split>/<source>/. A photo that a site no longer has is reported and left out.
What is there already is not fetched again, so it can be stopped at any time. Wikimedia Commons is
slow: at least three and a half hours for its photos in one part.
"""

import argparse
import hashlib
import struct
import sys
import tarfile
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import httpx
import numpy as np
import polars as pl

HERE = Path(__file__).parent
AGENT = {"User-Agent": "beaker-tools/0.1"}
# Sites get at most two requests at a time. Wikimedia refuses originals for ten minutes to a program
# that gives no contact details and asks every 20 seconds, or shares its address with one that does.
WIKIMEDIA = threading.Lock()
PAUSE = 50


def client() -> httpx.Client:
    return httpx.Client(headers=AGENT, timeout=120, follow_redirects=True)


def get(web: httpx.Client, url: str, **headers) -> bytes:
    if "wikimedia" in url:
        with WIKIMEDIA:
            time.sleep(PAUSE)
            return patient(web, url, headers)
    return patient(web, url, headers)


def patient(web: httpx.Client, url: str, headers: dict) -> bytes:
    for attempt in range(6):
        try:
            answer = web.get(url, headers=headers)
        except httpx.TransportError:
            time.sleep(5 * 2**attempt)
            continue
        if answer.status_code in (200, 206):
            return answer.content
        if answer.status_code in (403, 404, 410):
            break
        wait = max(int(answer.headers.get("retry-after", 0)), 30 * 2**attempt)
        print(f"{answer.status_code}, waiting {wait} s: {url[:120]}", flush=True)
        time.sleep(wait)
    raise LookupError(f"{url}: no answer")


def member(web: httpx.Client, url: str, offset: int, packed: int) -> bytes:
    """One file out of a zip archive on a server, without the rest of the archive."""
    end = offset + 30 + 1024 + packed
    data = get(web, url, Range=f"bytes={offset}-{end}")
    _, _, _, method, *_, name, extra = struct.unpack("<4sHHHHHIIIHH", data[:30])
    data = data[30 + name + extra :][:packed]
    return zlib.decompress(data, -15) if method == 8 else data


def eight_bits(png: bytes) -> bytes:
    """A 16-bit photo as an 8-bit PNG."""
    pixels = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
    pixels = (pixels.astype(np.uint32) * 255 + 32767) // 65535
    return cv2.imencode(".png", pixels.astype(np.uint8))[1].tobytes()


def checksum(source: str, data: bytes, kind: str = "sha256") -> str:
    """Of the file, or of its pixels where we wrote the file ourselves."""
    if source == "dpdd":
        data = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR).tobytes()
    return f"{kind}:{hashlib.new(kind, data).hexdigest()}"


def big_file(web: httpx.Client, url: str, to: Path) -> Path:
    if not to.exists():
        to.parent.mkdir(parents=True, exist_ok=True)
        half = to.with_suffix(".part")
        with web.stream("GET", url) as answer, half.open("wb") as f:
            answer.raise_for_status()
            for chunk in answer.iter_bytes(1 << 20):
                f.write(chunk)
        half.rename(to)
    return to


def out_of_archives(web: httpx.Client, files: pl.DataFrame, temporary: Path):
    """(row, bytes) of the photos that come in large files, each of which is deleted after use."""
    for (url,), rows in files.group_by("url", maintain_order=True):
        archive = big_file(web, url, temporary / url.rsplit("/", 1)[1])
        wanted = {row["member"]: row for row in rows.iter_rows(named=True)}
        if archive.suffix == ".parquet":
            for i, pair in enumerate(pl.read_parquet(archive).iter_rows(named=True)):
                for kind in ("source", "target"):
                    if row := wanted.get(f"{i}/{kind}"):
                        yield row, eight_bits(pair[kind]["bytes"])
        else:
            with tarfile.open(archive) as tar:
                for info in tar:
                    if row := wanted.get(info.name):
                        yield row, tar.extractfile(info).read()
        archive.unlink()


def main():
    arguments = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    arguments.add_argument("folder", type=Path)
    arguments.add_argument("--split", choices=["dev", "test1", "test2", "test3"])
    arguments.add_argument("--not", dest="without", help="leave out this source")
    arguments.add_argument("--list", type=Path, default=HERE / "files.parquet")
    options = arguments.parse_args()

    files = pl.read_parquet(options.list)
    if options.split:
        files = files.filter(pl.col("split") == options.split)
    if options.without:
        files = files.filter(pl.col("source") != options.without)
    here = [(options.folder / path).exists() for path in files["path"]]
    todo = files.filter(~pl.Series(here, dtype=pl.Boolean))
    print(f"{len(files)} photos, {len(todo)} to fetch")
    failed = []

    def save(row, data):
        known = row.get("checksum")
        if known and checksum(row["source"], data, known.partition(":")[0]) != known:
            return failed.append((row["id"], "has changed"))
        path = options.folder / row["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        half = path.with_suffix(".part")
        half.write_bytes(data)
        half.rename(path)

    def fetch(row):
        try:
            if row["packed"] is None:
                data = get(web, row["url"])
            else:
                data = member(web, row["url"], row["offset"], row["packed"])
            save(row, data)
        except (LookupError, zlib.error) as problem:
            failed.append((row["id"], str(problem)))

    with client() as web:
        single = todo.filter(
            pl.col("member").is_null() | pl.col("packed").is_not_null()
        )
        with ThreadPoolExecutor(2) as pool:
            for i, _ in enumerate(pool.map(fetch, single.iter_rows(named=True)), 1):
                if i % 200 == 0:
                    print(f"{i} of {len(single)}", flush=True)
        together = todo.filter(
            pl.col("member").is_not_null() & pl.col("packed").is_null()
        )
        for row, data in out_of_archives(web, together, options.folder / "archives"):
            save(row, data)
    for name, problem in failed:
        print(f"{name}: {problem}", file=sys.stderr)
    print(f"{len(failed)} failed")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
