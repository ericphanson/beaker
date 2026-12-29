"""Download the photos of a list and pack them for train.py: small.parquet, and all photos in small.bin.

    python gather.py photos.parquet --out DIR/small.parquet [--processes 8] [--only SOURCE...]

The list has the columns of small.parquet (see label.py), and for each photo its `url` and `url2`, or `start` and `length`
for a part of a larger file. {PACK}, {FLOCK} and similar names in a URL come from the environment, so that the list has no
private addresses. `most` is the longest side: larger photos are shrunk, all others are kept as they are. Boxes in the
list are in pixels of the packed photo if it has a width, and fractions of the photo otherwise.

With --labels, tables of labels that were made for another pack of the same photos (small.parquet, small-val2.parquet) are
written next to the new pack with the places of its photos.

Photos that cannot be downloaded any more are left out. If you start it again with the same arguments, it only downloads
what is missing.
"""

import argparse
import hashlib
import http.client
import io
import multiprocessing
import os
import random
import ssl
import threading
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np
import pandas as pd
from PIL import Image

QUALITY = 92
local = threading.local()


def read(url: str, start: int = 0, length: int = 0) -> bytes | None:
    """The bytes, or None if the photo is gone. Connections stay open for the next photo."""
    parts = urlsplit(url)
    pool = local.__dict__.setdefault("pool", {})
    headers = {"User-Agent": "beaker-tools/0.1"}
    if length:
        headers["Range"] = f"bytes={start}-{start + length - 1}"
    for attempt in range(6):
        link = pool.pop(parts.netloc, None)
        try:
            if link is None:
                secure = parts.scheme == "https"
                kind = (
                    http.client.HTTPSConnection
                    if secure
                    else http.client.HTTPConnection
                )
                more = {"context": ssl.create_default_context()} if secure else {}
                link = kind(parts.netloc, timeout=30, **more)
            path = parts.path + (f"?{parts.query}" if parts.query else "")
            link.request("GET", path, headers=headers)
            answer = link.getresponse()
            data = answer.read()
            pool[parts.netloc] = link
            local.status = answer.status
            if answer.status in (200, 206):
                return data
            if answer.status in (301, 302, 400, 403, 404, 410):
                return None
        except (OSError, http.client.HTTPException) as problem:
            local.status = type(problem).__name__
        time.sleep((0.2, 1, 3, 8, 15, 0)[attempt] * random.uniform(0.7, 1.3))
    return None


def fitted(jpeg: bytes, most: int) -> tuple[bytes, int, int] | None:
    """The photo with at most `most` pixels on its longer side, its width and its height."""
    try:
        picture = Image.open(io.BytesIO(jpeg))
        width, height = picture.size
        turned = picture.getexif().get(0x0112, 1) not in (0, 1)
        plain = picture.format == "JPEG" and picture.mode == "RGB"
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return None
    if plain and not turned and max(width, height) <= most:
        whole = (
            b"\xff\xd9" in jpeg[-4096:]
        )  # otherwise the download or the file is cut off
        return (jpeg, width, height) if whole else None
    if turned:  # the boxes of people may be for either way
        return None
    flag = cv2.IMREAD_COLOR
    if max(width, height) / 2 >= most:
        flag = cv2.IMREAD_REDUCED_COLOR_2
    photo = cv2.imdecode(
        np.frombuffer(jpeg, np.uint8), flag | cv2.IMREAD_IGNORE_ORIENTATION
    )
    if photo is None:
        return None
    scale = min(1, most / max(width, height))
    width, height = max(1, round(width * scale)), max(1, round(height * scale))
    photo = cv2.resize(photo, (width, height), interpolation=cv2.INTER_AREA)
    good, jpeg = cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
    return (jpeg.tobytes(), width, height) if good else None


def work(jobs, out: Path, end, threads: int, results) -> None:
    cv2.setNumThreads(1)
    file = os.open(out, os.O_WRONLY)
    turn, done, why = iter(jobs), [], Counter()
    lock = threading.Lock()

    def run() -> None:
        while True:
            with lock:
                job = next(turn, None)
            if job is None:
                return
            row, urls, start, length, most = job
            local.status = "no address"
            for url in filter(None, urls):
                local.status = "broken"
                jpeg = read(url, start, length)
                packed = fitted(jpeg, most) if jpeg else None
                if packed:
                    break
            else:
                with lock:
                    why[str(local.status)] += 1
                continue
            data, width, height = packed
            with end.get_lock():
                offset = end.value
                end.value += len(data)
            os.pwrite(file, data, offset)
            digest = hashlib.sha256(data).hexdigest()[:16]
            with lock:
                done.append((row, offset, len(data), width, height, digest))
                if len(done) >= 200:
                    results.put(("some", done.copy()))
                    done.clear()

    workers = [threading.Thread(target=run) for _ in range(threads)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    results.put(("some", done))
    results.put(("end", why))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("list", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--processes", type=int, default=8)
    parser.add_argument("--threads", type=int, default=24, help="of each process")
    parser.add_argument("--only", nargs="+", help="sources")
    parser.add_argument("--first", type=int, help="only so many photos, for a trial")
    parser.add_argument("--labels", type=Path, nargs="+", default=[])
    args = parser.parse_args()
    table = pd.read_parquet(args.list)
    if args.only:
        table = table[table.source.isin(args.only)]
    table = table.reset_index(drop=True)
    photos, part = args.out.with_suffix(".bin"), args.out.with_suffix(".part.parquet")
    have = pd.read_parquet(part) if part.exists() else None
    if not photos.exists():
        photos.touch()
        have = None
    ready = set(have.id) if have is not None else set()
    todo = np.flatnonzero(~table.id.isin(ready))
    todo = np.random.default_rng(0).permutation(todo)[: args.first]
    names = {
        k: v for k, v in os.environ.items() if k.isupper() and v.startswith("http")
    }

    def address(url: str) -> str:
        if not isinstance(url, str):
            return ""
        for name, value in names.items() if "{" in url else ():
            url = url.replace("{" + name + "}", value)
        return url

    ranged = "start" in table
    jobs = [
        (
            int(i),
            (address(table.url.iat[i]), address(table.url2.iat[i])),
            int(table.start.iat[i]) if ranged else 0,
            int(table.length.iat[i]) if ranged else 0,
            int(table.most.iat[i]) if "most" in table else 1024,
        )
        for i in todo
    ]
    end = multiprocessing.Value("q", photos.stat().st_size)
    results = multiprocessing.Queue()
    workers = [
        multiprocessing.Process(
            target=work,
            args=(jobs[k :: args.processes], photos, end, args.threads, results),
        )
        for k in range(args.processes)
    ]
    for w in workers:
        w.start()
    since, running, rows, why, said = time.time(), len(workers), [], Counter(), 0

    def save() -> pd.DataFrame:
        new = pd.DataFrame(
            rows, columns=["row", "offset", "size", "width", "height", "sha"]
        )
        new.insert(0, "id", table.id.to_numpy()[new.pop("row").to_numpy(int)])
        every = new if have is None else pd.concat([have, new], ignore_index=True)
        every.to_parquet(part)
        return every

    while running:
        kind, what = results.get()
        if kind == "end":
            running, why = running - 1, why + what
            continue
        rows += what
        if time.time() - said > 20:
            said, speed = time.time(), len(rows) / (time.time() - since)
            left = (len(jobs) - len(rows)) / max(speed, 1e-9) / 60
            size = end.value / 1e9
            print(
                f"{len(rows)} of {len(jobs)}, {speed:.0f} photos/s, {size:.1f} GB, {left:.0f} minutes left",
                flush=True,
            )
            if len(rows) % 7 == 0:
                save()
    every = save().drop_duplicates("id")
    print("not packed:", dict(why.most_common(8)))
    facts = every.set_index("id")
    new = table.drop(columns=["offset", "size"], errors="ignore")
    if "width" in new:  # boxes are in pixels already
        new = new.drop(columns=["width", "height"])
    else:
        new = new[new.id.isin(facts.index)]
        size = facts.loc[new.id, ["width", "height"]].to_numpy(float)
        for name in ("boxes", "ignore", "skip"):
            if name in new:
                new[name] = [
                    (np.reshape(b, (-1, 4)) * [w, h, w, h]).astype(np.float32).ravel()
                    for b, (w, h) in zip(new[name], size, strict=True)
                ]
    new = new.merge(every.drop(columns="sha"), on="id")
    new.to_parquet(args.out)
    for path in args.labels:
        labels = pd.read_parquet(path)
        places = facts.reindex(labels.id)
        same = (places.width.to_numpy() == labels.width) & (
            places.height.to_numpy() == labels.height
        )
        print(path.name, len(labels), "photos,", int((~same).sum()), "of them missing")
        for name in ("offset", "size"):
            labels[name] = places[name].fillna(0).to_numpy().astype(np.int64)
        labels[same].reset_index(drop=True).to_parquet(args.out.parent / path.name)
    print(
        new.groupby("source").agg(
            photos=("id", "size"), gb=("size", lambda s: s.sum() / 1e9)
        )
    )
    print(f"{len(new)} of {len(table)} photos in {time.time() - since:.0f} s")


if __name__ == "__main__":
    main()
