# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "opencv-python-headless", "pandas", "pillow", "pyarrow", "scipy"]
# ///
"""Photos, and the labels people gave them, to test the detector's rules on.

    uv run models/detector/evaluation/fetch.py --out DIR                  fetch the photos of files.parquet
    uv run models/detector/evaluation/fetch.py --out DIR --select PACKS   choose, split and list them anew

PACKS holds train.parquet, train.bin, test.parquet and test.bin of models/detector/training/pack.py: no photo listed
here may look like one of theirs. PLAN.md says what each source is for.

files.parquet has one row per photo. `split` is dev, test1, test2 or test3; `group` stands for the
photographer or place, and no group is in two splits. `birds_complete`: every bird is boxed.
`parts_complete`: so is every visible head, eye and beak of the boxed birds. `count`: the number of
birds, or -1 if nobody counted them. `sha256` holds the first 16 bytes. `focal35` and `phone`
come from EXIF data, which only Birdsnap's photos still have. `light` is the mean brightness, 0 to 255.
labels.parquet has one row per label, in pixels of the stored photo: `bird` numbers the birds of a
photo, `skip` marks what should be neither missed nor wrong. Eyes and beaks of Birdsnap are points.
"""

import argparse
import csv
import hashlib
import io
import json
import re
import struct
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from xml.etree import ElementTree

import cv2
import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).parent
SPLITS = ("dev", "test1", "dev", "test2", "test3")  # how groups are dealt, in turn
KINDS = ("bird", "head", "eye", "beak")

VOC = "https://thor.robots.ox.ac.uk/pascal/VOC"
VOC_TARS = {
    "voc07": (
        f"{VOC}/voc2007/VOCtrainval_06-Nov-2007.tar",
        f"{VOC}/voc2007/VOCtest_06-Nov-2007.tar",
    ),
    "voc12": (f"{VOC}/voc2012/VOCtrainval_11-May-2012.tar",),
}
PASCAL_PART = "http://roozbehm.info/pascal-parts/trainval.tar.gz"
BIRDSNAP = "https://thomasberg.org/datasets/birdsnap/1.1/birdsnap.tgz"
# Flickr no longer serves the files that the labels were drawn on; this copy has them.
BIRDSNAP_PHOTOS = (
    "https://huggingface.co/datasets/HuggingFaceM4/Birdsnap/resolve/main/images"
)
IBERBIRDS = (
    "https://zenodo.org/api/records/15090760/files/IBERBIRDS_dataset.zip/content"
)
OPEN_IMAGES = "https://storage.googleapis.com/openimages"
OI_PHOTOS = "https://open-images-dataset.s3.amazonaws.com"
DONANA = "https://zenodo.org/api/records/23917216/files/yolo.zip/content"
COMMONS = "https://commons.wikimedia.org/w/api.php"


# The network ------------------------------------------------------------------------------------------

AGENT = {"User-Agent": "beaker-tools/0.1"}
# Seconds between requests to a host. Commons allows clients without contact details ten a minute.
PAUSE = {
    "commons.wikimedia.org": 7,
    "upload.wikimedia.org": 2,
    "zenodo.org": 1.1,
    "huggingface.co": 2,
}
turn, next_turn = defaultdict(threading.Lock), defaultdict(float)


class Gone(Exception):
    pass


def ask(url: str, headers: dict | None = None):
    """An open response. Waits its turn, and as long as a busy server asks."""
    host = urllib.parse.urlsplit(url).hostname
    broken = 0
    for attempt in range(100):
        with turn[host]:
            time.sleep(max(0, next_turn[host] - time.monotonic()))
            next_turn[host] = time.monotonic() + PAUSE.get(host, 0.2)
        try:
            request = urllib.request.Request(url, headers=AGENT | (headers or {}))
            return urllib.request.urlopen(request, timeout=120)
        except urllib.error.HTTPError as error:
            if error.code in (400, 401, 403, 404, 410):
                break
            wait = int(error.headers.get("Retry-After") or min(2**attempt, 300)) + 1
            print(f"{host} says {error.code}: waiting {wait} s", file=sys.stderr)
            time.sleep(wait)
        except OSError:
            broken += 1
            if broken == 6:
                break
            time.sleep(2**broken)
    raise Gone(url)


def download(url: str, offset: int = 0, length: int = 0, deflated: bool = False):
    span = {"Range": f"bytes={offset}-{offset + length - 1}"} if length else None
    for _ in range(3):
        try:
            data = ask(url, span).read()
            break
        except OSError:
            continue
    else:
        raise Gone(url)
    if length and len(data) != length:
        raise Gone(url)
    return zlib.decompressobj(-15).decompress(data) if deflated else data


def keep(path: Path, data: bytes) -> None:
    """Write a file whole or not at all."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_bytes(data)
    part.rename(path)


def cached(out: Path, url: str, name: str) -> Path:
    path = out / "raw" / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        with ask(url) as answer, part.open("wb") as f:
            while block := answer.read(1 << 20):
                f.write(block)
        part.rename(path)
    return path


def filtered(out: Path, url: str, name: str, keep: re.Pattern) -> pd.DataFrame:
    """The rows of a large table that match, without storing the rest."""
    path = out / "raw" / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with ask(url) as answer:
            rows = [next(answer), *(line for line in answer if keep.search(line))]
        path.write_bytes(b"".join(rows))
    return pd.read_csv(path)


class Remote(io.RawIOBase):
    """A file on a server, read in pieces."""

    def __init__(self, url: str):
        self.url, self.at = url, 0
        answer = ask(url, {"Range": "bytes=0-0"})
        self.size = int(answer.headers["Content-Range"].split("/")[1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, offset, whence=0):
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def readinto(self, buffer):
        length = min(len(buffer), self.size - self.at)
        if length:
            buffer[:length] = download(self.url, self.at, length)
            self.at += length
        return length


# Boxes ------------------------------------------------------------------------------------------------


def shared(a, b) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    return max(width, 0) * max(min(a[3], b[3]) - max(a[1], b[1]), 0)


def area(a) -> float:
    return max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)


def iou(a, b) -> float:
    return shared(a, b) / (area(a) + area(b) - shared(a, b))


def share_inside(a, b) -> float:
    return shared(a, b) / area(a)


def contested(labels: list[tuple]) -> int:
    """How many heads, eyes and beaks lie in the boxes of two birds."""
    birds = [box for kind, _, box, _ in labels if kind == "bird"]
    return sum(
        kind != "bird" and sum(share_inside(box, b) >= 0.5 for b in birds) > 1
        for kind, _, box, _ in labels
    )


def photo(key: str, source: str, url: str, group: str, labels=(), **more) -> dict:
    """`labels`: kind, number of the bird, box, and whether to skip it."""
    return {
        "id": key,
        "source": source,
        "url": url,
        "offset": 0,
        "length": 0,
        "deflated": False,
        "group": group,
        "count": -1,
        "birds_complete": False,
        "parts_complete": False,
        "labels": list(labels),
        "stratum": "",
    } | more


def order(key: str) -> str:
    """A fixed shuffle."""
    return hashlib.sha256(f"beaker detector {key}".encode()).hexdigest()


def sample(photos: list[dict], most: int, per_group: int) -> list[dict]:
    seen, kept = Counter(), []
    for p in sorted(photos, key=lambda p: order(p["id"])):
        if len(kept) < most and seen[p["group"]] < per_group:
            seen[p["group"]] += 1
            kept.append(p)
    return kept


# PASCAL VOC, with PASCAL-Part ---------------------------------------------------------------------------


def pascal_parts(out: Path, wanted: set[str]) -> dict[str, list[dict]]:
    from scipy.io import loadmat

    def extent(mask):
        y, x = np.nonzero(mask)
        return tuple(int(v) for v in (x.min(), y.min(), x.max() + 1, y.max() + 1))

    names = {"head": "head", "leye": "eye", "reye": "eye", "beak": "beak"}
    found = {}
    with tarfile.open(cached(out, PASCAL_PART, "pascal-part.tar.gz")) as tar:
        for member in tar:
            if (key := Path(member.name).stem) not in wanted:
                continue
            if not member.name.endswith(".mat"):
                continue
            photo = loadmat(io.BytesIO(tar.extractfile(member).read()))["anno"][0, 0]
            found[key] = [
                {
                    "bird": extent(o["mask"]),
                    "parts": [
                        (names[p["part_name"][0]], extent(p["mask"]))
                        for p in (o["parts"][0] if o["parts"].size else [])
                        if p["part_name"][0] in names
                    ],
                }
                for o in photo["objects"][0]
                if o["class"][0] == "bird"
            ]
    return {key: birds for key, birds in found.items() if birds}


def voc(out: Path) -> list[dict]:
    photos = []
    for source, urls in VOC_TARS.items():
        for url in urls:
            with tarfile.open(cached(out, url, url.rsplit("/", 1)[1])) as tar:
                files = {m.name: m for m in tar}
                for name, member in files.items():
                    # Photos named 2007_… in VOC 2012 are those of VOC 2007.
                    if "/Annotations/" not in name or "/2007_" in name:
                        continue
                    if not name.endswith(".xml"):
                        continue
                    text = tar.extractfile(member).read()
                    if b"<name>bird</name>" not in text:
                        continue
                    tree, stem = ElementTree.fromstring(text), Path(name).stem
                    jpeg = files[name.replace("Annotations", "JPEGImages")[:-3] + "jpg"]
                    owner = tree.findtext("owner/flickrid")
                    birds = [
                        (
                            tuple(
                                float(o.findtext(f"bndbox/{side}"))
                                for side in ("xmin", "ymin", "xmax", "ymax")
                            ),
                            o.findtext("difficult") == "1",
                        )
                        for o in tree.findall("object")
                        if o.findtext("name") == "bird"
                    ]
                    photos.append(
                        photo(
                            f"{source}-{stem}",
                            source,
                            url,
                            f"flickr {owner}" if owner else f"{source} {stem}",
                            [("bird", i, *bird) for i, bird in enumerate(birds)],
                            offset=jpeg.offset_data,
                            length=jpeg.size,
                            birds_complete=True,
                        )
                    )
    parts = pascal_parts(out, {p["id"][6:] for p in photos if p["source"] == "voc12"})
    for p in photos:
        if birds := parts.get(p["id"][6:]) if p["source"] == "voc12" else None:
            others = [
                box
                for _, _, box, _ in p["labels"]
                if all(iou(box, b["bird"]) < 0.5 for b in birds)
            ]
            p["labels"] = [
                *(("bird", i, b["bird"], False) for i, b in enumerate(birds)),
                *(
                    (kind, i, box, False)
                    for i, b in enumerate(birds)
                    for kind, box in b["parts"]
                ),
                *(("bird", len(birds) + i, box, True) for i, box in enumerate(others)),
            ]
            p["parts_complete"] = True
    for p in photos:
        p["count"] = sum(label[0] == "bird" for label in p["labels"])
    return photos


# Birdsnap: one bird per photo, with points on its parts -------------------------------------------------

HEAD_POINTS = (
    "beak crown forehead left_cheek left_eye nape right_cheek right_eye throat".split()
)


def birdsnap(out: Path) -> list[dict]:
    listed = out / "raw" / "birdsnap.json"
    if listed.exists():
        return json.loads(listed.read_text())
    with tarfile.open(cached(out, BIRDSNAP, "birdsnap.tgz")) as tar:
        text = tar.extractfile("birdsnap/images.txt").read().decode()
    rows = {r["md5"]: r for r in csv.DictReader(io.StringIO(text), delimiter="\t")}
    photos = []
    for species in sorted({r["path"].split("/")[0] for r in rows.values()}):
        # A few photos of each species: those at the start of its archive.
        url = f"{BIRDSNAP_PHOTOS}/{species}.tar"
        try:
            start, at = download(url, 0, 4 << 20), 0
        except Gone:
            continue
        while at + 512 <= len(start) and start[at] != 0:
            member = tarfile.TarInfo.frombuf(start[at : at + 512], "utf-8", "replace")
            at += 512
            jpeg = start[at : at + member.size]
            r = rows.get(hashlib.md5(jpeg).hexdigest())
            if r and len(jpeg) == member.size:
                photos.append(birdsnap_photo(r, url, at, member.size))
                keep(place(out, photos[-1]), jpeg)
            at += (member.size + 511) // 512 * 512
    keep(listed, json.dumps(photos).encode())
    return photos


def birdsnap_photo(r: dict, url: str, offset: int, length: int) -> dict:
    points = {
        name: (float(r[f"{name}_x"]), float(r[f"{name}_y"]))
        for name in HEAD_POINTS
        if r[f"{name}_x"] != "null"
    }
    bird = tuple(float(r[f"bb_{k}"]) for k in ("x1", "y1", "x2", "y2"))
    labels = [("bird", 0, bird, False)]
    if len(points) >= 3:
        x, y = zip(*points.values(), strict=True)
        labels.append(("head", 0, (min(x), min(y), max(x), max(y)), False))
    kinds = {"left_eye": "eye", "right_eye": "eye", "beak": "beak"}
    labels += [
        (kind, 0, points[name] * 2, False)
        for name, kind in kinds.items()
        if name in points
    ]
    number = r["url"].rsplit("/", 1)[1].split("_")[0]
    return photo(
        f"birdsnap-{number}",
        "birdsnap",
        url,
        f"birdsnap {number}",
        labels,
        offset=offset,
        length=length,
        parts_complete=True,
    )


# Open Images: photos with one bird, and photos that a machine but no person took for birds --------------

OI_BIRDS = (
    "012074 015p6 01dy8n 01f8m5 05n4y 05z6w 06j2d 09b5t 09csl 09d5_ 09ddx 0ccs93 0dbvp 0dftk 0f6wt 0gv1x "
    "0h23m 0jly1"
).split()


def open_images(out: Path, packed: set[str]) -> list[dict]:
    bird = re.compile(rb",/m/(%s)," % "|".join(OI_BIRDS).encode())
    boxes = pd.concat(
        filtered(out, f"{OPEN_IMAGES}/{path}", f"oi/{split}-box.csv", bird)
        for split, path in (
            ("train", "v6/oidv6-train-annotations-bbox.csv"),
            ("val", "v5/validation-annotations-bbox.csv"),
            ("test", "v5/test-annotations-bbox.csv"),
        )
    )
    said = pd.concat(
        filtered(
            out,
            f"{OPEN_IMAGES}/v7/oidv7-{split}-annotations-human-imagelabels.csv",
            f"oi/{split}-said.csv",
            bird,
        )
        for split in ("train", "val", "test")
    )
    yes = set(said[said.Confidence > 0].ImageID) | set(boxes.ImageID)
    no = said[
        (said.Confidence == 0)
        & (said.LabelName == "/m/015p6")
        & (said.Source == "verification")
        & ~said.ImageID.isin(yes)
    ].ImageID.unique()
    wanted = set(boxes.ImageID) | set(no)
    path = out / "raw" / "oi" / "authors.csv"
    if not path.exists():
        rows = []
        for name in (
            "train/train-images-boxable",
            "validation/validation-images",
            "test/test-images",
        ):
            with ask(f"{OPEN_IMAGES}/2018_04/{name}-with-rotation.csv") as answer:
                head = next(answer)
                rows += [
                    r for r in answer if r[:16].decode("ascii", "replace") in wanted
                ]
        path.write_bytes(b"".join([head, *rows]))
    about = pd.read_csv(path).set_index("ImageID")
    about["group"] = about.AuthorProfileURL.str.extract(r"/people/([^/]+)")[0]
    about = about[about.group.notna()]
    trained = set(about.group[about.index.isin(packed)])
    photos = []
    for key, g in boxes[~boxes.ImageID.isin(packed)].groupby("ImageID"):
        xyxy = g[["XMin", "YMin", "XMax", "YMax"]].to_numpy()
        single = all(iou(xyxy[0], b) >= 0.5 for b in xyxy)  # one bird under two names
        flags = g[["IsDepiction", "IsGroupOf"]].to_numpy()
        if key not in about.index or not single or flags.any():
            continue
        side, a = area(xyxy[0]) ** 0.5, about.loc[key]
        band = int(np.searchsorted([0.1, 0.2, 0.4], side))
        if a.group in trained:
            continue
        photos.append(
            photo(
                f"oi-{key}",
                "openimages",
                f"{OI_PHOTOS}/{a.Subset}/{key}.jpg",
                f"flickr {a.group}",
                [
                    ("bird", 0, tuple(xyxy[0]), False)
                ],  # as shares, until the size is known
                count=1,
                birds_complete=True,
                stratum=f"band {band}",
            )
        )
    kept = []
    for band, most in enumerate((10**9, 300, 300, 300)):
        kept += sample([p for p in photos if p["stratum"] == f"band {band}"], most, 5)
    empty = [
        photo(
            f"oi-{key}",
            "oi-no-bird",
            f"{OI_PHOTOS}/{about.Subset[key]}/{key}.jpg",
            f"flickr {about.group[key]}",
            count=0,
            birds_complete=True,
            parts_complete=True,
        )
        for key in no
        if key in about.index and about.group[key] not in trained
    ]
    return kept + sample(empty, 1500, 5)


# Camera traps of Doñana, day and night ------------------------------------------------------------------


def take(out: Path, p: dict, file: zipfile.ZipInfo) -> dict:
    """Fetch a photo from a remote zip, and note where it lies there."""
    length = 30 + len(file.filename.encode()) + file.compress_size
    blob = download(p["url"], file.header_offset, length + 200)
    start = 30 + sum(struct.unpack("<HH", blob[26:30]))
    p |= {
        "offset": file.header_offset + start,
        "length": file.compress_size,
        "deflated": file.compress_type == 8,
    }
    data = blob[start : start + file.compress_size]
    keep(
        place(out, p),
        zlib.decompressobj(-15).decompress(data) if p["deflated"] else data,
    )
    return p


def donana(out: Path) -> list[dict]:
    listed = out / "raw" / "donana.json"
    if listed.exists():
        return json.loads(listed.read_text())
    remote = Remote(DONANA)
    with zipfile.ZipFile(io.BufferedReader(remote, 1 << 20)) as z:
        files = {i.filename: i for i in z.infolist()}
        path = out / "raw" / "donana.csv"
        if not path.exists():
            path.write_bytes(z.read("additional_info/lists/DNP_DS_public.csv"))
    rows = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    photos = []
    for key, g in rows[rows.category == "Ave"].groupby("path"):
        file = files.get(f"{key}.jpg") or files.get(f"{key}.JPG")
        place = re.search(r"rev\d+__.+__(\d+)_(\d{8}) \(", key)
        if not file or not place:
            continue
        labels = [
            ("bird", i, (x - w / 2, y - h / 2, x + w / 2, y + h / 2), False)
            for i, (x, y, w, h) in enumerate(
                g[
                    ["bbox_x_center", "bbox_y_center", "bbox_width", "bbox_height"]
                ].to_numpy()
            )
        ]
        photos.append(
            photo(
                f"donana-{zlib.crc32(key.encode()):08x}",
                "donana",
                DONANA,
                f"donana {place[1]}",
                labels,
                file=file,
                day=place[2],
                count=len(g),
                birds_complete=True,
            )
        )
    # At most two photos of a place's day, and 40 of a place: the rest repeat them.
    days, kept = Counter(), []
    for p in sorted(photos, key=lambda p: (-min(p["count"], 2), order(p["id"]))):
        days[p["group"], p["day"]] += 1
        if days[p["group"], p["day"]] <= 2:
            kept.append(p)
    kept = sample(kept, 10**9, 40)
    for p in kept:
        take(out, p, p.pop("file"))
    keep(listed, json.dumps(kept, default=float).encode())
    return kept


# IBERBIRDS: large birds far away in the sky -------------------------------------------------------------


def iberbirds(out: Path) -> list[dict]:
    listed = out / "raw" / "iberbirds.json"
    if listed.exists():
        return json.loads(listed.read_text())
    photos, texts, seen = [], {}, {}
    with zipfile.ZipFile(io.BufferedReader(Remote(IBERBIRDS), 1 << 18)) as z:
        files = sorted(z.infolist(), key=lambda i: i.header_offset)
        for i in files:
            path = Path(i.filename)
            if path.suffix == ".txt" and "labels" in path.parts:
                texts[path.parent.name, path.stem] = z.read(i).decode()
            elif path.suffix == ".txt":
                # Photo, number in the Macaulay Library, and the outing (one observer's day).
                # The other photos are iNaturalist's, which may be in other tests.
                species = path.stem.replace("Neoprhon", "Neophron")
                rows = re.findall(r"(?m)^(\d+)\s+ML\d+\s+(S\d+)", z.read(i).decode())
                seen |= {(species, name): outing for name, outing in rows}
    with zipfile.ZipFile(io.BufferedReader(Remote(IBERBIRDS), 1 << 12)) as z:
        pictures = [i for i in files if i.filename.endswith(".png")]
        for file in sorted(pictures, key=lambda i: order(i.filename)):
            species, name = Path(file.filename).parent.name, Path(file.filename).stem
            if (species, name) not in seen:
                continue
            with z.open(file) as f:
                size = struct.unpack(">II", f.read(24)[16:])
            if max(size) < 1200:  # too small for tiles
                continue
            boxes = [
                [float(v) for v in line.split()[1:]]
                for line in texts[species, name].splitlines()
                if line
            ]
            key = f"iberbirds-{species.lower().replace('_', '-')}-{name}"
            labels = [
                ("bird", i, (x - w / 2, y - h / 2, x + w / 2, y + h / 2), False)
                for i, (x, y, w, h) in enumerate(boxes)
            ]
            p = photo(
                key, "iberbirds", IBERBIRDS, f"ebird {seen[species, name]}", labels
            )
            p |= {"count": len(boxes), "birds_complete": True}
            photos.append(take(out, p, file))
            if len(photos) == 400:
                break
    keep(listed, json.dumps(photos).encode())
    return photos


# Wikimedia Commons: several birds in full-size photos, counted but not boxed -----------------------------

NOT_PHOTOS = set(
    "art arts cage cages cockatiels coins country dead drawings eggs heraldry illustrations insects logos "
    "museums nests paintings sculptures skulls stamps statues taxidermied videos budgerigars".split()
)


def commons_api(**query) -> dict:
    query = {"action": "query", "format": "json", "formatversion": 2} | query
    while True:
        answer = json.load(ask(f"{COMMONS}?{urllib.parse.urlencode(query)}"))
        if "error" not in answer:
            return answer
        time.sleep(60)


def commons_pages(numbers: list[int]) -> list[dict]:
    pages = []
    for i in range(0, len(numbers), 50):
        answer = commons_api(
            pageids="|".join(map(str, numbers[i : i + 50])),
            prop="imageinfo",
            iiprop="url|size|mime|user|extmetadata",
        )
        pages += answer["query"]["pages"]
    return pages


def commons_url(info: dict) -> str | None:
    """Commons asks programs to fetch these sizes, not originals."""
    size = max((w for w in (1920, 3840) if w < info.get("width", 0)), default=0)
    if info.get("mime") != "image/jpeg" or not size:
        return None
    folder, name = info["url"].split("?")[0].rsplit("/", 1)
    folder = folder.replace("/commons/", "/commons/thumb/")
    return f"{folder}/{name}/{size}px-{name}"


def commons(out: Path) -> list[dict]:
    path = out / "raw" / "commons.json"
    if not path.exists():
        listed = {}
        for count in range(2, 13):
            seen, todo = set(), [(f"Category:{count} birds", 0)]
            while todo and len(seen) < 40:
                category, depth = todo.pop(0)
                if category in seen:
                    continue
                seen.add(category)
                more = {}
                while more is not None:
                    answer = commons_api(
                        list="categorymembers",
                        cmtitle=category,
                        cmtype="file|subcat",
                        cmprop="ids|title|type",
                        cmlimit=500,
                        **more,
                    )
                    for m in answer["query"]["categorymembers"]:
                        if m["type"] == "file":
                            listed.setdefault(m["pageid"], set()).add(count)
                        elif depth < 2 and not NOT_PHOTOS & set(
                            m["title"].lower().split()
                        ):
                            todo.append((m["title"], depth + 1))
                    more = answer.get("continue")
        counts = {k: v.pop() for k, v in listed.items() if len(v) == 1}
        chosen = []
        for few, many, most in ((2, 2, 1100), (3, 3, 500), (4, 4, 350), (5, 12, 650)):
            pool = [k for k, n in counts.items() if few <= n <= many]
            chosen += sorted(pool, key=lambda k: order(f"commons-{k}"))[:most]
        pages = [p | {"count": counts[p["pageid"]]} for p in commons_pages(chosen)]
        keep(path, json.dumps(pages).encode())
    photos = []
    for page in json.loads(path.read_text()):
        info = page.get("imageinfo", [{}])[0]
        about = json.dumps(info).lower()
        url = commons_url(info)
        if not url:
            continue
        # iNaturalist's photos may be in other tests.
        if re.search(
            "inaturalist|painting|engraving|illustration|lithograph|biodiversity heritage",
            about,
        ):
            continue
        artist = info["extmetadata"].get("Artist", {}).get("value", "")
        flickr = re.search(r"flickr\.com/(?:people|photos)/([^/\"]+)", artist)
        person = re.sub(r"<[^>]+>", "", artist).strip().lower() or info["user"]
        photos.append(
            photo(
                f"commons-{page['pageid']}",
                "commons",
                url,
                f"flickr {flickr[1]}" if flickr else f"commons {person}",
                count=page["count"],
                stratum=f"{min(page['count'], 5)} birds",
            )
        )
    many = sample([p for p in photos if p["count"] > 2], 600, 6)
    return many + sample([p for p in photos if p["count"] == 2], 600 - len(many), 6)


# Checking, near-duplicates and the split ------------------------------------------------------------------


def thumb(jpeg: bytes) -> np.ndarray | None:
    grey = cv2.imdecode(
        np.frombuffer(jpeg, np.uint8),
        cv2.IMREAD_REDUCED_GRAYSCALE_4 | cv2.IMREAD_IGNORE_ORIENTATION,
    )
    if grey is None:
        return None
    return cv2.resize(grey, (32, 32), interpolation=cv2.INTER_AREA)


def pack_thumbs(out: Path, packs: Path) -> np.ndarray:
    path = out / "raw" / "pack-thumbs.npy"
    if not path.exists():
        found = []
        for split in ("train", "test"):
            table = pd.read_parquet(
                packs / f"{split}.parquet", columns=["offset", "size"]
            )
            with (packs / f"{split}.bin").open("rb") as f:
                for offset, size in zip(table.offset, table["size"], strict=True):
                    f.seek(offset)
                    found.append(thumb(f.read(size)))
        np.save(path, np.stack(found))
    return np.load(path)


def unit(thumbs: np.ndarray) -> np.ndarray:
    """Rows whose product is the correlation of two pictures' edges, which flat skies share less."""
    x = thumbs.astype(np.float32)
    x = np.concatenate(
        [
            np.diff(x, axis=1).reshape(len(x), -1),
            np.diff(x, axis=2).reshape(len(x), -1),
        ],
        1,
    )
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)


# Copies score above 0.95; two birds alone in the sky reach 0.85.
SAME_PICTURE = 0.9


def alike(a: np.ndarray, b: np.ndarray) -> list[tuple[int, int]]:
    """Pairs that show the same picture, mirrored ones included."""
    right, pairs = unit(b), set()
    for picture in (a, a[:, :, ::-1]):
        for start in range(0, len(a), 512):
            match = unit(picture[start : start + 512]) @ right.T
            pairs |= {
                (int(i) + start, int(j)) for i, j in np.argwhere(match > SAME_PICTURE)
            }
    return sorted(pairs)


NOBODY = re.compile(
    r"^(\W*(copyright|all rights reserved|\(c\)|\d{4})\W*)+$|picasa|unknown|camera|owner|user|name"
)


def look(p: dict, jpeg: bytes) -> bool:
    """Fill in what only the photo tells. False if its labels cannot fit it."""
    picture = Image.open(io.BytesIO(jpeg))
    exif = picture.getexif()
    if exif.get(0x0112, 1) != 1 and p["labels"]:
        return False
    p["width"], p["height"] = picture.size
    lens = exif.get_ifd(0x8769)
    # Whoever took it, and the camera and day: what tells photographers apart when no list does.
    who = [str(exif.get(tag) or "").strip().lower() for tag in (0x013B, 0x8298)]
    when = f"{exif.get(0x0110)} {str(lens.get(0x9003))[:10]}"
    p["also"] = [f"exif {w}" for w in who if len(w) > 3 and not NOBODY.search(w)]
    if exif.get(0x0110) and lens.get(0x9003) and p["source"] != "donana":
        p["also"].append(f"exif {when}")
    p["focal35"] = int(lens.get(0xA405) or 0)
    p["phone"] = bool(
        re.search(
            "apple|samsung|huawei|xiaomi|google|oneplus", str(exif.get(0x010F)).lower()
        )
    )
    small = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_COLOR_8)
    if small is None:
        return False
    p["light"] = int(small.mean())
    p["grey"] = bool(
        np.ptp(small.astype(int), axis=2).mean() < 4
    )  # infrared, black and white
    if p["source"] in ("openimages", "donana", "iberbirds"):
        size = (*picture.size, *picture.size)
        p["labels"] = [
            (kind, bird, tuple(np.multiply(box, size)), skip)
            for kind, bird, box, skip in p["labels"]
        ]
    edge = 0.02 * max(picture.size)
    return all(
        box[0] >= -edge
        and box[1] >= -edge
        and box[2] <= picture.width + edge
        and box[3] <= picture.height + edge
        for _, _, box, _ in p["labels"]
    )


def place(out: Path, p: dict) -> Path:
    suffix = "png" if p["source"] == "iberbirds" else "jpg"
    return out / "photos" / p["source"] / f"{p['id']}.{suffix}"


def fetch(out: Path, p: dict) -> bytes | None:
    path = place(out, p)
    if not path.exists():
        try:
            keep(path, download(p["url"], p["offset"], p["length"], p["deflated"]))
        except Gone as error:
            print(f"cannot fetch {p['id']}: {error}", file=sys.stderr)
            return None
    return path.read_bytes()


def by_source(work, photos: list[dict]) -> list:
    """Run `work` on each photo: sources side by side, each source's photos one after the other."""
    sources = defaultdict(list)
    for i, p in enumerate(photos):
        sources[p["source"]].append(i)
    results = [None] * len(photos)

    def run(numbers):
        for i in numbers:
            results[i] = work(photos[i])

    with ThreadPoolExecutor(len(sources)) as pool:
        list(pool.map(run, sources.values()))
    return results


# Photos of sealed parts that somebody saw while the split was being written.
OPENED = {
    "birdsnap-8058465835",
    "donana-8760a1c6",
    "donana-5d9d989c",
    "donana-7da03d0e",
    "donana-ba0784b3",
}

# Photos of the parts still shut whose photographers are in the training pack. Commons names them under
# "Credit", which commons() does not read; that was found after the split was made and used.
TRAINED_ON = {
    "commons-15074332",
    "commons-24490379",
    "commons-25293766",
    "commons-25332727",
    "commons-25741936",
    "commons-27827441",
    "commons-42875177",
    "commons-59889597",
    "commons-63875366",
    "commons-64946518",
    "commons-87353194",
    "commons-129220493",
    "commons-148287844",
    "commons-152556996",
    "commons-152557166",
    "commons-152557201",
    "commons-152557211",
    "commons-152557212",
    "commons-152557213",
}


def select(out: Path, packs: Path) -> None:
    packed = pd.concat(
        pd.read_parquet(packs / f"{split}.parquet", columns=["id"])
        for split in ("train", "test")
    ).id
    packed = set(packed[packed.str.startswith("oi-")].str[3:])
    told = Counter()

    def visit(p: dict) -> np.ndarray | None:
        jpeg = fetch(out, p)
        if not jpeg:
            told[p["source"], "cannot be fetched"] += 1
            return None
        try:
            fits = look(p, jpeg)
        except (OSError, SyntaxError, ValueError):
            fits = False
        if not fits:
            told[p["source"], "unreadable, turned, or labels outside"] += 1
            return None
        p["sha256"] = hashlib.sha256(jpeg).digest()[:16]
        return thumb(jpeg)

    def visit_all(find) -> list[tuple[dict, np.ndarray]]:
        seen = [(p, visit(p)) for p in find(out)]
        print(f"{seen[-1][0]['source']}: {len(seen)} candidates", flush=True)
        return [(p, t) for p, t in seen if t is not None]

    finders = (
        voc,
        birdsnap,
        partial(open_images, packed=packed),
        donana,
        iberbirds,
        commons,
    )
    with ThreadPoolExecutor(len(finders)) as pool:
        photos, thumbs = zip(
            *(one for some in pool.map(visit_all, finders) for one in some), strict=True
        )
    thumbs = np.stack(thumbs)
    trained = {i for i, _ in alike(thumbs, pack_thumbs(out, packs))}
    for i in trained:
        told[photos[i]["source"], "looks like a photo of the packs"] += 1

    # One picture in two sources stays once; look-alikes and photographers stay together.
    parent = {}

    def root(x):
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x

    for p in photos:
        for name in p["also"]:
            parent[root(name)] = root(p["group"])
    double = set()
    for i, j in alike(thumbs, thumbs):
        # All of Doñana's night photos look alike, and its places are known.
        nights = photos[i]["source"] == photos[j]["source"] == "donana"
        if i < j and not {i, j} & trained and not nights:
            parent[root(photos[j]["group"])] = root(photos[i]["group"])
            if i not in double and photos[i]["source"] != photos[j]["source"]:
                double.add(j)
                told[photos[j]["source"], "is in another source too"] += 1
    photos = [p for i, p in enumerate(photos) if i not in trained | double]
    groups = defaultdict(list)
    for p in photos:
        groups[root(p["group"])].append(p)
    if len(groups) < 5:
        raise SystemExit("too few groups to split")

    # The groups of each source are dealt in a fixed order within strata, so that the parts are alike.
    rank = {
        source: i for i, source in enumerate(dict.fromkeys(p["source"] for p in photos))
    }
    strata = defaultdict(list)
    for name, members in groups.items():
        source = min((p["source"] for p in members), key=rank.get)
        own = [p for p in members if p["source"] == source]
        first = min(
            own,
            key=lambda p: (not contested(p["labels"]), p["count"] < 2, order(p["id"])),
        )
        birds = "contested" if contested(first["labels"]) else str(first["count"] > 1)
        size = min(len(own), 10) // 3
        strata[source, birds, first["stratum"], size].append(name)
    turns = Counter()
    for (source, *_), names in sorted(strata.items()):
        for name in sorted(names, key=order):
            split = SPLITS[turns[source] % len(SPLITS)]
            turns[source] += 1
            for p in groups[name]:
                p["split"] = split
                # No names of people in the list, nor file names that hold them.
                p["group"] = order(name)[:10]
                if p["source"] == "commons":
                    p["url"] = f"https://commons.wikimedia.org/?curid={p['id'][8:]}"

    photos = [p for p in photos if p["id"] not in OPENED | TRAINED_ON]
    labels = pd.DataFrame(
        [
            (p["id"], KINDS.index(kind), bird, *box, skip)
            for p in photos
            for kind, bird, box, skip in p["labels"]
        ],
        columns=["id", "kind", "bird", "x0", "y0", "x1", "y1", "skip"],
    )
    labels = labels.astype(dict.fromkeys(("x0", "y0", "x1", "y1"), "float32")).round(1)
    labels.astype({"kind": "int8", "bird": "int16"}).to_parquet(
        HERE / "labels.parquet", compression="zstd", index=False
    )
    columns = (
        "id source split group url offset length deflated sha256 width height count birds_complete "
        "parts_complete focal35 phone light grey"
    ).split()
    files = pd.DataFrame(photos)[columns].sort_values(["source", "id"])
    files.to_parquet(HERE / "files.parquet", compression="zstd", index=False)
    for (source, reason), number in sorted(told.items()):
        print(f"{source}: {number} dropped, {reason}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--select", type=Path, metavar="PACKS")
    parser.add_argument("--splits", nargs="+", default=sorted(set(SPLITS)))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.select:
        select(args.out, args.select)
    files = pd.read_parquet(HERE / "files.parquet")
    photos = files[files.split.isin(args.splits)].to_dict("records")
    absent = {
        int(p["id"][8:]): p
        for p in photos
        if p["source"] == "commons" and not place(args.out, p).exists()
    }
    for page in commons_pages(list(absent)):
        absent[page["pageid"]]["url"] = commons_url(page["imageinfo"][0]) or ""

    def right(p: dict) -> bool:
        jpeg = fetch(args.out, p)
        return bool(jpeg) and hashlib.sha256(jpeg).digest()[:16] == p["sha256"]

    good = by_source(right, photos)
    for p, fine in zip(photos, good, strict=True):
        if not fine:
            print(f"{p['id']} is missing or has changed", file=sys.stderr)
    print(f"{sum(good)} of {len(photos)} photos")
    print(files.groupby(["source", "split"]).size().unstack())


if __name__ == "__main__":
    main()
