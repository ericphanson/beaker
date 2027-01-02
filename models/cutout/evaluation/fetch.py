# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "numpy>=2", "opencv-python-headless", "pillow", "polars", "pyarrow", "pycocotools", "requests",
#   "scipy",
# ]
# ///
"""Fetch the photos and masks that the cutout rules are evaluated on, and check them.

    uv run --with-requirements fetch.py python -I fetch.py DATA

gets every photo of `files.parquet` into `DATA/dev`, `DATA/sealed-1`, `-2`, `-3` and `-4`, and
compares photos and labels with the list. `--rebuild PACK` makes the list of the first four parts
anew: PACK is the folder with the packs of `models/detector/training/pack.py`, whose photos must not appear here.
`--add PACK` made the list of `sealed-4`, which came later and from other sources, and leaves the
others as they are.

A label is a PNG as large as its photo: 0 is background, 1 to 253 are birds, 254 is a bird that has
only a box, 255 is a border that the annotators left open. Photos without birds have none, and
neither have the photos from iNaturalist, which nobody has outlined yet.
"""

import argparse
import hashlib
import io
import json
import math
import re
import shutil
import tarfile
import threading
import time
import zipfile
from bisect import bisect
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import polars as pl
import pyarrow.parquet as pq
import requests
from PIL import Image
from pycocotools import mask as rle
from scipy.io import loadmat

HERE = Path(__file__).parent
PARTS = ("dev", "sealed-1", "sealed-2", "sealed-3")
LATER = "sealed-4"
SALT = "beaker cutout 1"
BOX_ONLY, OPEN = 254, 255

OPEN_IMAGES = "https://storage.googleapis.com/openimages/"
HUB = "https://huggingface.co/datasets/"
ENTITY = "https://github.com/adobe-research/EntitySeg-Dataset/releases/download/v1.0/"
VOC = "https://thor.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar"
SBD = (
    "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/"
    "semantic_contours/benchmark.tgz"
)
COCO = "http://images.cocodataset.org/"
IMAGENET_S = (
    "https://github.com/LUSSeg/ImageNet-S/releases/download/ImageNet-S/"
    "ImageNetS919-5f7f58ae1003d21da9409a8576bf7680.zip"
)
IMAGENET = f"{HUB}danaroth/imagenet_val/resolve/main/"
IMAGENET_BOXES = f"{HUB}satabios/imagenet_val/resolve/main/ILSVRC2012_bbox_val_v3.tgz"
OBJECTS_MASKS = f"{HUB}xdeng77/coconut_large/resolve/main/"
OBJECTS_PHOTOS = f"{HUB}guozonghao96/objects365/resolve/main/patch50.tar.gz"

BIRDS = {
    "Bird", "Blue jay", "Canary", "Chicken", "Duck", "Eagle", "Falcon", "Goose", "Magpie", "Ostrich",
    "Owl", "Parrot", "Penguin", "Raven", "Sparrow", "Swan", "Turkey", "Woodpecker",
}  # fmt: skip
CAMOUFLAGED = {
    "Bird", "Owl", "Heron", "Mockingbird", "Bittern", "Frogmouth", "Duck", "Grouse",
}  # fmt: skip
ENTITY_BIRDS = {"birds_ot", "duck", "chicken", "goose", "parrot", "pigeon"}
ENTITY_HOSTS = ("https://images.unsplash.com/", "https://images.pexels.com/")
# COCO's panoptic classes, for what surrounds a bird.
SURROUND = {
    "sky": {187},
    "water": {148, 155, 178},
    "plants": {64, 119, 184, 193},
}
FORMATS = {".jpg": ("JPEG", "MPO"), ".png": ("PNG",)}
SIDES = ("xmin", "ymin", "xmax", "ymax")
COCO_BIRD, COCO_THINGS = 16, 90
# WordNet's numbers of birds: from cock to hoatzin, from black grouse to toucan and duck to goose, and
# from black swan to albatross. The mammals between them are not birds.
IMAGENET_BIRDS = ((1514668, 1622779), (1795545, 1860187), (2002556, 2058221))
IMAGENET_OPEN = 1000
# The largest bird covers at least this share of a photo from Objects365. Most show only dots.
OBJECTS_LEAST = 0.01
# Also in Open Images (eee078ed7ecd3b5d), among the photos on which the cutout model may have been trained
ELSEWHERE = {"o365-02258833"}
COCO_WITHOUT = 3000
OVIS_FRAMES = 4
PHONE, NIGHT = 600, 400
# Photos taken by one person within minutes have Flickr numbers this close.
FLICKR_SERIES = 2000
SAME = 0.97
# In an earlier draft these were in dev, where people may have looked at them. They stay there.
SEEN = {"coco-303419", "coco-514579", "inat-466633628", "voc-2007_009759"}

local = threading.local()


def get(url: str, attempts: int = 4, **options) -> requests.Response:
    if not hasattr(local, "session"):
        local.session = requests.Session()
        local.session.headers["User-Agent"] = "beaker-tools/0.1"
    for attempt in range(attempts):
        try:
            answer = local.session.get(url, timeout=90, **options)
            if answer.status_code < 400 or answer.status_code in (400, 403, 404, 410):
                answer.raise_for_status()
                return answer
        except (requests.ConnectionError, requests.Timeout):
            pass
        time.sleep(3 * 2**attempt)
    raise requests.HTTPError(f"no answer from {url}")


def table(url: str, path: Path) -> Path:
    """Download a file once."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        plain = {"Accept-Encoding": "identity"}
        with get(url, stream=True, headers=plain) as answer, partial.open("wb") as file:
            shutil.copyfileobj(answer.raw, file, 1 << 20)
        partial.rename(path)
    return path


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:20]


def label_digest(label: np.ndarray) -> str:
    return digest(np.array(label.shape, np.int32).tobytes() + label.tobytes())


def opened(data: bytes) -> Image.Image:
    photo = Image.open(io.BytesIO(data))
    photo.load()
    return photo


class Shelf:
    """Photos and labels on their way to the parts. With `wanted`, names and their sources, only
    those photos."""

    def __init__(self, folder: Path, wanted: dict[str, str] | None = None):
        self.photos, self.labels = folder / "photos", folder / "labels"
        self.wanted = wanted
        self.photos.mkdir(parents=True, exist_ok=True)
        self.labels.mkdir(exist_ok=True)
        # What could not be had is not asked for again; delete the file to try once more.
        self.gone = folder / "gone.txt"
        self.gone.touch()
        self.missing = set(self.gone.read_text().split())

    def lacks(self, source: str, folder: Path, suffix: str) -> bool:
        """Whether a wanted file of this source is still to come."""
        return any(
            kind == source and not (folder / (name + suffix)).exists()
            for name, kind in (self.wanted or {}).items()
        )

    def drop(self, name: str):
        (self.photos / name).unlink(missing_ok=True)
        self.missing.add(name)
        with self.gone.open("a") as file:
            print(name, file=file)

    def photo(self, name: str, fetch) -> bytes | None:
        path = self.photos / name
        if self.wanted is not None and path.stem not in self.wanted:
            return None
        if name in self.missing:
            return None
        if not path.exists():
            try:
                data = fetch()
                if opened(data).format not in FORMATS[path.suffix]:
                    raise OSError("another format")
            except (requests.HTTPError, requests.ConnectionError, OSError):
                return self.drop(name)
            path.write_bytes(data)
        return path.read_bytes()

    def label(self, name: str, label: np.ndarray):
        ok, data = cv2.imencode(".png", label)
        assert ok
        (self.labels / f"{Path(name).stem}.png").write_bytes(data.tobytes())


def numbered(masks: list[np.ndarray], size: tuple[int, int]) -> np.ndarray:
    """One label from the masks of single birds; the smaller bird is on top."""
    label = np.zeros((size[1], size[0]), np.uint8)
    masks = sorted((m for m in masks if m.any()), key=lambda m: -int(m.sum()))
    for number, mask in enumerate(masks[:253], 1):
        label[mask] = number
    return label


def resized(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    if mask.shape == (size[1], size[0]):
        return mask.astype(bool)
    return cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0


# ---------------------------------------------------------------- Open Images V7, CC BY 2.0


def open_images(raw: Path, shelf: Shelf, trained: set[str]):
    raw = raw / "open-images"
    names = pl.read_csv(
        table(
            OPEN_IMAGES + "v7/oidv7-class-descriptions-boxable.csv", raw / "classes.csv"
        ),
        new_columns=["mid", "name"],
    )
    birds = names.filter(pl.col("name").is_in(list(BIRDS)))["mid"].to_list()
    words = dict(
        pl.read_csv(
            table(OPEN_IMAGES + "v7/oidv7-class-descriptions.csv", raw / "words.csv"),
            new_columns=["mid", "name"],
        ).iter_rows()
    )
    for part, short in (("validation", "val"), ("test", "test")):
        read = lambda url, name: pl.read_csv(  # noqa: E731
            table(OPEN_IMAGES + url, raw / f"{name}-{part}.csv"), infer_schema_length=0
        )
        masks = read(f"v5/{part}-annotations-object-segmentation.csv", "masks")
        boxes = read(f"v5/{part}-annotations-bbox.csv", "boxes")
        labels = read(f"v7/oidv7-{short}-annotations-human-imagelabels.csv", "labels")
        photos = read(f"2018_04/{part}/{part}-images-with-rotation.csv", "photos")
        captions = pl.read_ndjson(
            table(
                "https://storage.googleapis.com/localized-narratives/annotations/"
                f"open_images_{part}_captions.jsonl",
                raw / f"captions-{part}.jsonl",
            )
        )
        masks = masks.filter(pl.col("LabelName").is_in(birds))
        boxes = boxes.filter(pl.col("LabelName").is_in(birds))
        yes = labels.filter(pl.col("Confidence").is_in(["1", "1.0"]))
        no = labels.filter(
            pl.col("Confidence").is_in(["0", "0.0"])
            & (pl.col("LabelName") == names.filter(pl.col("name") == "Bird")["mid"][0])
        )
        any_bird = set(yes.filter(pl.col("LabelName").is_in(birds))["ImageID"]) | set(
            boxes["ImageID"]
        )
        without = set(no["ImageID"]) - any_bird
        drawn = set(boxes.filter(pl.col("IsDepiction") == "1")["ImageID"])
        photos = photos.filter(
            pl.col("ImageID").is_in(list((set(masks["ImageID"]) - drawn) | without))
            & ~pl.col("ImageID").is_in(list(trained))
            & (pl.col("Rotation").is_null() | (pl.col("Rotation") == "0.0"))
        ).sort("ImageID")
        kept = photos["ImageID"].to_list()
        by_photo = lambda frame: {  # noqa: E731
            key[0]: group.to_dicts()
            for key, group in frame.filter(pl.col("ImageID").is_in(kept)).group_by(
                "ImageID"
            )
        }
        masks_of, boxes_of, yes_of = by_photo(masks), by_photo(boxes), by_photo(yes)
        caption = dict(captions.select("image_id", "caption").iter_rows())
        archives = {
            x: zipfile.ZipFile(
                table(
                    f"{OPEN_IMAGES}v5/{part}-masks/{part}-masks-{x}.zip",
                    raw / f"masks-{part}-{x}.zip",
                )
            )
            for x in "0123456789abcdef"
        }

        def fetch(row):
            url = f"https://open-images-dataset.s3.amazonaws.com/{part}/{row['ImageID']}.jpg"
            return shelf.photo(f"oi-{row['ImageID']}.jpg", lambda: get(url).content)

        with ThreadPoolExecutor(4) as pool:
            data = list(pool.map(fetch, photos.iter_rows(named=True)))
        for row, photo in zip(photos.iter_rows(named=True), data):
            if photo is None:
                continue
            key = row["ImageID"]
            size = opened(photo).size
            of_flickr = re.search(
                r"/(\d+)_[0-9a-f]+(?:_\w)?\.\w+$", row["OriginalURL"] or ""
            )
            person = re.search(r"/people/([^/]+)", row["AuthorProfileURL"] or "")
            text = {words.get(w["LabelName"], "").lower() for w in yes_of.get(key, [])}
            said = (caption.get(key) or "").lower()
            entry = dict(
                id=f"oi-{key}",
                source="open-images" if key not in without else "open-images-no-bird",
                url=f"https://open-images-dataset.s3.amazonaws.com/{part}/{key}.jpg",
                licence="CC BY 2.0",
                group="person " + (person[1] if person else key),
                flickr=int(of_flickr[1]) if of_flickr else None,
                birds=0,
                flight="flight" in text
                or bool(re.search(r"\bfl(ying|ies)\b|in flight", said)),
                water=bool(text & {"water", "body of water"})
                or bool(re.search(r"\b(water|lake|river|sea|pond|ocean)\b", said)),
                branches=bool(text & {"branch", "twig"})
                or bool(re.search(r"\b(branch|branches|twigs?)\b", said)),
            )
            if key not in without:
                shapes = []
                archive = archives[key[0]]
                for mask in masks_of[key]:
                    shape = opened(archive.read(mask["MaskPath"])).convert("L")
                    shape = resized(np.asarray(shape) > 127, size)
                    # One bird often has two classes, such as Bird and Duck.
                    if all(overlap(shape, other) < 0.6 for other in shapes):
                        shapes.append(shape)
                label = numbered(shapes, size)
                if not label.any():
                    continue
                open_boxes = 0
                for box in boxes_of.get(key, []):
                    left, right = (float(box[k]) * size[0] for k in ("XMin", "XMax"))
                    top, bottom = (float(box[k]) * size[1] for k in ("YMin", "YMax"))
                    area = np.s_[
                        int(top) : math.ceil(bottom), int(left) : math.ceil(right)
                    ]
                    inside = np.zeros(label.shape, bool)
                    inside[area] = True
                    if any(overlap(inside, around(shape)) > 0.6 for shape in shapes):
                        continue
                    label[inside & (label == 0)] = BOX_ONLY
                    open_boxes += 1
                shelf.label(entry["id"], label)
                entry |= dict(
                    birds=count(label),
                    complete=open_boxes == 0,
                    occluded=any(
                        box["IsOccluded"] == "1" for box in boxes_of.get(key, [])
                    ),
                    cut_off=any(
                        box["IsTruncated"] == "1" for box in boxes_of.get(key, [])
                    ),
                )
            yield entry


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))


def around(shape: np.ndarray) -> np.ndarray:
    """The box round a mask, filled."""
    box = np.zeros(shape.shape, bool)
    rows, columns = np.flatnonzero(shape.any(1)), np.flatnonzero(shape.any(0))
    if len(rows):
        box[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1] = True
    return box


# ---------------------------------------------------------------- COCO's unlabelled photos, COCONut


def coco(raw: Path, shelf: Shelf):
    raw = raw / "coco"
    archive = table(
        COCO + "annotations/image_info_unlabeled2017.zip",
        raw / "image_info_unlabeled2017.zip",
    )
    info = json.loads(
        zipfile.ZipFile(archive).read("annotations/image_info_unlabeled2017.json")
    )
    photos = {photo["id"]: photo for photo in info["images"]}
    licences = {licence["id"]: licence["name"] for licence in info["licenses"]}
    birds, without = [], []
    for shard in range(4):
        done = raw / f"birds-{shard}.json"
        if not done.exists() or shelf.lacks("coconut", shelf.labels, ".png"):
            path = table(
                f"{HUB}xdeng77/coconut_b/resolve/main/data/train-{shard:05d}-of-00004.parquet",
                raw / f"coconut-{shard}.parquet",
            )
            found = coconut(path, set(photos), shelf)
            done.write_text(json.dumps(found))
            path.unlink()
        for entry in json.loads(done.read_text()):
            (birds if entry["birds"] else without).append(entry)
    nothing = [entry for entry in without if entry["things"] == 0]
    ranked = sorted(
        (entry for entry in without if entry["things"]),
        key=lambda entry: digest(str(entry["coco"]).encode()),
    )
    print(
        f"COCO: {len(birds)} with birds, {len(without)} without, {len(nothing)} with no object"
    )
    chosen = birds + ranked[:COCO_WITHOUT] + nothing

    def fetch(entry):
        url = f"{COCO}unlabeled2017/{entry['coco']:012d}.jpg"
        return shelf.photo(f"coco-{entry['coco']}.jpg", lambda: get(url).content)

    with ThreadPoolExecutor(4) as pool:
        data = list(pool.map(fetch, chosen))
    for entry, photo in zip(chosen, data):
        if photo is None:
            continue
        key = entry.pop("coco")
        things = entry.pop("things")
        source = (
            "coconut"
            if entry["birds"]
            else "coco-no-bird"
            if things
            else "coco-no-object"
        )
        yield dict(
            entry,
            id=f"coco-{key}",
            source=source,
            url=f"{COCO}unlabeled2017/{key:012d}.jpg",
            licence=licences[photos[key]["license"]],
            group=f"photo coco-{key}",
            flickr=int(photos[key]["flickr_url"].split("/")[-1].split("_")[0]),
            complete=True,
        )


def coconut(path: Path, wanted: set[int], shelf: Shelf) -> list[dict]:
    found = []
    for batch in pq.ParquetFile(path).iter_batches(100):
        for row in batch.to_pylist():
            key = row["image_info"]["id"]
            if key not in wanted:
                continue
            segments = row["segments_info"]["segments_info"]
            birds = [s["id"] for s in segments if s["category_id"] == COCO_BIRD]
            entry = dict(
                coco=key,
                birds=0,
                things=sum(s["category_id"] <= COCO_THINGS for s in segments),
            )
            if birds:
                colors = np.asarray(opened(row["mask"]["bytes"]).convert("RGB")).astype(
                    np.int64
                )
                numbers = colors @ np.array([1, 256, 65536])
                shapes = [numbers == bird for bird in birds]
                size = (numbers.shape[1], numbers.shape[0])
                label = numbered(shapes, size)
                shelf.label(f"coco-{key}", label)
                entry |= dict(birds=count(label), **surroundings(numbers, segments))
            found.append(entry)
    return found


def surroundings(numbers: np.ndarray, segments: list[dict]) -> dict[str, bool]:
    """What lies round the birds of a photo of which every pixel has the number of a segment."""
    kinds = {s["id"]: s["category_id"] for s in segments}
    birds = [number for number, kind in kinds.items() if kind == COCO_BIRD]
    every = np.isin(numbers, birds)
    near = max(3, round(0.03 * max(numbers.shape)))
    ring = cv2.dilate(every.astype(np.uint8), np.ones((near, near), np.uint8)) > 0
    counts = Counter(kinds.get(int(n), 0) for n in numbers[ring & ~every])
    total = max(sum(counts.values()), 1)
    share = {
        name: sum(counts[c] for c in classes) / total
        for name, classes in SURROUND.items()
    }
    return dict(
        flight=share["sky"] > 0.9,
        water=share["water"] > 0.5,
        branches=share["plants"] > 0.5,
    )


# ---------------------------------------------------------------- PASCAL VOC 2012, with SBD


def voc(raw: Path, shelf: Shelf):
    raw = raw / "voc"
    if not (raw / "done").exists():
        for name in ("img", "obj", "xml", "inst"):
            (raw / name).mkdir(parents=True, exist_ok=True)
        folders = {
            "Annotations": "xml",
            "JPEGImages": "img",
            "SegmentationObject": "obj",
        }
        unpack(VOC, "r|", raw, folders)
        unpack(SBD, "r|gz", raw, {"inst": "inst"})
        (raw / "done").touch()
    better = {}
    path = table(
        f"{HUB}nobg/Relabeled-PASCAL-VOC-2012/resolve/main/data/test-00000-of-00001.parquet",
        raw / "relabelled.parquet",
    )
    for row in pq.read_table(path, columns=["name", "masks", "instances"]).to_pylist():
        for mask, kind in zip(row["masks"], row["instances"]):
            if kind == "03":
                better[row["name"]] = (
                    np.asarray(opened(mask["bytes"]).convert("L")) > 127
                )
    for path in sorted((raw / "xml").glob("*.xml")):
        text, key = path.read_text(), path.stem
        birds = [
            o
            for o in re.findall(r"<object>.*?</object>", text, re.S)
            if "<name>bird<" in o
        ]
        photo = shelf.photo(f"voc-{key}.jpg", (raw / "img" / f"{key}.jpg").read_bytes)
        if photo is None:
            continue
        size = opened(photo).size
        drawn, sbd = raw / "obj" / f"{key}.png", raw / "inst" / f"{key}.mat"
        boxes = [
            [int(float(re.search(f"<{side}>([^<]+)", bird)[1])) for side in SIDES]
            for bird in birds
        ]
        if key in better and len(birds) == 1:
            label, by = numbered([better[key]], size), "relabelled"
        elif drawn.exists():
            numbers = np.asarray(Image.open(drawn))
            objects = re.findall(r"<object>.*?</object>", text, re.S)
            shapes = [
                numbers == n for n, o in enumerate(objects, 1) if "<name>bird<" in o
            ]
            label, by = numbered(shapes, size), "voc"
            label[
                (numbers == 255) & (cv2.dilate(label, np.ones((13, 13), np.uint8)) > 0)
            ] = OPEN
        elif sbd.exists():
            truth = loadmat(sbd)["GTinst"][0, 0]
            kinds = truth["Categories"].ravel()
            shapes = [
                truth["Segmentation"] == n
                for n, kind in enumerate(kinds, 1)
                if kind == 3
            ]
            label, by = numbered(shapes, size), "sbd"
        else:
            continue
        if not ((label > 0) & (label < BOX_ONLY)).any():
            continue
        open_boxes = 0
        for left, top, right, bottom in boxes:
            inside = label[top:bottom, left:right]
            if not ((inside > 0) & (inside < BOX_ONLY)).any():
                inside[inside == 0] = BOX_ONLY
                open_boxes += 1
        shelf.label(f"voc-{key}", label)
        yield dict(
            id=f"voc-{key}",
            source="voc-" + by,
            url=VOC,
            licence="Flickr terms",
            group=f"photo voc-{key}",
            birds=count(label),
            complete=open_boxes == 0,
            occluded=any("<occluded>1" in o for o in birds),
            cut_off=any("<truncated>1" in o for o in birds),
        )


def count(label: np.ndarray) -> int:
    return len(set(np.unique(label).tolist()) - {0, BOX_ONLY, OPEN})


def unpack(url: str, mode: str, raw: Path, folders: dict[str, str]):
    """Read an archive as it arrives, and keep what belongs to photos of birds."""
    with streamed(url, mode) as archive:
        for member in archive:
            path = Path(member.name)
            folder = folders.get(path.parent.name)
            if (
                not member.isfile()
                or not folder
                or not re.fullmatch(r"\w+\.\w+", path.name)
            ):
                continue
            if folder != "xml" and not (raw / "xml" / f"{path.stem}.xml").exists():
                continue
            data = archive.extractfile(member).read()
            if folder == "xml" and b"<name>bird</name>" not in data:
                continue
            (raw / folder / path.name).write_bytes(data)


# ---------------------------------------------------------------- COD10K and BIG


def camouflaged(raw: Path, shelf: Shelf):
    for shard in ("train-00000", "train-00001", "test-00000", "test-00001"):
        done = raw / "cod10k" / f"{shard}.json"
        if done.exists() and not shelf.lacks("cod10k", shelf.photos, ".jpg"):
            found = json.loads(done.read_text())
        else:
            path = table(
                f"{HUB}nobg/COD10K/resolve/main/data/{shard}-of-00002.parquet",
                raw / "cod10k" / f"{shard}.parquet",
            )
            found = []
            for batch in pq.ParquetFile(path).iter_batches(50):
                for row in batch.to_pylist():
                    name = row["image"]["path"]
                    if name.split("-")[5] not in CAMOUFLAGED:
                        continue
                    key = "cod-" + Path(name).stem.removeprefix("COD10K-CAM-")
                    photo = shelf.photo(key + ".jpg", lambda: row["image"]["bytes"])
                    if photo is None:
                        continue
                    mask = np.asarray(opened(row["mask"]["bytes"]).convert("L")) > 127
                    label = numbered(
                        [resized(mask, opened(photo).size)], opened(photo).size
                    )
                    shelf.label(key, label)
                    found.append(key)
            if shelf.wanted is None:
                done.write_text(json.dumps(found))
            path.unlink()
        for key in found:
            yield dict(
                id=key,
                source="cod10k",
                url=f"{HUB}nobg/COD10K",
                licence="CC BY-NC 4.0",
                group=f"photo {key}",
                birds=1,
                complete=True,
            )


def big(raw: Path, shelf: Shelf):
    for shard in ("validation", "test"):
        path = table(
            f"{HUB}nobg/BIG/resolve/main/data/{shard}-00000-of-00001.parquet",
            raw / "big" / f"{shard}.parquet",
        )
        for row in pq.read_table(
            path, columns=["name", "image", "masks", "classes"]
        ).to_pylist():
            if "bird" not in row["classes"]:
                continue
            key = "big-" + row["name"]
            photo = shelf.photo(key + ".jpg", lambda: row["image"]["bytes"])
            if photo is None:
                continue
            size = opened(photo).size
            shapes = [
                resized(np.asarray(opened(mask["bytes"]).convert("L")) > 127, size)
                for mask, kind in zip(row["masks"], row["classes"])
                if kind == "bird"
            ]
            label = numbered(shapes, size)
            shelf.label(key, label)
            yield dict(
                id=key,
                source="big",
                url=f"{HUB}nobg/BIG",
                licence="Flickr terms",
                group=f"photo {key}",
                flickr=int(row["name"].split("_")[0]),
                birds=count(label),
                complete=True,
            )


# ---------------------------------------------------------------- OVIS: videos of crowded birds


def ovis(raw: Path, shelf: Shelf):
    root = f"{HUB}QuanzhuNiu/OVIS_RGBD/resolve/main/"
    truth = json.loads(
        table(
            root + "annotations/annotations_train.json", raw / "ovis" / "train.json"
        ).read_bytes()
    )
    kinds = {
        c["id"]
        for c in truth["categories"]
        if c["name"] in ("Bird", "Poultry", "Parrot")
    }
    birds = defaultdict(list)
    for track in truth["annotations"]:
        if track["category_id"] in kinds:
            birds[track["video_id"]].append(track)
    jobs = []
    for video in truth["videos"]:
        tracks = birds.get(video["id"])
        if not tracks:
            continue
        shown = [
            k
            for k in range(len(video["file_names"]))
            if any(track["segmentations"][k] for track in tracks)
        ]
        picks = {
            shown[round(q * (len(shown) - 1))] for q in np.linspace(0, 1, OVIS_FRAMES)
        }
        jobs += [(video, tracks, k) for k in sorted(picks)]

    def fetch(job):
        video, _, k = job
        name = video["file_names"][k]

        def frame():
            # The fourth channel of these files is an estimate of depth, not opacity.
            picture = opened(get(f"{root}train/{name}").content).convert("RGB")
            data = io.BytesIO()
            picture.save(data, "PNG")
            return data.getvalue()

        return shelf.photo("ovis-" + name.replace("/", "-"), frame)

    with ThreadPoolExecutor(4) as pool:
        data = list(pool.map(fetch, jobs))
    for (video, tracks, k), photo in zip(jobs, data):
        if photo is None:
            continue
        size = opened(photo).size
        shapes, hidden = [], False
        for track in tracks:
            shape = track["segmentations"][k]
            if not shape:
                continue
            if isinstance(shape["counts"], list):
                shape = rle.frPyObjects(shape, *shape["size"])
            shapes.append(resized(rle.decode(shape), size))
            hidden |= track["occlusion"][k] != "no_occlusion"
        name = video["file_names"][k]
        key = "ovis-" + name.replace("/", "-").removesuffix(".png")
        label = numbered(shapes, size)
        shelf.label(key, label)
        yield dict(
            id=key,
            source="ovis",
            url=f"{root}train/{name}",
            licence="CC BY-NC-SA 4.0",
            group="video ovis-" + name.split("/")[0],
            birds=count(label),
            complete=True,
            occluded=hidden,
        )


# ---------------------------------------------------------------- EntitySeg


def entity(raw: Path, shelf: Shelf):
    raw = raw / "entityseg"
    links = {
        link["img_name"].split("/")[-1]: link
        for link in json.loads(
            table(ENTITY + "url.json", raw / "url.json").read_bytes()
        )
    }
    for part in ("val", "train"):
        truth = json.loads(
            table(
                f"{ENTITY}entityseg_panseg_{part}.json", raw / f"{part}.json"
            ).read_bytes()
        )
        maps = zipfile.ZipFile(
            table(f"{ENTITY}entityseg_panseg_maps_{part}.zip", raw / f"maps-{part}.zip")
        )
        inside = {Path(name).stem: name for name in maps.namelist()}
        kinds = {c["id"] for c in truth["categories"] if c["name"] in ENTITY_BIRDS}
        photos = {photo["id"]: photo for photo in truth["images"]}
        for drawn in truth["annotations"]:
            birds = [
                s["id"] for s in drawn["segments_info"] if s["category_id"] in kinds
            ]
            about = photos[drawn["image_id"]]
            link = links[about["file_name"]]
            if not birds or link["url_flag"] != "image":
                continue
            url = link["url_image"].replace("&amp;", "&")
            # Other addresses are copies on strange sites: small, or of another picture altogether.
            if not url.startswith(ENTITY_HOSTS):
                continue
            url = url.split("?")[0]
            key = "entity-" + Path(about["file_name"]).stem
            photo = shelf.photo(key + ".jpg", lambda: get(url, attempts=1).content)
            if photo is None:
                continue
            picture = opened(photo)
            width, height = picture.size
            asked = about["width"] / about["height"]
            if (
                picture.getexif().get(274, 1) != 1
                or abs(width / height / asked - 1) > 0.01
            ):
                shelf.drop(key + ".jpg")
                continue
            colors = np.asarray(
                opened(maps.read(inside[Path(drawn["file_name"]).stem])).convert("RGB")
            )
            numbers = colors.astype(np.int64) @ np.array([1, 256, 65536])
            shapes = [resized(numbers == bird, picture.size) for bird in birds]
            label = numbered(shapes, picture.size)
            shelf.label(key, label)
            yield dict(
                id=key,
                source="entityseg",
                url=url,
                licence="unknown; masks: Adobe Research License",
                group=f"photo {key}",
                birds=count(label),
                complete=True,
            )


# ---------------------------------------------------------------- ImageNet-S: the validation photos


def imagenet(raw: Path, shelf: Shelf):
    """Outlines of a kind of bird, not of single birds. Birds are told apart by their boxes, and
    photos with boxes that meet are left out."""
    raw = raw / "imagenet"
    boxes = {}
    with tarfile.open(table(IMAGENET_BOXES, raw / "boxes.tgz")) as archive:
        for member in archive:
            if member.isfile() and member.name.endswith(".xml"):
                text = archive.extractfile(member).read().decode()
                boxes[Path(member.name).stem] = [
                    [int(re.search(f"<{side}>([^<]+)", bird)[1]) for side in SIDES]
                    for bird in re.findall(r"<object>.*?</object>", text, re.S)
                ]
    archive = zipfile.ZipFile(table(IMAGENET_S, raw / "outlines.zip"))
    drawn = {}
    for name in archive.namelist():
        found = re.search(
            r"validation-segmentation/n(\d+)/ILSVRC2012_val_(\d+)\.png$", name
        )
        if found and any(a <= int(found[1]) <= b for a, b in IMAGENET_BIRDS):
            around = boxes[f"ILSVRC2012_val_{found[2]}"]
            if not any(meets(a, b) for i, a in enumerate(around) for b in around[:i]):
                drawn[found[2]] = name, around

    def fetch(key):
        folder = f"ILSVRC2012_val_{(int(key) - 1) // 10000:04d}"
        url = f"{IMAGENET}{folder}/ILSVRC2012_val_{key}.JPEG"
        return shelf.photo(f"in-{key}.jpg", lambda: get(url).content)

    with ThreadPoolExecutor(4) as pool:
        data = list(pool.map(fetch, drawn))
    for (key, (name, around)), photo in zip(drawn.items(), data):
        if photo is None:
            continue
        colors = np.asarray(opened(archive.read(name)).convert("RGB")).astype(np.int64)
        numbers = colors @ np.array([1, 256, 0])
        size = opened(photo).size
        if numbers.shape != (size[1], size[0]):
            shelf.drop(f"in-{key}.jpg")
            continue
        bird = (numbers > 0) & (numbers != IMAGENET_OPEN)
        shapes = [bird]
        if len(around) > 1:
            shapes = []
            for left, top, right, bottom in around:
                inside = np.zeros(bird.shape, bool)
                inside[top : bottom + 1, left : right + 1] = True
                shapes.append(bird & inside)
        label = numbered(shapes, size)
        # Outside of all boxes nobody knows which bird it is.
        label[(numbers == IMAGENET_OPEN) | (bird & (label == 0))] = OPEN
        if not count(label):
            continue
        shelf.label(f"in-{key}", label)
        yield dict(
            id=f"in-{key}",
            source="imagenet-s",
            licence="ImageNet terms; outlines: ImageNet-S",
            group=f"photo in-{key}",
            birds=count(label),
            complete=count(label) == len(around),
        )


# ---------------------------------------------------------------- COCONut's photos of Objects365


def objects365(raw: Path, shelf: Shelf):
    """One of the archives with photos of Objects365, of which COCONut-L has the outlines."""
    raw = raw / "objects365"
    done = raw / "birds.json"
    if not done.exists() or shelf.lacks("objects365", shelf.photos, ".jpg"):
        truth = json.loads(
            table(
                OBJECTS_MASKS + "panseg_object365_train_v2.json", raw / "truth.json"
            ).read_bytes()
        )
        segments = {}
        for drawn in truth["annotations"]:
            name = drawn.get("object365_file_name") or drawn.get("object365_name")
            kinds = {s["category_id"] for s in drawn["segments_info"]}
            if COCO_BIRD in kinds:
                name = Path(name or drawn["file_name"]).stem
                segments[name] = drawn["segments_info"]
        maps = {}
        with streamed(OBJECTS_MASKS + "panoptic_object365.tar", "r|") as archive:
            for member in archive:
                if member.isfile() and Path(member.name).stem in segments:
                    maps[Path(member.name).stem] = archive.extractfile(member).read()
        found = []
        with streamed(OBJECTS_PHOTOS, "r|gz") as archive:
            for member in archive:
                name = Path(member.name).stem
                if not member.isfile() or name not in maps:
                    continue
                colors = np.asarray(opened(maps[name]).convert("RGB")).astype(np.int64)
                numbers = colors @ np.array([1, 256, 65536])
                birds = [
                    s["id"] for s in segments[name] if s["category_id"] == COCO_BIRD
                ]
                shapes = [numbers == bird for bird in birds]
                if max(shape.mean() for shape in shapes) < OBJECTS_LEAST:
                    continue
                key = "o365-" + name.split("_")[-1]
                photo = shelf.photo(
                    key + ".jpg", lambda: archive.extractfile(member).read()
                )
                if photo is None:
                    continue
                size = opened(photo).size
                height, width = numbers.shape
                if abs(size[0] / size[1] / (width / height) - 1) > 0.01:
                    shelf.drop(key + ".jpg")
                    continue
                label = numbered([resized(shape, size) for shape in shapes], size)
                shelf.label(key, label)
                around = surroundings(numbers, segments[name])
                found.append(dict(id=key, birds=count(label), **around))
        if shelf.wanted is None:
            done.write_text(json.dumps(found))
    else:
        found = json.loads(done.read_text())
    for entry in found:
        yield dict(
            entry,
            source="objects365",
            url=OBJECTS_PHOTOS,
            licence="Flickr terms",
            group="photo " + entry["id"],
            complete=True,
        )


@contextmanager
def streamed(url: str, mode: str):
    """An archive that is read as it arrives and not kept."""
    with (
        get(url, stream=True) as answer,
        tarfile.open(fileobj=answer.raw, mode=mode) as archive,
    ):
        yield archive


# ---------------------------------------------------------------- iNaturalist: phones and nights


def sun_height(when: datetime, latitude: float, longitude: float) -> float:
    """Degrees above the horizon, good to about one degree."""
    days = (
        when - datetime(2000, 1, 1, 12, tzinfo=timezone.utc)
    ).total_seconds() / 86400
    mean = math.radians(357.529 + 0.98560028 * days)
    longitude_sun = math.radians(
        280.459 + 0.98564736 * days + 1.915 * math.sin(mean) + 0.02 * math.sin(2 * mean)
    )
    tilt = math.radians(23.439)
    rise = math.asin(math.sin(tilt) * math.sin(longitude_sun))
    ascension = math.atan2(
        math.cos(tilt) * math.sin(longitude_sun), math.cos(longitude_sun)
    )
    sidereal = math.radians((18.697374558 + 24.06570982441908 * days) * 15 + longitude)
    place = math.radians(latitude)
    return math.degrees(
        math.asin(
            math.sin(place) * math.sin(rise)
            + math.cos(place) * math.cos(rise) * math.cos(sidereal - ascension)
        )
    )


def inaturalist(raw: Path, shelf: Shelf, trained: set[str]):
    """Photos of birds from iNaturalist's phone apps, and photos taken in the dark. No outlines."""
    chosen = raw / "inaturalist" / "chosen.json"
    if not chosen.exists():
        chosen.parent.mkdir(parents=True, exist_ok=True)
        found, people = [], set()
        for kind, wanted, options in (
            # Owls, nightjars, frogmouths, potoos, night herons, woodcocks and thick-knees.
            (
                "night",
                NIGHT,
                dict(
                    taxon_id="19350,19376,19685,19664,4979,4998,3929,4917",
                    hour="19,20,21,22,23,0,1,2,3,4,5",
                ),
            ),
            ("phone", PHONE, dict(taxon_id=3)),
        ):
            newest, taken = 260_000_000, 0
            while taken < wanted:
                # Spread over the years: jump back between pages.
                page = get(
                    "https://api.inaturalist.org/v1/observations",
                    params=dict(
                        options,
                        photo_license="cc-by,cc0,cc-by-nc",
                        quality_grade="research",
                        per_page=200,
                        order_by="id",
                        id_below=newest,
                        created_d2="2025-06-30",
                    ),
                ).json()["results"]
                time.sleep(1.5)
                if not page or newest < 5_000_000:
                    break
                newest = page[-1]["id"] - (2_500_000 if kind == "night" else 6_000_000)
                if newest < 5_000_000:
                    newest = 259_000_000 - taken * 1000
                for seen in page:
                    photo, person = seen["photos"][0], seen["user"]["id"]
                    size = photo.get("original_dimensions") or {}
                    long, short = (
                        max(size.values(), default=0),
                        min(size.values(), default=0),
                    )
                    if (
                        person in people
                        or str(photo["id"]) in trained
                        or taken >= wanted
                    ):
                        continue
                    if not photo["license_code"] or long < 1000:
                        continue
                    if kind == "phone":
                        if seen["oauth_application_id"] not in (2, 3):
                            continue
                        if long != 2048 or abs(long / short - 4 / 3) > 0.01:
                            continue
                    else:
                        if not seen["time_observed_at"] or not seen["location"]:
                            continue
                        when = datetime.fromisoformat(seen["time_observed_at"])
                        where = [float(x) for x in seen["location"].split(",")]
                        if seen["obscured"] or sun_height(when, *where) > -8:
                            continue
                    people.add(person)
                    taken += 1
                    found.append(
                        dict(
                            photo=photo["id"],
                            url=photo["url"].replace("square", "original"),
                            licence=photo["license_code"],
                            person=person,
                            kind=kind,
                        )
                    )
                print("iNaturalist", kind, taken, newest, flush=True)
        chosen.write_text(json.dumps(found))
    entries = json.loads(chosen.read_text())

    def fetch(entry):
        return shelf.photo(
            f"inat-{entry['photo']}.jpg", lambda: get(entry["url"]).content
        )

    with ThreadPoolExecutor(4) as pool:
        data = list(pool.map(fetch, entries))
    for entry, photo in zip(entries, data):
        if photo is not None:
            yield dict(
                id=f"inat-{entry['photo']}",
                source="inat-" + entry["kind"],
                url=entry["url"],
                licence=entry["licence"].upper(),
                group=f"person inat {entry['person']}",
            )


# ---------------------------------------------------------------- the same photo twice


def thumbnail(data: bytes) -> np.ndarray:
    photo = Image.open(io.BytesIO(data))
    photo.draft("L", (128, 128))
    return np.asarray(photo.convert("L").resize((17, 16), Image.Resampling.BOX))


def twins(a: np.ndarray, b: np.ndarray, same: bool = False):
    """Pairs of thumbnails that show the same photo, whatever its size and compression, or two of
    a series; and how alike they are. From SAME upwards it is the same photo."""

    def shapes(small):
        flat = small.reshape(len(small), -1).astype(np.float32)
        flat -= flat.mean(1, keepdims=True)
        length = np.linalg.norm(flat, axis=1, keepdims=True)
        # A photo of nothing but sky is like every other.
        return np.where(
            length > 2 * flat.shape[1] ** 0.5, flat / np.maximum(length, 1), 0
        )

    def steps(small):
        brighter = small[:, :, 1:] > small[:, :, :-1]
        return np.packbits(brighter.reshape(len(small), 256), axis=1).view(np.uint64)

    ours, theirs, our_steps, their_steps = shapes(a), shapes(b), steps(a), steps(b)
    for start in range(0, len(a), 512):
        alike = ours[start : start + 512] @ theirs.T
        i, j = np.nonzero(alike > 0.9)
        level = alike[i, j]
        i += start
        near = np.bitwise_count(our_steps[i] ^ their_steps[j]).sum(1) <= 64
        for x, y, r in zip(i[near].tolist(), j[near].tolist(), level[near].tolist()):
            if not same or x < y:
                yield x, y, r


def trained_thumbnails(raw: Path, pack: Path) -> tuple[list[str], np.ndarray]:
    """Thumbnails of what the detector was trained or tested on, and of what BiRefNet was trained
    on: DUTS, HRSOD and UHRSD. Its other sets are people, DIS5K, and HRS10K, which has no download.
    """
    sets = [
        kept(raw, "pack", lambda: packed(pack)),
        kept(raw, "birefnet", lambda: of_birefnet(raw)),
    ]
    return sum((names for names, _ in sets), []), np.concatenate([s for _, s in sets])


def kept(raw: Path, name: str, read) -> tuple[list[str], np.ndarray]:
    """Names and thumbnails, which are only made once."""
    path = raw / f"thumbnails-{name}.npz"
    if not path.exists():
        names, small = zip(*read())
        np.savez(path, names=np.array(names), small=np.stack(small))
    saved = np.load(path)
    return saved["names"].tolist(), saved["small"]


def packed(pack: Path):
    for part in ("train", "test"):
        rows = pl.read_parquet(
            pack / f"{part}.parquet", columns=["offset", "size", "id"]
        ).sort("offset")

        def read(row):
            with (pack / f"{part}.bin").open("rb") as file:
                file.seek(row[0])
                return row[2], thumbnail(file.read(row[1]))

        with ThreadPoolExecutor(2) as pool:
            yield from pool.map(read, rows.iter_rows())


def of_birefnet(raw: Path):
    for part in ("TR", "TE"):
        url = f"https://saliencydetection.net/duts/download/DUTS-{part}.zip"
        archive = zipfile.ZipFile(table(url, raw / "duts" / f"{part}.zip"))
        for name in sorted(n for n in archive.namelist() if n.endswith(".jpg")):
            yield "duts-" + Path(name).stem, thumbnail(archive.read(name))
    for name, part, shards in (
        ("HRSOD", "train", 15),
        ("HRSOD", "test", 1),
        ("UHRSD", "train", 10),
        ("UHRSD", "test", 2),
    ):
        for shard in range(shards):
            file = f"{part}-{shard:05d}-of-{shards:05d}.parquet"
            path = table(
                f"{HUB}nobg/{name}/resolve/main/preview/{file}",
                raw / "birefnet" / f"{name}-{file}",
            )
            rows = pq.read_table(path, columns=["image"]).column(0).to_pylist()
            for k, row in enumerate(rows):
                yield f"{name.lower()}-{part}-{shard}-{k}", thumbnail(row["bytes"])


def trained_people(raw: Path, pack: Path) -> tuple[set[str], list[int]]:
    """Whose photos the detector was trained on, and the Flickr numbers of those photos."""
    path = raw / "people.json"
    if not path.exists():
        names = pl.concat(
            pl.read_parquet(pack / f"{part}.parquet", columns=["id"])
            for part in ("train", "test")
        )["id"]
        ours = names.filter(names.str.starts_with("oi-")).str.slice(3).to_list()
        people = table(
            OPEN_IMAGES + "2018_04/train/train-images-boxable-with-rotation.csv",
            raw / "open-images" / "photos-train.csv",
        )
        photos = pl.concat(
            pl.scan_csv(file, infer_schema_length=0)
            .filter(pl.col("ImageID").is_in(ours))
            .select("AuthorProfileURL", "OriginalLandingURL")
            .collect()
            for file in (people, *(raw / "open-images").glob("photos-[vt]*[nt].csv"))
        )
        slugs = photos["AuthorProfileURL"].str.extract(r"/people/([^/]+)").drop_nulls()
        numbers = (
            photos["OriginalLandingURL"]
            .str.extract(r"/(\d+)/?$")
            .drop_nulls()
            .to_list()
        )
        coco = set(names.filter(names.str.starts_with("coco-")).str.slice(5).to_list())
        archive = zipfile.ZipFile(
            table(
                COCO + "annotations/annotations_trainval2017.zip",
                raw / "coco" / "2017.zip",
            )
        )
        for part in ("train", "val"):
            for photo in json.loads(
                archive.read(f"annotations/captions_{part}2017.json")
            )["images"]:
                if str(photo["id"]) in coco:
                    numbers.append(photo["flickr_url"].split("/")[-1].split("_")[0])
        path.write_text(json.dumps([sorted(set(slugs)), sorted(map(int, numbers))]))
    slugs, numbers = json.loads(path.read_text())
    return set(slugs), numbers


# ---------------------------------------------------------------- the list


def measured(shelf: Shelf, name: str, birds: int | None) -> dict:
    data = (shelf.photos / name).read_bytes()
    photo = opened(data)
    small = thumbnail(data)
    entry = dict(
        sha256=digest(data),
        bytes=len(data),
        width=photo.width,
        height=photo.height,
        light=round(float(small.mean()) / 255, 3),
        small=small,
    )
    if birds:
        label = cv2.imread(
            str(shelf.labels / f"{Path(name).stem}.png"), cv2.IMREAD_UNCHANGED
        )
        sizes, solid, boxes = [], [], []
        for number in range(1, birds + 1):
            shape = (label == number).astype(np.uint8)
            if not shape.any():
                continue
            left, top, w, h = cv2.boundingRect(shape)
            boxes.append((left, top, left + w, top + h))
            sizes.append(max(w, h))
            outline, _ = cv2.findContours(
                shape, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            hull = cv2.contourArea(cv2.convexHull(np.concatenate(outline)))
            solid.append(float(shape.sum()) / max(hull, 1))
        entry |= dict(
            label=label_digest(label),
            largest=max(sizes),
            smallest=min(sizes),
            share=round(float(((label > 0) & (label < BOX_ONLY)).mean()), 5),
            # Spread wings and long legs leave much of the hull empty.
            solidity=round(min(solid[int(np.argmax(sizes))], 1.0), 3),
            neighbour=any(
                meets(margin(boxes[i]), boxes[j])
                for i in range(len(boxes))
                for j in range(len(boxes))
                if i != j
            ),
        )
    return entry


def margin(box, share: float = 0.25):
    room = share * max(box[2] - box[0], box[3] - box[1])
    return box[0] - room, box[1] - room, box[2] + room, box[3] + room


def meets(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def collect(raw: Path, shelf: Shelf, trained: set[str]) -> list[dict]:
    entries = []
    for source in (
        open_images(raw, shelf, trained),
        coco(raw, shelf),
        voc(raw, shelf),
        camouflaged(raw, shelf),
        big(raw, shelf),
        ovis(raw, shelf),
        entity(raw, shelf),
        inaturalist(raw, shelf, trained),
    ):
        found = list(source)
        entries += found
        print(found[0]["source"] if found else "nothing", len(found), flush=True)
    return entries


def collect_later(raw: Path, shelf: Shelf) -> list[dict]:
    return [*imagenet(raw, shelf), *objects365(raw, shelf)]


def rebuild(data: Path, pack: Path) -> pl.DataFrame:
    raw, shelf = data / "raw", Shelf(data / "all")
    rows = pl.concat(
        pl.read_parquet(pack / f"{part}.parquet", columns=["id"])
        for part in ("train", "test")
    )
    trained = {name.split("-", 1)[1].removeprefix("inat-") for name in rows["id"]}
    entries = collect(raw, shelf, trained)
    names = {path.stem: path.name for path in shelf.photos.iterdir()}
    with ThreadPoolExecutor(2) as pool:
        facts = list(
            pool.map(lambda e: measured(shelf, names[e["id"]], e.get("birds")), entries)
        )
    for entry, fact in zip(entries, facts):
        entry |= fact
    small = np.stack([entry.pop("small") for entry in entries])

    # Out: photos that a model of beaker has learned from, and the second copy of a photo.
    trained_names, trained_small = trained_thumbnails(raw, pack)
    out = {}
    for i, j, _ in twins(small, trained_small):
        out.setdefault(i, "also in " + trained_names[j].split("-")[0])
    root = list(range(len(entries)))

    def top(i):
        while root[i] != i:
            i = root[i]
        return i

    def tie(i, j):
        root[max(top(i), top(j))] = min(top(i), top(j))

    for i, j, alike in twins(small, small, same=True):
        tie(i, j)
        if alike > SAME and not (
            entries[i]["source"] == entries[j]["source"] == "ovis"
        ):
            out.setdefault(j, "twice")
    first = {}
    for i, entry in enumerate(entries):
        tie(i, first.setdefault(entry["group"], i))
    on_flickr = sorted(
        (e["flickr"], i) for i, e in enumerate(entries) if e.get("flickr")
    )
    for (a, i), (b, j) in zip(on_flickr, on_flickr[1:]):
        if b - a < FLICKR_SERIES:
            tie(i, j)
    # Photographers and series that the detector knows are for development only.
    people, numbers = trained_people(raw, pack)
    known = set()
    for i, entry in enumerate(entries):
        number = entry.get("flickr") or -(10**9)
        k = bisect(numbers, number)
        if entry["group"].removeprefix("person ") in people or any(
            abs(number - near) < FLICKR_SERIES
            for near in numbers[max(k - 1, 0) : k + 1]
        ):
            known.add(i)
    print("known to the detector:", Counter(entries[i]["source"] for i in known))
    print("left out:", Counter((entries[i]["source"], why) for i, why in out.items()))

    # A group goes to one part. Groups are dealt in the order of a hash, source by source, and
    # development gets a quarter or what the detector knows, whichever is more.
    groups = defaultdict(list)
    for i in range(len(entries)):
        if i not in out:
            groups[top(i)].append(i)
    strata = defaultdict(list)
    for members in groups.values():
        lead = entries[members[0]]
        several = (lead.get("birds") or 0) > 1
        first_id = min(entries[i]["id"] for i in members)
        strata[lead["source"], several].append(
            (digest(f"{SALT} {first_id}".encode()), members)
        )
    rows = []
    for (source, several), dealt in sorted(strata.items()):
        total = sum(len(members) for _, members in dealt)
        of_dev = [members for _, members in dealt if known & set(members)]
        others = [members for _, members in sorted(dealt) if not known & set(members)]
        while others and sum(map(len, of_dev)) < total / 4:
            of_dev.append(others.pop())
        start = int(digest(f"{SALT} {source} {several}".encode()), 16) % 3
        hands = [(PARTS[0], members) for members in of_dev]
        hands += [
            (PARTS[1 + turn % 3], members) for turn, members in enumerate(others, start)
        ]
        for split, members in hands:
            if any(entries[i]["id"] in SEEN for i in members):
                split = PARTS[0]
            rows += [
                entries[i] | dict(split=split, order=min(members)) for i in members
            ]
    numbers = {
        order: n for n, order in enumerate(sorted({row["order"] for row in rows}))
    }
    for row in rows:
        row["group"] = numbers[row.pop("order")]
        row.pop("flickr", None)
        # An address that follows from the id is not repeated.
        if row["source"] in PATTERNS:
            row["url"] = None
    return listed(rows)


def listed(rows: list[dict]) -> pl.DataFrame:
    columns = {
        "id": pl.String, "split": pl.String, "source": pl.String, "group": pl.Int32,
        "sha256": pl.String, "label": pl.String, "bytes": pl.Int32, "width": pl.Int16,
        "height": pl.Int16, "birds": pl.Int16, "complete": pl.Boolean, "largest": pl.Int16,
        "smallest": pl.Int16, "share": pl.Float32, "solidity": pl.Float32,
        "neighbour": pl.Boolean, "occluded": pl.Boolean, "cut_off": pl.Boolean,
        "flight": pl.Boolean, "water": pl.Boolean, "branches": pl.Boolean, "light": pl.Float32,
        "licence": pl.String, "url": pl.String,
    }  # fmt: skip
    return pl.DataFrame(
        [{name: row.get(name) for name in columns} for row in rows], schema=columns
    ).sort("source", "id")


def add(data: Path, pack: Path, files: pl.DataFrame) -> pl.DataFrame:
    """The photos of LATER: all from its sources, except those that are in an earlier part or in the
    detector's pack, or twice."""
    raw, shelf = data / "raw", Shelf(data / "all")
    entries = [e for e in collect_later(raw, shelf) if e["id"] not in ELSEWHERE]
    names = {path.stem: path.name for path in shelf.photos.iterdir()}
    for entry in entries:
        entry |= measured(shelf, names[entry["id"]], entry["birds"])
    small = np.stack([entry.pop("small") for entry in entries])

    def earlier():
        for split in PARTS:
            for path in sorted((data / split / "photos").iterdir()):
                yield path.stem, thumbnail(path.read_bytes())

    known = [kept(raw, "parts", earlier), kept(raw, "pack", lambda: packed(pack))]
    out = {i for _, theirs in known for i, _, _ in twins(small, theirs)}
    print("in an earlier part or known to the detector:", len(out))
    group = list(range(len(entries)))
    for i, j, alike in twins(small, small, same=True):
        if alike > SAME:
            out.add(j)
        group = [group[i] if g == group[j] else g for g in group]
    first = files["group"].max() + 1
    rows = [
        entry | dict(split=LATER, group=first + group[i])
        for i, entry in enumerate(entries)
        if i not in out
    ]
    print(LATER, Counter(row["source"] for row in rows), "left out:", len(out))
    return pl.concat([files, listed(rows)])


PATTERNS = {
    "open-images",
    "open-images-no-bird",
    "coconut",
    "coco-no-bird",
    "coco-no-object",
    "imagenet-s",
}


def gather(data: Path):
    """Take photos and labels out of the parts again, to deal them anew."""
    Shelf(data / "all")
    for kind in ("photos", "labels"):
        for split in PARTS:
            for path in (data / split / kind).glob("*"):
                path.replace(data / "all" / kind / path.name)


def place(data: Path, files: pl.DataFrame):
    """Move photos and labels into the folder of their part, where nobody meets a sealed one."""
    for kind in ("photos", "labels"):
        found = {path.stem: path for path in (data / "all" / kind).iterdir()}
        for name, split in files.select("id", "split").iter_rows():
            if name in found:
                folder = data / split / kind
                folder.mkdir(parents=True, exist_ok=True)
                found[name].replace(folder / found[name].name)


def check(data: Path, files: pl.DataFrame) -> dict[str, str]:
    """What is missing or differs from the list, by photo."""
    wrong = {}
    found = {
        path.stem: path
        for split in (*PARTS, LATER)
        for path in (data / split / "photos").glob("*")
    }
    for name, split, photo, drawn in files.select(
        "id", "split", "sha256", "label"
    ).iter_rows():
        if name not in found:
            wrong[name] = "photo missing"
        elif digest(found[name].read_bytes()) != photo:
            wrong[name] = "photo differs"
        elif drawn:
            path = data / split / "labels" / f"{name}.png"
            label = (
                cv2.imread(str(path), cv2.IMREAD_UNCHANGED) if path.exists() else None
            )
            if label is None:
                wrong[name] = "label missing"
            elif label_digest(label) != drawn:
                wrong[name] = "label differs"
    print(f"{len(files)} photos;", dict(Counter(wrong.values())) or "all as listed")
    return wrong


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("data", type=Path)
    parser.add_argument("--rebuild", type=Path, metavar="PACK")
    parser.add_argument("--add", type=Path, metavar="PACK")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    files = pl.read_parquet(HERE / "files.parquet")
    if args.rebuild:
        gather(args.data)
        later = files.filter(pl.col("split") == LATER)
        files = pl.concat([rebuild(args.data, args.rebuild), later])
    if args.add:
        files = add(args.data, args.add, files.filter(pl.col("split") != LATER))
    if args.rebuild or args.add:
        files.write_parquet(
            HERE / "files.parquet", compression="zstd", compression_level=19
        )
        place(args.data, files)
    wrong = check(args.data, files)
    if wrong and not args.rebuild and not args.add:
        chosen = args.data / "raw" / "inaturalist" / "chosen.json"
        if not chosen.exists():
            chosen.parent.mkdir(parents=True, exist_ok=True)
            listed = files.filter(pl.col("source").str.starts_with("inat-"))
            found = [
                dict(
                    photo=name[5:], url=url, licence=licence, person=0, kind=source[5:]
                )
                for name, url, licence, source in listed.select(
                    "id", "url", "licence", "source"
                ).iter_rows()
            ]
            chosen.write_text(json.dumps(found))
        sources = dict(files.select("id", "source").iter_rows())
        wanted = {name: sources[name] for name in wrong}
        shelf = Shelf(args.data / "all", wanted)
        if any(name.startswith(("in-", "o365-")) for name in wrong):
            collect_later(args.data / "raw", shelf)
        if any(not name.startswith(("in-", "o365-")) for name in wrong):
            collect(args.data / "raw", shelf, set())
        place(args.data, files)
        wrong = check(args.data, files)
    raise SystemExit(1 if wrong else 0)


if __name__ == "__main__":
    main()
