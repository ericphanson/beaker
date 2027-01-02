# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "opencv-python-headless", "pandas", "pyarrow"]
# ///
"""Pack the photos and bounding boxes of all sources into two files per split.

    uv run models/detector/training/pack.py --data DIR --out DIR [--only train|test]

Two large files are much faster to copy to a rented GPU than 100,000 small ones. For each split, this writes
`<split>.bin` (the concatenated JPEG files) and `<split>.parquet` (one row per photo). README.md lists the sources and
the subdirectories that --data has to contain.

Boxes are stored as x0, y0, x1, y1 in pixels of the stored photo, flattened into one list. The columns are:
  boxes, classes, orient        the labeled objects. `orient` is an angle in radians, or NaN
  ignore, ignore_classes        regions that are ignored in training and evaluation. Class -1 stands for all classes
  known                         a bit mask. Bit c is set if every object of class c in the photo is labeled
"""

import argparse
import json
import zlib
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

CLASSES = ("bird", "head", "eye", "beak")
BIRD, HEAD, EYE, BEAK = range(4)
ALL_KNOWN = 0b1111
BIRD_KNOWN = 0b0001


# The row of a photo, and a function that reads its file. Each job only reads the photos that it packs.
Job = tuple[dict, Callable[[], bytes]]


def bucket(key: str, buckets: int) -> int:
    """A pseudorandom number that only depends on the photo, so that the splits are the same in every run."""
    return zlib.crc32(f"beaker {key}".encode()) % buckets


def row(
    key: str,
    source: str,
    split: str,
    known: int,
    boxes=(),
    classes=(),
    orient=(),
    ignore=(),
    ignore_classes=(),
):
    boxes, ignore = np.reshape(boxes, (-1, 4)), np.reshape(ignore, (-1, 4))
    orient = np.full(len(boxes), np.nan) if len(orient) == 0 else orient
    return {
        "id": key,
        "source": source,
        "split": split,
        "known": known,
        "boxes": boxes.astype(np.float32).ravel(),
        "classes": np.asarray(classes, np.int8),
        "orient": np.asarray(orient, np.float32),
        "ignore": ignore.astype(np.float32).ravel(),
        "ignore_classes": np.asarray(ignore_classes, np.int8),
    }


class Tar:
    """The photos in an uncompressed tar file, for which there is an index with the name, offset and size of each file."""

    def __init__(self, path: Path):
        self.file = path.open("rb")
        index = pd.read_parquet(path.with_suffix("").with_suffix(".index.parquet"))
        self.members = {
            Path(m).name: (o, s)
            for m, o, s in zip(index.member, index.offset, index["size"], strict=True)
        }

    def read(self, name: str) -> bytes:
        offset, size = self.members[name]
        self.file.seek(offset)
        return self.file.read(size)


def tars(folder: Path) -> list[Tar]:
    return [Tar(path) for path in sorted(folder.glob("*.tar"))]


# CUB-200-2011: one bird per photo with 15 keypoints -------------------------------------------------

HEAD_POINTS = ("beak", "crown", "forehead", "left eye", "nape", "right eye", "throat")


def cub_objects(
    bird: np.ndarray, points: dict[str, np.ndarray]
) -> tuple[list, list, list]:
    """The box of the bird, and boxes for its head, eyes and beak, which are derived from the visible keypoints.

    We turn a keypoint into a box by adding a margin of 15% of the size of the head, but at least 2% and at most 8% of
    the size of the bird. For v1, the margin was always 10 px. That works for birds of the median size in CUB, but it
    is several times too small or too large for birds that fill the frame or are tiny.
    """
    size = float(np.sqrt((bird[2] - bird[0]) * (bird[3] - bird[1])))
    head = np.array([points[name] for name in HEAD_POINTS if name in points]).reshape(
        -1, 2
    )
    extent = (
        np.linalg.norm(head[:, None] - head[None], axis=-1).max()
        if len(head) > 2
        else 0.3 * size
    )
    margin = np.clip(0.15 * extent, 0.02 * size, 0.08 * size)

    def around(xy: np.ndarray) -> list[float]:
        return [*(xy.min(0) - margin), *(xy.max(0) + margin)]

    def angle(start: np.ndarray, end: np.ndarray) -> float:
        dx, dy = end - start
        return float(np.arctan2(dy, dx)) if dx or dy else np.nan

    eyes = [points[name] for name in ("left eye", "right eye") if name in points]
    boxes, classes, orient = [list(bird)], [BIRD], [np.nan]
    if "crown" in points and "tail" in points:
        orient[0] = angle(points["crown"], points["tail"])
    if len(head):
        boxes.append(around(head))
        classes.append(HEAD)
        orient.append(
            angle(np.mean(eyes, 0), points["beak"])
            if eyes and "beak" in points
            else np.nan
        )
    for eye in eyes:
        boxes.append(around(eye[None]))
        classes.append(EYE)
        orient.append(np.nan)
    if "beak" in points:
        boxes.append(around(points["beak"][None]))
        classes.append(BEAK)
        orient.append(np.nan)
    return boxes, classes, orient


def cub(data: Path, split: str) -> Iterator[Job]:
    root = data / "cub" / "CUB_200_2011"

    def table(name: str, columns: list[str]) -> pd.DataFrame:
        return pd.read_csv(root / name, sep=" ", names=columns)

    photos = table("images.txt", ["id", "path"]).merge(
        table("train_test_split.txt", ["id", "train"])
    )
    photos = photos.merge(table("bounding_boxes.txt", ["id", "x", "y", "w", "h"]))
    names = [
        line.split(" ", 1)[1].strip() for line in (root / "parts/parts.txt").open()
    ]
    parts = table("parts/part_locs.txt", ["id", "part", "x", "y", "visible"]).query(
        "visible == 1"
    )
    points = {
        key: {
            names[p - 1]: np.array([x, y])
            for p, x, y in zip(g.part, g.x, g.y, strict=True)
        }
        for key, g in parts.groupby("id")
    }
    for p in photos.itertuples():
        role = "test" if not p.train else "dev" if bucket(p.path, 15) == 0 else "train"
        if (role == "test") == (split == "test"):
            bird = np.array([p.x, p.y, p.x + p.w, p.y + p.h])
            boxes, classes, orient = cub_objects(bird, points.get(p.id, {}))
            yield (
                row(f"cub-{p.id}", "cub", role, ALL_KNOWN, boxes, classes, orient),
                (root / "images" / p.path).read_bytes,
            )


# iNaturalist 2017: boxes drawn by people, with birds of all sizes -----------------------------------


def inat17(data: Path, split: str) -> Iterator[Job]:
    photos = pd.read_parquet(data / "inat17" / "selection.parquet")
    photos = photos[(photos.role == "test") == (split == "test")].drop_duplicates(
        "file_name"
    )
    boxes = pd.read_parquet(data / "inat17" / "boxes.parquet")
    boxes = {
        key: g
        for key, g in boxes[boxes.file_name.isin(photos.file_name)].groupby("file_name")
    }
    for p in photos.itertuples():
        g = boxes.get(p.file_name)
        if g is None:
            continue
        crowd = g.iscrowd.to_numpy() > 0
        xyxy = g[["x0", "y0", "x1", "y1"]].to_numpy()
        yield (
            row(
                f"inat17-{Path(p.file_name).stem}",
                "inat17",
                p.role,
                BIRD_KNOWN,
                xyxy[~crowd],
                [BIRD] * int((~crowd).sum()),
                (),
                xyxy[crowd],
                [-1] * int(crowd.sum()),
            ),
            (data / "inat17" / "photos" / p.key).read_bytes,
        )


# Open Images V7: flocks, some with group boxes ------------------------------------------------------------


def openimages(data: Path, split: str) -> Iterator[Job]:
    if split == "test":
        return
    shards = tars(data / "openimages")
    where = {name: shard for shard in shards for name in shard.members}
    for p in pd.read_parquet(data / "openimages" / "train_rows.parquet").itertuples():
        size = np.array([p.width, p.height] * 2)
        birds = np.array([list(b) for b in as_list(p.bird_boxes)]).reshape(-1, 4) * size
        skip = (
            np.array(
                [
                    list(b)
                    for b in [*as_list(p.group_boxes), *as_list(p.depiction_boxes)]
                ]
            ).reshape(-1, 4)
            * size
        )
        name = Path(p.path).name
        role = "dev" if bucket(p.item_id, 50) == 0 else "train"
        yield (
            row(
                p.item_id,
                "openimages",
                role,
                BIRD_KNOWN,
                birds,
                [BIRD] * len(birds),
                (),
                skip,
                [-1] * len(skip),
            ),
            partial(where[name].read, name),
        )


def as_list(value) -> list:
    return json.loads(value) if isinstance(value, str) else list(value)


# iNaturalist flocks at full resolution, with checked boxes from two large COCO detectors ----------------


def flocks_train(data: Path, split: str) -> Iterator[Job]:
    if split == "test":
        return
    where = {
        name: shard for shard in tars(data / "inat-flocks") for name in shard.members
    }
    for p in pd.read_parquet(
        data / "inat-flocks" / "teacher_rows.parquet"
    ).itertuples():
        size = np.array([p.width, p.height] * 2)
        birds = np.array(as_list(p.boxes)).reshape(-1, 4) * size
        skip = np.array(as_list(p.ignore)).reshape(-1, 4) * size
        name = Path(p.relative_path).name
        role = "dev" if bucket(p.item_id, 30) == 0 else "train"
        yield (
            row(
                p.item_id,
                "inat-flocks",
                role,
                BIRD_KNOWN,
                birds,
                [BIRD] * len(birds),
                (),
                skip,
                [-1] * len(skip),
            ),
            partial(where[name].read, name),
        )


def flocks_test(data: Path, split: str) -> Iterator[Job]:
    if split == "train":
        return
    where = {
        name: shard for shard in tars(data / "flocks-test") for name in shard.members
    }
    photos = pd.read_csv(data / "flocks-test" / "MANIFEST.csv")
    groups = dict(
        iter(pd.read_parquet(data / "flocks-test" / "boxes.parquet").groupby("item_id"))
    )
    stems = {Path(name).stem: name for name in where}
    for p in photos.itertuples():
        g = groups.get(p.item_id)
        size = np.array([p.width, p.height] * 2)
        xyxy = (
            np.zeros((0, 4))
            if g is None
            else g[["x0", "y0", "x1", "y1"]].to_numpy() * size
        )
        skip = np.zeros(0, bool) if g is None else (g.crowd | g.unsure).to_numpy(bool)
        name = stems[Path(p.image).stem]
        yield (
            row(
                p.item_id,
                "flocks",
                "test",
                BIRD_KNOWN,
                xyxy[~skip],
                [BIRD] * int((~skip).sum()),
                (),
                xyxy[skip],
                [-1] * int(skip.sum()),
            ),
            partial(where[name].read, name),
        )


# COCO 2017 --------------------------------------------------------------------------------------------


def coco(data: Path, split: str) -> Iterator[Job]:
    name = "val" if split == "test" else "train"
    truth = json.loads(
        (data / "coco" / "annotations" / f"instances_{name}2017.json").read_text()
    )
    birds = {}
    for a in truth["annotations"]:
        if a["category_id"] == 16:
            birds.setdefault(a["image_id"], []).append(a)
    for part, keep in (("bird", 10**9), ("nobird", 3000 if split == "test" else 10000)):
        for shard in tars(data / "coco" / f"{name}-{part}"):
            for member in sorted(shard.members, key=lambda m: bucket(m, 1 << 32))[
                :keep
            ]:
                key = int(Path(member).stem.split("-")[-1])
                objects = birds.get(key, [])
                if bool(objects) != (part == "bird"):
                    continue
                xyxy = np.array(
                    [
                        [x, y, x + w, y + h]
                        for x, y, w, h in (a["bbox"] for a in objects)
                    ]
                ).reshape(-1, 4)
                crowd = np.array([bool(a["iscrowd"]) for a in objects], bool)
                role = "test" if split == "test" else "train"
                known = BIRD_KNOWN if objects else ALL_KNOWN
                yield (
                    row(
                        f"coco-{key}",
                        f"coco-{part}",
                        role,
                        known,
                        xyxy[~crowd],
                        [BIRD] * int((~crowd).sum()),
                        (),
                        xyxy[crowd],
                        [-1] * int(crowd.sum()),
                    ),
                    partial(shard.read, member),
                )


# Animals, plants and fungi that are not birds ---------------------------------------------------------


def nonbirds(data: Path, split: str) -> Iterator[Job]:
    for shard in tars(data / f"nonbirds-{split}"):
        for member in sorted(shard.members, key=lambda m: bucket(m, 1 << 32))[
            : 2000 if split == "test" else None
        ]:
            role = (
                "test"
                if split == "test"
                else "dev"
                if bucket(member, 50) == 0
                else "train"
            )
            yield (
                row(f"nonbird-{Path(member).stem}", "nonbirds", role, ALL_KNOWN),
                partial(shard.read, member),
            )


# ------------------------------------------------------------------------------------------------------

SOURCES = {
    f.__name__: f
    for f in (cub, inat17, openimages, flocks_train, flocks_test, coco, nonbirds)
}


def shrink(row: dict, jpeg: bytes, limit: int) -> tuple[dict, bytes] | None:
    """Scales the photo down to `limit` and drops tiny boxes. Returns `None` if the photo can't be decoded."""
    photo = cv2.imdecode(
        np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    )
    if photo is None:
        return None
    height, width = photo.shape[:2]
    scale = min(1, limit / max(height, width))
    if scale < 1 or jpeg[:2] != b"\xff\xd8":
        width, height = round(width * scale), round(height * scale)
        photo = cv2.resize(photo, (width, height), interpolation=cv2.INTER_AREA)
        jpeg = cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
    limits = np.array([width, height] * 2)
    for name in ("boxes", "ignore"):
        row[name] = np.clip(row[name].reshape(-1, 4) * scale, 0, limits).astype(
            np.float32
        )
    good = (row["boxes"][:, 2:] - row["boxes"][:, :2]).min(1, initial=np.inf) >= 1
    row["boxes"], row["classes"], row["orient"] = (
        row["boxes"][good].ravel(),
        row["classes"][good],
        row["orient"][good],
    )
    row["ignore"] = row["ignore"].ravel()
    return row | {"width": width, "height": height}, jpeg


def shrink_source(args: tuple[str, Path, str, int, int, int, Path]) -> pd.DataFrame:
    name, data, split, limit, part, parts, out = args
    rows, offset = [], 0
    with out.open("wb") as f:
        for i, (row, read) in enumerate(SOURCES[name](data, split)):
            if i % parts == part and (done := shrink(row, read(), limit)):
                rows.append(
                    done[0] | {"part": out.name, "offset": offset, "size": len(done[1])}
                )
                offset += f.write(done[1])
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", choices=("train", "test"))
    parser.add_argument("--sources", nargs="+", default=list(SOURCES), choices=SOURCES)
    parser.add_argument(
        "--long-side",
        type=int,
        default=1600,
        help="maximum length of the longer side of training photos, in pixels. For test photos, it is always 2048",
    )
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    for split in (args.only,) if args.only else ("test", "train"):
        limit = 2048 if split == "test" else args.long_side
        jobs = [
            (
                name,
                args.data,
                split,
                limit,
                part,
                args.jobs,
                args.out / f"{split}-{name}-{part}.part",
            )
            for name in args.sources
            for part in range(args.jobs)
        ]
        with ProcessPoolExecutor(args.jobs) as pool:
            tables = [t for t in pool.map(shrink_source, jobs) if len(t)]
        with (args.out / f"{split}.bin").open("wb") as out:
            for table in tables:
                part = args.out / table.part.iloc[0]
                table.offset += out.tell()
                with part.open("rb") as f:
                    while block := f.read(1 << 24):
                        out.write(block)
        for job in jobs:
            job[-1].unlink(missing_ok=True)
        table = pd.concat(tables, ignore_index=True).drop(columns="part")
        table.to_parquet(args.out / f"{split}.parquet")
        table["birds"] = [int((c == BIRD).sum()) for c in table.classes]
        print(split, f"{(args.out / f'{split}.bin').stat().st_size / 1e9:.1f} GB")
        print(
            table.groupby(["source", "split"]).agg(
                photos=("id", "size"), birds=("birds", "sum")
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
