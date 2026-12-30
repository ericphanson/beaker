"""Collect the training crops: a bird and its surroundings, squeezed into 1024 x 1024 pixels.

    python prepare.py open-images --pack PACK --out DIR    birds of Open Images that people have outlined
    python prepare.py crops --pack PACK --out DIR --cub SEGMENTATIONS --cub-names images.txt

PACK is the training set of the detector (detector_model/pack.py). `crops` writes DIR/crops.bin with a JPEG for each bird, and
an outline as PNG if people have drawn one, and DIR/crops.parquet with their places and boxes. Outlines come from
CUB-200-2011, COCO and Open Images. Nothing by a photographer of evaluation/ is used, as far as Open Images names them.
"""

import argparse
import io
import shutil
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import polars as pl
from PIL import Image

import crops

SIZE = 1024
MARGIN = 0.30  # more than at run time, so that boxes and views can vary in training
LEAST = 28  # pixels
OPEN_IMAGES = "https://storage.googleapis.com/openimages/"
COCO = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
EVALUATION = Path(__file__).resolve().parent.parent / "evaluation"
BIRDS = {
    "Bird", "Blue jay", "Canary", "Chicken", "Duck", "Eagle", "Falcon", "Goose", "Magpie", "Ostrich",
    "Owl", "Parrot", "Penguin", "Raven", "Sparrow", "Swan", "Turkey", "Woodpecker",
}  # fmt: skip


def fetch(url: str, path: Path) -> Path:
    if not path.exists():
        part = path.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=120) as answer, part.open("wb") as out:
            shutil.copyfileobj(answer, out, 1 << 22)
        part.rename(path)
    return path


def person(column: str) -> pl.Expr:
    return pl.col(column).str.extract(r"/(?:people|photos)/([^/]+)")


def open_images(args):
    """Masks and photos of birds from the training part, which no evaluation uses."""
    raw = args.out / "open-images"
    (raw / "photos").mkdir(parents=True, exist_ok=True)
    (raw / "masks").mkdir(exist_ok=True)
    tested = set()
    for part in ("cutout", "detector"):
        files = pl.read_parquet(EVALUATION / part / "files.parquet")
        tested |= {i[3:] for i in files["id"].to_list() if i.startswith("oi-")}
    people = set()
    for part in ("validation", "test"):
        url = f"{OPEN_IMAGES}2018_04/{part}/{part}-images-with-rotation.csv"
        about = pl.read_csv(fetch(url, raw / f"{part}.csv"), infer_schema_length=0)
        about = about.filter(pl.col("ImageID").is_in(list(tested)))
        people |= set(about.select(person("AuthorProfileURL")).to_series().drop_nulls())
    url = f"{OPEN_IMAGES}2018_04/train/train-images-boxable-with-rotation.csv"
    photos = pl.scan_csv(fetch(url, raw / "train.csv"), infer_schema_length=0)
    names = pl.read_csv(
        fetch(OPEN_IMAGES + "v7/oidv7-class-descriptions-boxable.csv", raw / "names.csv"),
        new_columns=["mid", "name"],
    )
    birds = names.filter(pl.col("name").is_in(list(BIRDS)))["mid"].to_list()
    url = f"{OPEN_IMAGES}v5/train-annotations-object-segmentation.csv"
    masks = (
        pl.scan_csv(fetch(url, raw / "masks.csv"), infer_schema_length=0)
        .filter(pl.col("LabelName").is_in(birds))
        .with_columns(iou=pl.col("PredictedIoU").cast(pl.Float32, strict=False))
        .collect()
    )
    print(f"{len(masks)} masks, {len(people)} photographers to leave out", flush=True)
    about = photos.filter(
        pl.col("ImageID").is_in(masks["ImageID"].unique().to_list())
        & pl.col("Rotation").fill_null("0.0").is_in(["0.0", "0"])
        & ~pl.col("ImageID").is_in(list(tested))
    ).with_columns(who=person("AuthorProfileURL"))
    about = about.select("ImageID", "who").collect()
    about = about.filter(~pl.col("who").fill_null("").is_in(list(people)))
    masks = masks.join(about, on="ImageID", how="inner")
    masks = masks.filter(pl.col("iou").fill_null(1) >= 0.75)
    print(f"{len(masks)} masks in {masks['ImageID'].n_unique()} photos stay", flush=True)

    def photo(key: str):
        url = f"https://open-images-dataset.s3.amazonaws.com/train/{key}.jpg"
        for _ in range(3):
            try:
                return fetch(url, raw / "photos" / f"{key}.jpg")
            except OSError:
                pass

    with ThreadPoolExecutor(48) as pool:
        got = [p for p in pool.map(photo, masks["ImageID"].unique().sort()) if p]
    print(f"{len(got)} photos", flush=True)
    for digit in "0123456789abcdef":
        wanted = masks.filter(pl.col("ImageID").str.starts_with(digit))["MaskPath"]
        url = f"{OPEN_IMAGES}v5/train-masks/train-masks-{digit}.zip"
        archive = fetch(url, raw / "masks.zip")
        with zipfile.ZipFile(archive) as file:
            for name in wanted:
                (raw / "masks" / name).write_bytes(file.read(name))
        archive.unlink()
        print(digit, len(wanted), flush=True)
    masks.write_parquet(raw / "masks.parquet")


# ---------------------------------------------------------------- the crops


def squeezed(photo: Image.Image, view, size: int = SIZE) -> Image.Image:
    return photo.resize((size, size), Image.Resampling.BICUBIC, box=view)


def record(photo: Image.Image, box, others, outline: np.ndarray | None):
    """The files and the row of a bird, or None if it is too small."""
    region = crops.whole(box, *photo.size)
    if not region or max(region[2] - region[0], region[3] - region[1]) < LEAST:
        return None
    view = crops.view_of(region, *photo.size, MARGIN)
    jpeg, png = io.BytesIO(), b""
    squeezed(photo, view).save(jpeg, "JPEG", quality=92)
    if outline is not None:
        shape = Image.fromarray((outline > 0).astype(np.uint8) * 255)
        shape = np.asarray(shape.resize((SIZE, SIZE), Image.Resampling.BILINEAR, box=view))
        png = cv2.imencode(".png", (shape >= 128).astype(np.uint8) * 255)[1].tobytes()
    near = [crops.inside(o, view) for o in others]
    near = [o for o in near if min(o[2], 1) > max(o[0], 0) and min(o[3], 1) > max(o[1], 0)]
    row = dict(
        box=crops.inside(box, view),
        others=np.array(near, np.float32).ravel(),
        side=max(region[2] - region[0], region[3] - region[1]),
        view=np.array(view, np.int32),
    )
    return row, jpeg.getvalue(), png


def overlap(one, other) -> float:
    wide = min(one[2], other[2]) - max(one[0], other[0])
    high = min(one[3], other[3]) - max(one[1], other[1])
    both = max(wide, 0) * max(high, 0)
    area = sum((b[2] - b[0]) * (b[3] - b[1]) for b in (one, other))
    return both / max(area - both, 1e-6)


def box_around(shape: np.ndarray):
    rows, columns = shape.any(1).nonzero()[0], shape.any(0).nonzero()[0]
    return [columns[0], rows[0], columns[-1] + 1, rows[-1] + 1]


def from_pack(job) -> list:
    """The birds of a photo of the detector's training set. `outlines` maps a size to a list of shapes."""
    pack, row, count, outline_of = job
    with open(pack / "train.bin", "rb") as file:
        file.seek(row["offset"])
        photo = Image.open(io.BytesIO(file.read(row["size"]))).convert("RGB")
    boxes = np.reshape(row["boxes"], (-1, 4))[np.asarray(row["classes"]) == 0]
    around = np.reshape(row["ignore"], (-1, 4))[np.asarray(row["ignore_classes"]) <= 0]
    kind, what = outline_of or (None, None)
    shapes = []
    if kind == "cub":
        shape = np.asarray(Image.open(what).convert("L").resize(photo.size))
        shapes = [shape >= 128]
    elif kind == "coco":
        from pycocotools import mask as rle

        for polygons, high, wide in what:
            shape = rle.decode(rle.merge(rle.frPyObjects(polygons, high, wide)))
            shapes.append(cv2.resize(shape, photo.size, interpolation=cv2.INTER_NEAREST) > 0)
    shapes = [(box_around(s), s) for s in shapes if s.any()]
    longer = (boxes[:, 2:] - boxes[:, :2]).max(1) if len(boxes) else np.zeros(0)
    order = np.random.default_rng(row["offset"] % 2**32).permutation(len(boxes))
    order = [k for k in order if longer[k] >= LEAST][:count]
    out = []
    for k in order:
        others = [b for j, b in enumerate(boxes) if j != k] + list(around)
        best = max(shapes, key=lambda s: overlap(s[0], boxes[k]), default=None)
        mine = best[1] if best and overlap(best[0], boxes[k]) > 0.7 else None
        if kind and mine is None:
            continue
        if made := record(photo, boxes[k], others, mine):
            made[0].update(photo=row["id"], source=row["source"], drawn=mine is not None)
            out.append(made)
    return out


def from_open_images(job) -> list:
    raw, key, names = job
    photo = Image.open(raw / "photos" / f"{key}.jpg").convert("RGB")
    shapes = []
    for name in names:
        shape = np.asarray(Image.open(raw / "masks" / name).convert("L").resize(photo.size)) > 127
        # A bird often has two classes, such as Bird and Duck
        if shape.any() and all(
            (shape & s).sum() < 0.6 * (shape | s).sum() for _, s in shapes
        ):
            shapes.append((box_around(shape), shape))
    out = []
    for k, (box, shape) in enumerate(shapes[:6]):
        others = [b for j, (b, _) in enumerate(shapes) if j != k]
        if made := record(photo, box, others, shape):
            made[0].update(photo=f"oi-{key}", source="openimages", drawn=True)
            out.append(made)
    return out


def coco_shapes(raw: Path) -> dict:
    import json

    with zipfile.ZipFile(fetch(COCO, raw / "coco.zip")) as file:
        truth = json.loads(file.read("annotations/instances_train2017.json"))
    sizes = {i["id"]: (i["height"], i["width"]) for i in truth["images"]}
    shapes = {}
    for a in truth["annotations"]:
        if a["category_id"] == 16 and not a["iscrowd"]:
            shapes.setdefault(a["image_id"], []).append((a["segmentation"], *sizes[a["image_id"]]))
    return shapes


def make_crops(args):
    table = pd.read_parquet(args.pack / "train.parquet")
    has_birds = np.array([bool((classes == 0).any()) for classes in table.classes])
    table = table[(table.split == "train").to_numpy() & has_birds]
    names = dict(line.split() for line in args.cub_names.read_text().splitlines())
    shapes = coco_shapes(args.out)
    drawn = args.out / "open-images" / "masks.parquet"
    drawn = pl.read_parquet(drawn).group_by("ImageID").agg("MaskPath")
    has = {f"oi-{key}" for key in drawn["ImageID"]}
    limits = {"cub": 1, "coco-bird": 4, "inat17": 2, "inat-flocks": 5, "openimages": 3}
    jobs = []
    for row in table.to_dict("records"):
        outline = None
        if row["source"] == "cub":
            outline = ("cub", args.cub / names[row["id"][4:]].replace(".jpg", ".png"))
        elif row["source"] == "coco-bird":
            outline = ("coco", shapes.get(int(row["id"][5:]), []))
        elif row["id"] in has:
            continue
        jobs.append((args.pack, row, limits[row["source"]], outline))
    raw = args.out / "open-images"
    drawn = [
        (raw, key, names)
        for key, names in drawn.sort("ImageID").iter_rows()
        if (raw / "photos" / f"{key}.jpg").exists()
    ]
    rng = np.random.default_rng(0)
    rng.shuffle(jobs)
    rows = []
    with (args.out / "crops.bin").open("wb") as out, ProcessPoolExecutor(args.jobs) as pool:
        for work, todo in ((from_open_images, drawn), (from_pack, jobs)):
            for made in pool.map(work, todo, chunksize=16):
                for row, jpeg, png in made:
                    row |= dict(offset=out.tell(), size=len(jpeg), outline=len(png))
                    out.write(jpeg + png)
                    rows.append(row)
            print(work.__name__, len(rows), flush=True)
    table = pd.DataFrame(rows)
    table.to_parquet(args.out / "crops.parquet")
    print(table.groupby(["source", "drawn"]).size())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", choices=("open-images", "crops"))
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cub", type=Path)
    parser.add_argument("--cub-names", type=Path)
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    open_images(args) if args.what == "open-images" else make_crops(args)


if __name__ == "__main__":
    main()
