"""Chooses the photos for collect.py, and stores them as each model gets them.

    python prepare.py detect PACK --out DETECT              # 560 training photos of the detector (models/detector/training/pack.py)
    python prepare.py identify CROPS --out IDENTIFY         # 3,000 validation crops of the species model (models/species/training/README.md)
    python prepare.py cutout DETECT --birds BIRDS.parquet --out CUTOUT
    python prepare.py quality DETECT VAL2 --out QUALITY

BIRDS.parquet has the detector's boxes for the photos in DETECT, from models/smaller-files/evaluation/detect.py. VAL2 has the 1,947 validation
photos of the second look in models/detector/evaluation/PLAN-small.md. None of these photos were part of a comparison that decided
something: the comparisons of the species model leave out the crops that we took from its validation set."""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parents[2] / "models/cutout/training"))

DETECT = {"openimages": 120, "inat17": 130, "cub": 40, "nonbirds": 40, "inat-flocks": 130, "coco-bird": 50, "coco-nobird": 50}  # fmt: skip


def detect(args) -> None:
    table = pd.read_parquet(args.photos[0] / "train.parquet")
    table = table[table.split == "train"]
    parts = [
        table[table.source == s].sample(n, random_state=0) for s, n in DETECT.items()
    ]
    table = pd.concat(parts).sample(frac=1, random_state=0)
    table[["id", "source"]].to_csv(args.out / "list.csv", index=False)
    content = np.memmap(args.photos[0] / "train.bin", np.uint8, "r")
    for photo in table.itertuples():
        jpeg = content[photo.offset : photo.offset + photo.size]
        (args.out / f"{photo.id}.jpg").write_bytes(jpeg.tobytes())


def identify(args) -> None:
    table = pd.read_parquet(args.photos[0] / "dev-crops.parquet")
    table = table[
        (table.birds > 0) & (table.label >= 0) & (table["sample"] == "balanced")
    ]
    table = table.sample(frac=1, random_state=5)[:3000].reset_index(drop=True)
    content = np.memmap(args.photos[0] / "crops.bin", np.uint8, "r")
    sizes = table["size"].astype(int)
    crops = [content[at : at + n].tobytes() for at, n in zip(table.offset, sizes)]
    table["offset"] = np.cumsum([0] + [len(crop) for crop in crops[:-1]])
    (args.out / "crops.bin").write_bytes(b"".join(crops))
    table.to_parquet(args.out / "crops.parquet")


def cutout(args, side=768, count=350) -> None:
    from crops import inside, seen, view_of, whole

    birds = pd.read_parquet(args.birds)
    birds = birds[(birds.kind == 0) & (birds.score > 0.5)].sample(
        frac=1, random_state=0
    )
    views, boxes = [], []
    for bird in birds.groupby("id").head(2).itertuples():
        photo = Image.open(args.photos[0] / f"{bird.id}.jpg").convert("RGB")
        width, height = photo.size
        exact = bird.x0 * width, bird.y0 * height, bird.x1 * width, bird.y1 * height
        box = whole(exact, width, height)
        if box is None or min(box[2] - box[0], box[3] - box[1]) < 48:
            continue
        view = view_of(box, width, height)
        views.append(seen(photo, view, side))
        boxes.append(np.float32(inside(exact, view)))
        if len(views) == count:
            break
    np.save(args.out / "views.npy", np.stack(views))
    np.save(args.out / "boxes.npy", np.stack(boxes))


def worse(photo: np.ndarray, rng) -> np.ndarray:
    """Blurred, compressed, noisy, or too bright or dark."""
    how = rng.integers(0, 4)
    if how == 0:
        return cv2.GaussianBlur(photo, (0, 0), float(rng.uniform(0.6, 4)))
    if how == 1:
        level = [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(5, 50))]
        return cv2.imdecode(cv2.imencode(".jpg", photo, level)[1], cv2.IMREAD_COLOR)
    if how == 2:
        noise = rng.normal(0, rng.uniform(4, 25), photo.shape)
        return (photo + noise).clip(0, 255).astype(np.uint8)
    return (255 * (photo / 255.0) ** rng.uniform(0.4, 2.5)).astype(np.uint8)


def quality(args, side=224) -> None:
    rng = np.random.default_rng(0)
    photos = []
    for path in sorted(p for folder in args.photos for p in folder.glob("*.jpg")):
        photo = cv2.imread(str(path), cv2.IMREAD_COLOR_RGB)
        photos.append(cv2.resize(photo, (side, side), interpolation=cv2.INTER_AREA))
    photos = rng.permutation(np.stack(photos))
    photos = [worse(p, rng) if k % 2 else p for k, p in enumerate(photos)]
    np.save(args.out / "photos.npy", np.stack(photos))


ROLES = {"detect": detect, "identify": identify, "cutout": cutout, "quality": quality}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("role", choices=ROLES)
    parser.add_argument("photos", type=Path, nargs="+")
    parser.add_argument("--birds", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ROLES[args.role](args)


if __name__ == "__main__":
    main()
