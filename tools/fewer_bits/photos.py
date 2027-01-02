"""The photos for collect.py, as each model gets them. Each function reads a directory that prepare.py has made."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[2] / "models/species/training"))
from finish import IMAGENET

SIDE = 640  # of the detector's input


def as_input(photos: np.ndarray, normalized: bool = False) -> torch.Tensor:
    mean, sd = np.float32(IMAGENET)
    values = photos.astype(np.float32) / 255
    values = (values - mean) / sd if normalized else values
    return torch.from_numpy(values.transpose(0, 3, 1, 2))


def detect(folder: Path):
    for name in pd.read_csv(folder / "list.csv").id:
        how = cv2.IMREAD_COLOR_RGB | cv2.IMREAD_IGNORE_ORIENTATION
        photo = cv2.imread(str(folder / f"{name}.jpg"), how)
        method = cv2.INTER_AREA if max(photo.shape) > SIDE else cv2.INTER_LINEAR
        small = cv2.resize(photo, (SIDE, SIDE), interpolation=method)
        yield {"photo": as_input(small[None], normalized=True)}


def identify(folder: Path, batch: int = 16):
    from data import as_run

    table = pd.read_parquet(folder / "crops.parquet")
    content = np.memmap(folder / "crops.bin", np.uint8, "r")
    places = table[["lat", "lon"]].astype(np.float32)
    places["day"] = pd.to_datetime(table.day).dt.day_of_year.astype(np.float32)
    places = places.to_numpy(np.float32)
    for k in range(0, len(table), batch):
        rows = table.iloc[k : k + batch]
        jpegs = [
            content[at : at + int(size)] for at, size in zip(rows.offset, rows["size"])
        ]
        crops = np.stack([cv2.imdecode(jpeg, cv2.IMREAD_COLOR_RGB) for jpeg in jpegs])
        photo = as_run(torch.from_numpy(crops), 280).float()
        place = torch.from_numpy(places[k : k + batch])
        yield {"photo": photo, "place": place}
        yield {"photo": photo, "place": torch.full_like(place, torch.nan)}


def cutout(folder: Path):
    views = np.load(folder / "views.npy", mmap_mode="r")
    boxes = np.load(folder / "boxes.npy")
    for k in range(len(views)):
        yield {
            "image": as_input(views[k : k + 1]),
            "box": torch.from_numpy(boxes[k : k + 1]),
        }


def quality(folder: Path):
    photos = np.load(folder / "photos.npy", mmap_mode="r")
    for k in range(len(photos)):
        yield {"input": as_input(photos[k : k + 1])}


ROLES = {"detect": detect, "identify": identify, "cutout": cutout, "quality": quality}
