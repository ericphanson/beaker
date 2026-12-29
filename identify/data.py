"""Load batches of crops. The CPU only decodes the images, and the GPU does the rest."""

import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from pack import MARGIN, SIDE
from torch.utils.data import DataLoader, Dataset

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
# The margin that beaker adds on each side of the bird, as a fraction of the longer side of its box.
RUN_MARGIN = 0.125
RUN_SHARE = (1 + 2 * RUN_MARGIN) / (1 + 2 * MARGIN)


class Crops(Dataset):
    """A dataset whose items are decoded batches. `rows` contains an array of row numbers for each batch."""

    def __init__(self, path: Path, table: pd.DataFrame, rows: list[np.ndarray]):
        self.path, self.rows = path, rows
        self.offset = table.offset.to_numpy(np.int64)
        self.size = table["size"].to_numpy(np.int64)
        self.label = table.label.to_numpy(np.int64)
        self.bytes = None

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.bytes is None:
            cv2.setNumThreads(1)
            self.bytes = np.memmap(self.path, np.uint8, "r")
        rows = self.rows[k]
        photos = torch.empty((len(rows), SIDE, SIDE, 3), dtype=torch.uint8)
        for photo, start, size in zip(
            photos.numpy(), self.offset[rows], self.size[rows], strict=True
        ):
            photo[:] = cv2.imdecode(
                self.bytes[start : start + size], cv2.IMREAD_COLOR_RGB
            )
        return photos, torch.from_numpy(self.label[rows])


def read(folder: Path, name: str = "crops") -> pd.DataFrame:
    """Loads the table of a file from pack.py, without the photos in which no bird was detected."""
    table = pd.read_parquet(folder / f"{name}.parquet")
    return table[table.birds > 0].reset_index(drop=True)


def loader(
    path: Path, table: pd.DataFrame, rows: list[np.ndarray], workers: int
) -> DataLoader:
    return DataLoader(
        Crops(path, table, rows),
        batch_size=None,
        num_workers=workers,
        pin_memory=True,
        prefetch_factor=4,
    )


def epochs(count: int, batch: int, photos: int, seed: int) -> list[np.ndarray]:
    """Batches of row numbers for any number of epochs, shuffled again for each epoch."""
    dice = np.random.default_rng(seed)
    rounds = math.ceil(photos / count)
    order = np.concatenate([dice.permutation(count) for _ in range(rounds)])
    return np.split(order[: photos // batch * batch], photos // batch)


def normalise(photos: torch.Tensor) -> torch.Tensor:
    mean, std = (
        torch.tensor(v, device=photos.device).view(1, 3, 1, 1) for v in (MEAN, STD)
    )
    return (photos / 255 - mean) / std


def as_run(photos: torch.Tensor, side: int) -> torch.Tensor:
    """The input that beaker would use, which is the center of the stored crop."""
    photos = photos.permute(0, 3, 1, 2).float()
    edge = round(SIDE * (1 - RUN_SHARE) / 2)
    photos = photos[..., edge : SIDE - edge, edge : SIDE - edge]
    photos = F.interpolate(photos, (side, side), mode="bilinear", antialias=True)
    return normalise(photos.clamp(0, 255))


def augment(photos: torch.Tensor, side: int, smallest: float = 0.35) -> torch.Tensor:
    """Applies a random crop, rotation, flip, blur and color change to each photo."""
    n, device = len(photos), photos.device
    photos = photos.permute(0, 3, 1, 2).float()

    def dice(low: float, high: float) -> torch.Tensor:
        return torch.empty(n, device=device).uniform_(low, high)

    share = dice(smallest, 1.0).sqrt()
    stretch = dice(-math.log(4 / 3), math.log(4 / 3)).mul(0.5).exp()
    wide, high = (share * stretch).clamp(max=1), (share / stretch).clamp(max=1)
    flip = (dice(0, 1) < 0.5).float() * 2 - 1
    turn = dice(-0.26, 0.26) * (dice(0, 1) < 0.5)
    cos, sin = turn.cos(), turn.sin()
    x, y = dice(-1, 1) * (1 - wide), dice(-1, 1) * (1 - high)
    frame = torch.stack(
        [
            torch.stack([flip * wide * cos, -high * sin, x], -1),
            torch.stack([flip * wide * sin, high * cos, y], -1),
        ],
        1,
    )
    # Blur the photos before they are scaled down by `scale`, to avoid aliasing. Blur 25% of them more, as augmentation.
    scale = share * SIDE / side
    sigma = 0.35 * scale + dice(0, 1.6) * (dice(0, 1) < 0.25)
    steps = torch.arange(-4, 5, device=device)
    kernel = torch.softmax(-(steps**2) / (2 * sigma[:, None] ** 2), -1)
    planes = photos.reshape(1, n * 3, SIDE, SIDE)
    kernel = kernel.repeat_interleave(3, 0)[:, None]
    planes = F.conv2d(planes, kernel[..., None, :], padding=(0, 4), groups=n * 3)
    planes = F.conv2d(planes, kernel[..., None], padding=(4, 0), groups=n * 3)
    photos = planes.view(n, 3, SIDE, SIDE)
    grid = F.affine_grid(frame, (n, 3, side, side), align_corners=False)
    photos = F.grid_sample(photos, grid, padding_mode="border", align_corners=False)

    bright, contrast, colour = (
        dice(-0.35, 0.35).exp().view(n, 1, 1, 1) for _ in range(3)
    )
    middle = photos.mean((1, 2, 3), keepdim=True)
    photos = ((photos - middle) * contrast + middle) * bright
    grey = photos.mean(1, keepdim=True)
    photos = (photos - grey) * colour + grey
    # Change the color temperature, by multiplying the red and blue channels with random factors.
    gains = torch.stack([dice(-0.1, 0.1), dice(0, 0), dice(-0.1, 0.1)], 1).exp()
    return normalise((photos * gains[..., None, None]).clamp(0, 255))
