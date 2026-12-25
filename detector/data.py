"""Photos and labels from a pack (see pack.py), augmented for training."""

import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

cv2.setNumThreads(0)

BIRD, HEAD, EYE, BEAK = range(4)
CLASSES = ("bird", "head", "eye", "beak")
ANY = -1  # as the class of an ignore region: every class

# How often each source is drawn. Sources differ 60-fold in size, and only CUB has human part labels.
WEIGHTS = {
    "cub": 0.18,
    "inat17": 0.36,
    "openimages": 0.14,
    "inat-flocks": 0.15,
    "coco-bird": 0.02,
    "coco-nobird": 0.07,
    "nonbirds": 0.08,
}


class Labels:
    """The objects and ignore regions of one photo, kept in step with it through crops and flips."""

    def __init__(self, boxes, classes, orient, ignore, ignore_classes):
        self.boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
        self.classes = np.asarray(classes, np.int64)
        self.orient = np.asarray(orient, np.float32)
        self.ignore = np.asarray(ignore, np.float32).reshape(-1, 4)
        self.ignore_classes = np.asarray(ignore_classes, np.int64)

    def map(self, scale, offset) -> "Labels":
        """Move every box: `new = old * scale + offset`, each an (x, y) pair.

        Angles follow the pixels: squeezing a wide photo into a square turns a bird towards the
        vertical. The network answers in its own square, and the caller undoes the squeeze.
        """
        orient = np.arctan2(
            np.sin(self.orient) * scale[1], np.cos(self.orient) * scale[0]
        )
        scale, offset = np.tile(scale, 2), np.tile(offset, 2)
        return Labels(
            self.boxes * scale + offset,
            self.classes,
            orient,
            self.ignore * scale + offset,
            self.ignore_classes,
        )

    def flip(self, width: float) -> "Labels":
        def mirrored(boxes):
            return np.stack(
                [width - boxes[:, 2], boxes[:, 1], width - boxes[:, 0], boxes[:, 3]], 1
            )

        return Labels(
            mirrored(self.boxes),
            self.classes,
            np.arctan2(np.sin(self.orient), -np.cos(self.orient)),
            mirrored(self.ignore),
            self.ignore_classes,
        )

    def clip(
        self, width: float, height: float, smallest: float, visible: float = 0.4
    ) -> "Labels":
        """Cut boxes at the edge. What is mostly outside, or too small to learn, is ignored instead."""
        limits = np.array([width, height] * 2, np.float32)
        cut = np.clip(self.boxes, 0, limits)
        size, full = cut[:, 2:] - cut[:, :2], self.boxes[:, 2:] - self.boxes[:, :2]
        part = size.prod(1) / np.maximum(full.prod(1), 1e-6)
        keep = (part >= visible) & (size.min(1, initial=np.inf) >= smallest)
        demoted = ~keep & (part > 0)
        # An angle needs the whole object: it runs from one end of it to the other.
        orient = np.where(part > 0.9, self.orient, np.nan)
        ignore = np.clip(np.concatenate([self.ignore, cut[demoted]]), 0, limits)
        ignore_classes = np.concatenate([self.ignore_classes, self.classes[demoted]])
        real = (ignore[:, 2:] - ignore[:, :2]).min(1, initial=np.inf) > 0
        return Labels(
            cut[keep],
            self.classes[keep],
            orient[keep],
            ignore[real],
            ignore_classes[real],
        )

    def __add__(self, other: "Labels") -> "Labels":
        names = ("boxes", "classes", "orient", "ignore", "ignore_classes")
        return Labels(
            *(np.concatenate([getattr(self, n), getattr(other, n)]) for n in names)
        )


def decode(
    jpeg: bytes, longest: int | None = None, shape: tuple[int, int] | None = None
) -> np.ndarray:
    """RGB pixels in stored order. A photo much larger than needed is decoded at half or quarter size."""
    flag = cv2.IMREAD_COLOR
    if longest and shape:
        for factor, reduced in (
            (4, cv2.IMREAD_REDUCED_COLOR_4),
            (2, cv2.IMREAD_REDUCED_COLOR_2),
        ):
            if max(shape) / factor >= longest:
                flag = reduced
                break
    pixels = cv2.imdecode(
        np.frombuffer(jpeg, np.uint8), flag | cv2.IMREAD_IGNORE_ORIENTATION
    )
    return cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)


class Pack:
    def __init__(self, path: Path, split: str | None = None):
        """`path` is the parquet file; the photos are in the .bin beside it."""
        table = pd.read_parquet(path)
        self.table = (
            table if split is None else table[table.split == split]
        ).reset_index(drop=True)
        name = path.name.split(".")[0].split("-")[
            0
        ]  # train-parts.parquet shares train.bin
        self.file = os.open(path.with_name(f"{name}.bin"), os.O_RDONLY)

    def __len__(self) -> int:
        return len(self.table)

    def jpeg(self, i: int) -> bytes:
        return os.pread(
            self.file, int(self.table["size"].iat[i]), int(self.table["offset"].iat[i])
        )

    def shape(self, i: int) -> tuple[int, int]:
        return int(self.table.height.iat[i]), int(self.table.width.iat[i])

    def labels(self, i: int) -> Labels:
        columns = ("boxes", "classes", "orient", "ignore", "ignore_classes")
        labels = Labels(*(self.table[name].iat[i] for name in columns))
        # A class that nobody labelled in this photo must not be taught as absent.
        unknown = [c for c in range(4) if not self.table.known.iat[i] >> c & 1]
        height, width = self.shape(i)
        everywhere = [[0, 0, width, height]] * len(unknown)
        return labels + Labels(np.zeros((0, 4)), [], [], everywhere, unknown)


def photometric(pixels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Exposure, colour and the faults of real photos: blur, noise, JPEG and lost resolution."""
    if rng.random() < 0.7:
        gain = rng.uniform(0.7, 1.35, 3) ** np.array([1, 0.3, 0.3])
        table = np.arange(256) / 255.0
        table = np.clip(
            ((table ** rng.uniform(0.7, 1.4)) - 0.5) * rng.uniform(0.7, 1.3) + 0.5, 0, 1
        )
        channels = [
            np.clip(table * gain[0] * g * 255, 0, 255) for g in (1, gain[1], gain[2])
        ]
        pixels = cv2.LUT(pixels, np.stack(channels, -1).astype(np.uint8)[None])
    if rng.random() < 0.4:
        grey = cv2.cvtColor(
            cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB
        )
        amount = 0.0 if rng.random() < 0.1 else rng.uniform(0.4, 1.5)
        pixels = cv2.addWeighted(pixels, amount, grey, 1 - amount, 0)
    if rng.random() < 0.12:
        if rng.random() < 0.5:
            pixels = cv2.GaussianBlur(pixels, (0, 0), rng.uniform(0.5, 2.5))
        else:  # motion
            n = int(rng.integers(3, 14))
            kernel = np.zeros((n, n), np.float32)
            angle = rng.uniform(0, np.pi)
            step = np.array([np.cos(angle), np.sin(angle)]) * n / 2
            ends = [
                tuple(int(v) for v in np.round(n / 2 - 0.5 + s * step)) for s in (-1, 1)
            ]
            cv2.line(kernel, *ends, 1.0, 1)
            pixels = cv2.filter2D(pixels, -1, kernel / max(kernel.sum(), 1))
    if rng.random() < 0.12:
        factor = rng.uniform(1.3, 3)
        height, width = pixels.shape[:2]
        small = cv2.resize(
            pixels,
            (int(width / factor), int(height / factor)),
            interpolation=cv2.INTER_AREA,
        )
        pixels = cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.1:
        noise = rng.normal(0, rng.uniform(3, 18), pixels.shape[:2]).astype(np.float32)
        pixels = np.clip(pixels + noise[..., None], 0, 255).astype(np.uint8)
    if rng.random() < 0.15:
        quality = [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 85))]
        pixels = cv2.imdecode(
            cv2.imencode(".jpg", pixels, quality)[1], cv2.IMREAD_COLOR
        )
    return pixels


def resize(
    pixels: np.ndarray, width: int, height: int, rng: np.random.Generator | None = None
) -> np.ndarray:
    shrinks = width < pixels.shape[1] or height < pixels.shape[0]
    method = cv2.INTER_AREA if shrinks else cv2.INTER_LINEAR
    if (
        rng is not None and rng.random() < 0.2
    ):  # the app and other users will not resample as we do
        method = int(rng.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_AREA]))
    return cv2.resize(pixels, (width, height), interpolation=method)


class TrainSet(Dataset):
    """Items are (index, size): the sampler picks one square size for a whole batch."""

    def __init__(self, pack: Pack, mosaic: float = 0.15, seed: int = 0):
        self.pack, self.mosaic, self.seed = pack, mosaic, seed
        birds = pack.table[[bool((c == BIRD).any()) for c in pack.table.classes]]
        self.with_birds = birds.index.to_numpy()

    def __len__(self) -> int:
        return len(self.pack)

    def crop(
        self, i: int, size: int, rng: np.random.Generator, zoom: float
    ) -> tuple[np.ndarray, Labels]:
        """The photo, or with probability `zoom` a part of it, squeezed into a square."""
        height, width = self.pack.shape(i)
        labels = self.pack.labels(i)
        left, top, right, bottom = 0.0, 0.0, float(width), float(height)
        if rng.random() < zoom:
            # Side lengths between a quarter of the photo and all of it, somewhat log-uniform.
            side = np.exp(rng.uniform(np.log(0.25), 0))
            stretch = np.exp(rng.uniform(-0.35, 0.35))
            w, h = min(1.0, side * stretch) * width, min(1.0, side / stretch) * height
            birds = labels.boxes[labels.classes == BIRD]
            if len(birds) and rng.random() < 0.85:  # keep a bird in the picture
                bird = birds[rng.integers(len(birds))]
                cx, cy = (bird[:2] + bird[2:]) / 2 + rng.uniform(-0.4, 0.4, 2) * (w, h)
                left, top = np.clip(
                    [cx - w / 2, cy - h / 2], 0, [width - w, height - h]
                )
            else:
                left, top = rng.uniform(0, 1, 2) * (width - w, height - h)
            right, bottom = left + w, top + h
        needed = int(size * max(width / (right - left), height / (bottom - top)))
        pixels = decode(self.pack.jpeg(i), needed, (height, width))
        ratio = np.array([pixels.shape[1] / width, pixels.shape[0] / height])
        x0, y0, x1, y1 = np.round(
            np.array([left, top, right, bottom]) * np.tile(ratio, 2)
        ).astype(int)
        x1, y1 = max(x1, x0 + 8), max(y1, y0 + 8)
        pixels = resize(pixels[y0:y1, x0:x1], size, size, rng)
        scale = size / np.array([x1 - x0, y1 - y0])
        return pixels, labels.map(ratio * scale, -np.array([x0, y0]) * scale)

    def __getitem__(self, item: tuple[int, int, int]):
        i, size, draw = item
        rng = np.random.default_rng((self.seed, i, draw))
        if rng.random() < self.mosaic:
            # Four photos in one: many birds at once, small, against different backgrounds.
            canvas = np.empty((size, size, 3), np.uint8)
            middle = np.round(rng.uniform(0.3, 0.7, 2) * size).astype(int)
            labels = Labels([], [], [], [], [])
            others = rng.choice(self.with_birds, 3)
            corners = [(0, 0), (middle[0], 0), (0, middle[1]), tuple(middle)]
            ends = [tuple(middle), (size, middle[1]), (middle[0], size), (size, size)]
            for j, (x0, y0), (x1, y1) in zip([i, *others], corners, ends, strict=True):
                side = max(x1 - x0, y1 - y0)
                tile, found = self.crop(int(j), side, rng, zoom=0.7)
                canvas[y0:y1, x0:x1] = resize(tile, x1 - x0, y1 - y0)
                squeeze = np.array([x1 - x0, y1 - y0]) / side
                found = found.map(squeeze, (0, 0)).clip(x1 - x0, y1 - y0, smallest=3)
                labels = labels + found.map((1, 1), (x0, y0))
            pixels = canvas
        else:
            pixels, labels = self.crop(i, size, rng, zoom=0.5)
        if rng.random() < 0.5:
            pixels, labels = pixels[:, ::-1], labels.flip(size)
        labels = labels.clip(size, size, smallest=3)
        return photometric(np.ascontiguousarray(pixels), rng), labels


def collate(batch):
    """Stacks the photos and joins their labels; `photo` and `ignore_photo` say whose they are."""
    photos = torch.from_numpy(np.stack([pixels for pixels, _ in batch])).permute(
        0, 3, 1, 2
    )
    size = photos.shape[-1]
    labels = [labels for _, labels in batch]

    def join(name: str) -> torch.Tensor:
        return torch.from_numpy(np.concatenate([getattr(one, name) for one in labels]))

    def owners(counts: list[int]) -> torch.Tensor:
        return torch.from_numpy(np.repeat(np.arange(len(batch)), counts))

    boxes, orient = join("boxes") / size, join("orient")
    counts = [len(one.classes) for one in labels]
    return photos, {
        "boxes": torch.cat(
            [(boxes[:, :2] + boxes[:, 2:]) / 2, boxes[:, 2:] - boxes[:, :2]], 1
        ),
        "labels": join("classes"),
        "orient": torch.nan_to_num(orient),
        "has_orient": torch.isfinite(orient),
        "photo": owners(counts),
        "ignore": join("ignore") / size,
        "ignore_classes": join("ignore_classes"),
        "ignore_photo": owners([len(one.ignore) for one in labels]),
        "counts": np.array(counts),
    }


class BalancedBatches(Sampler):
    """Batches of (photo, size, draw), with sources mixed by weight and one size per batch.

    A batch has `batch` photos of 576 px, or as many of another size as have the same number of
    pixels, so that every step fills the GPU. A resumed run goes on after the `start` photos it has
    seen.
    """

    def __init__(
        self,
        table: pd.DataFrame,
        batch: int,
        sizes: list[int],
        photos: int,
        start: int = 0,
        seed: int = 0,
    ):
        self.counts = {size: round(batch * (576 / size) ** 2) for size in sizes}
        self.photos, self.start, self.seed = photos, start, seed
        weights = {
            name: w for name, w in WEIGHTS.items() if (table.source == name).any()
        }
        self.names = list(weights)
        self.chance = np.array(list(weights.values())) / sum(weights.values())
        self.rows = {name: np.flatnonzero(table.source == name) for name in self.names}

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        order = {name: rng.permutation(rows) for name, rows in self.rows.items()}
        used = dict.fromkeys(self.names, 0)
        done = 0
        while done < self.photos:
            size = int(rng.choice(list(self.counts)))
            batch = []
            for name in rng.choice(self.names, self.counts[size], p=self.chance):
                rows = order[name]
                batch.append(
                    (int(rows[used[name] % len(rows)]), size, used[name] // len(rows))
                )
                used[name] += 1
            if done >= self.start:
                yield batch
            done += len(batch)
