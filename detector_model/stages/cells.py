"""Run the frozen detector on photos with known surfaces, and store its inner maps with the kinds of surfaces in each cell.

    python cells.py DIR --stuff STUFF --detector detector.onnx --out CELLS [--random 1]

DIR has photos.parquet and the photos of surfaces.py, and STUFF the pixel labels. Other photos need no pixel labels, but the
principal components from the training photos (basis.npz) in CELLS. The four maps of the detector are reduced to
principal components and stored with 8 bits. Each training photo has one view of the whole photo, half of them mirrored, and
random parts of it. Started again, it continues.
"""

import argparse
import multiprocessing
import sys
import time
from collections import namedtuple
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1] / "joints"))
from features import SIDE, Detector, mirrored, seen_through, whole
from surfaces import TABLE, UNKNOWN

# How many components we keep of each map: an early one of the backbone (80 x 80 cells), and those of the encoder with 80, 40
# and 20 cells. The first two are averaged to 40 x 40 cells.
MAPS = {"653": 16, "784": 48, "7aa": 64, "7d0": 64}
GRID, COARSE = 40, 20

Photo = namedtuple("Photo", ["photo", "split", "width", "height"])


def pooled(out: dict) -> dict[str, np.ndarray]:
    maps = {name: out[name][0] for name in MAPS}
    for name in ("653", "784"):
        channels = len(maps[name])
        maps[name] = maps[name].reshape(channels, GRID, 2, GRID, 2).mean((2, 4))
    return maps


def random_part(width: int, height: int, rng) -> np.ndarray:
    """The matrix from the photo to the input for a part of it, a little squashed and turned."""
    zoom = np.exp(rng.uniform(0, np.log(2.5)))
    scale = np.array([SIDE / width, SIDE / height]) * zoom
    scale = np.maximum(
        scale * np.exp(rng.uniform(-0.15, 0.15, 2)), [SIDE / width, SIDE / height]
    )
    turn = np.radians(rng.normal(0, 3))
    turned = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    linear = turned @ np.diag(scale)
    across, down = SIDE / scale
    middle = [
        rng.uniform(across / 2, max(across / 2, width - across / 2)),
        rng.uniform(down / 2, max(down / 2, height - down / 2)),
    ]
    matrix = np.hstack([linear, (SIDE / 2 - linear @ middle)[:, None]])
    return mirrored(matrix) if rng.random() < 0.5 else matrix


def kinds_seen(pixels: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """The fractions of sky, water, ground and rest in each cell, from 0 to 255. What is unknown is missing in the sum."""
    fine = 4 * GRID
    small = np.diag([fine / SIDE] * 2) @ matrix
    small[:, 2] += small[:, :2] @ [0.5, 0.5] - 0.5
    kinds = cv2.warpAffine(
        TABLE[pixels],
        small,
        (fine, fine),
        flags=cv2.INTER_NEAREST,
        borderValue=UNKNOWN,
    )
    cells = kinds.reshape(GRID, 4, GRID, 4)
    parts = [(cells == kind).mean((1, 3)) for kind in range(4)]
    return np.round(np.stack(parts) * 255).astype("u1")


class Worker:
    this = None

    def __init__(self, args):
        cv2.setNumThreads(1)
        self.args, self.detector = args, Detector(args.detector, 1)
        self.basis = None

    @staticmethod
    def start(args) -> None:
        Worker.this = Worker(args)


def look(matrix: np.ndarray, photo: np.ndarray, rng=None) -> dict[str, np.ndarray]:
    return pooled(Worker.this.detector(seen_through(photo, matrix, rng)))


def read(row) -> tuple[np.ndarray, np.ndarray]:
    """The photo and its pixel labels, which are 255 (unknown) for photos without them."""
    args = Worker.this.args
    photo = cv2.imread(str(args.dir / "photos" / f"{row.photo}.jpg"))[..., ::-1]
    path = args.stuff and args.stuff / f"{row.split}2017" / f"{row.photo}.png"
    if not path:
        return photo, np.full(photo.shape[:2], 255, "u1")
    pixels = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    assert photo.shape[:2] == pixels.shape, row
    return photo, pixels


def sums_of(row) -> dict:
    photo, _ = read(row)
    maps = look(whole(row.width, row.height), photo)
    flat = {k: v.reshape(len(v), -1).astype("f8") for k, v in maps.items()}
    return {k: (v.shape[1], v.sum(1), v @ v.T) for k, v in flat.items()}


def reduced(maps: dict[str, np.ndarray], basis: dict) -> tuple[np.ndarray, np.ndarray]:
    """The components with 8 bits, from -4 to 4 deviations: those with 40 x 40 cells, and those with 20 x 20."""
    parts = [
        np.einsum(
            "rc,cyx->ryx", basis[f"{k} rows"], v - basis[f"{k} mean"][:, None, None]
        )
        for k, v in maps.items()
    ]
    parts = [np.clip(np.round(part * 32), -128, 127).astype("i1") for part in parts]
    return np.concatenate(parts[:-1]), parts[-1]


def features_of(row) -> list[tuple]:
    worker = Worker.this
    if worker.basis is None:
        worker.basis = dict(np.load(worker.args.out / "basis.npz"))
    photo, pixels = read(row)
    matrix, views = whole(row.width, row.height), []
    if row.split == "train":
        rng = np.random.default_rng(int(row.photo))
        flip = rng.random() < 0.5
        views.append((mirrored(matrix) if flip else matrix, None))
        views += [
            (random_part(row.width, row.height, rng), rng)
            for _ in range(worker.args.random)
        ]
    else:
        views.append((matrix, None))
    return [
        (*reduced(look(m, photo, r), worker.basis), kinds_seen(pixels, m))
        for m, r in views
    ]


def components(rows: list, pool, out: Path) -> None:
    found, basis = pool.map(sums_of, rows), {}
    for name, count in MAPS.items():
        n, total, products = (
            sum(each[name][part] for each in found) for part in range(3)
        )
        mean = total / n
        power, vectors = np.linalg.eigh(products / n - np.outer(mean, mean))
        best = np.argsort(-power)[:count]
        print(
            name, f"{power[best].sum() / power.sum():.3f} of the variance", flush=True
        )
        # Each component has the same spread as the first one, but at most ten times its own.
        spread = np.maximum(np.sqrt(power[best]), 0.1 * np.sqrt(power[best[0]]))
        basis[f"{name} mean"] = mean.astype("f4")
        basis[f"{name} rows"] = (vectors[:, best] / spread).T.astype("f4")
    np.savez(out, **basis)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dir", type=Path)
    parser.add_argument("--stuff", type=Path)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--random", type=int, default=1)
    parser.add_argument("--splits", nargs="+", help="all if not given")
    parser.add_argument("--workers", type=int, default=2, help="with one thread each")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    table = pd.read_parquet(args.dir / "photos.parquet")
    if table.photo.dtype.kind == "i":
        table["photo"] = [f"{photo:012d}" for photo in table.photo]
    shapes = {
        "fine": (sum(list(MAPS.values())[:-1]), GRID, GRID),
        "coarse": (MAPS["7d0"], COARSE, COARSE),
        "kinds": (4, GRID, GRID),
    }
    with multiprocessing.get_context("spawn").Pool(
        args.workers, Worker.start, [args]
    ) as pool:
        for split in args.splits or sorted(table.split.unique()):
            # In a random order, so that the first ones are already a fair sample.
            part = table[table.split == split].sample(frac=1, random_state=2)
            rows = [
                Photo(*r) for r in part[list(Photo._fields)].itertuples(False, None)
            ]
            views = 1 + args.random if split == "train" else 1
            if split == "train" and not (args.out / "basis.npz").exists():
                components(rows[:300], pool, args.out / "basis.npz")
            part.reset_index(drop=True).to_parquet(args.out / f"{split}.parquet")
            counter = args.out / f"{split}.done"
            done = int(counter.read_text()) if counter.exists() else 0
            stored = {
                name: np.load(args.out / f"{split}-{name}.npy", "r+")
                if done
                else np.lib.format.open_memmap(
                    args.out / f"{split}-{name}.npy",
                    "w+",
                    "u1" if name == "kinds" else "i1",
                    (len(rows) * views, *shape),
                )
                for name, shape in shapes.items()
            }
            start = time.time()
            for n, found in enumerate(pool.imap(features_of, rows[done:]), done + 1):
                for view, values in enumerate(found):
                    for name, value in zip(shapes, values):
                        stored[name][(n - 1) * views + view] = value
                if n % 100 == 0 or n == len(rows):
                    for each in stored.values():
                        each.flush()
                    counter.write_text(str(n))
                    pace = (time.time() - start) / (n - done)
                    print(split, n, "of", len(rows), f"{pace:.2f} s each", flush=True)


if __name__ == "__main__":
    main()
