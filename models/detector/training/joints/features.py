"""Run the frozen detector on the labeled birds, and store what the head for the joints gets to see.

    python features.py DIR --photos PHOTOS --detector detector.onnx --out FEATURES [--augmented 4]

For each bird and view, it samples four maps of the released ONNX file on a grid over the box that the detector found, and
keeps the final feature of its query. The maps have 832 channels, which are reduced to 208 principal components of the
training birds and stored with 8 bits. The views are the whole photo, a close-up as `beaker detect --close-ups` makes
it, and for training birds the mirror images of both and random crops.
"""

import argparse
import json
import multiprocessing
import time
from collections import namedtuple
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime
import pandas as pd
import torch
import torch.nn.functional as F
from labels import shared

# An early map of the backbone with 80 x 80 cells, and those of the encoder with 80, 40 and 20.
MAPS = {"653": 24, "784": 80, "7aa": 80, "7d0": 24}
QUERIES = "c30"
SIDE, GRID, ROOM = 640, 32, 1.15  # the grid covers this many times the box
MARGIN = 0.125  # of close-ups, as in beaker
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])

Bird = namedtuple("Bird", ["name", "split", "photo", "box", "size"])


class Detector:
    """The released file, with its inner maps as additional outputs."""

    def __init__(self, path: Path, threads: int, device: str = "cpu"):
        model = onnx.load(path)
        for name in [*MAPS, QUERIES]:
            model.graph.output.append(onnx.ValueInfoProto(name=name))
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        provider = {"cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider"}
        if device == "cuda":
            onnxruntime.preload_dlls()
        self.session = onnxruntime.InferenceSession(
            model.SerializeToString(), options, providers=[provider[device]]
        )
        assert self.session.get_providers()[0] == provider[device]
        self.names = ["boxes", "logits", "directions", "pose", QUERIES, *MAPS]

    def __call__(self, seen: np.ndarray) -> dict:
        given = ((seen / 255 - MEAN) / STD).transpose(2, 0, 1)[None].astype("f4")
        return dict(zip(self.names, self.session.run(self.names, {"photo": given})))


def grid(box, room: float = ROOM, count: int = GRID) -> torch.Tensor:
    """The centers of the cells over a box (cx, cy, w, h), for grid_sample."""
    at = (torch.arange(count) + 0.5) / count - 0.5
    x, y = box[0] + at * box[2] * room, box[1] + at * box[3] * room
    return torch.stack(torch.meshgrid(x, y, indexing="xy"), -1)[None] * 2 - 1


def sampled(out: dict, box) -> list[torch.Tensor]:
    """Each map on the grid over the box, as (channels, GRID, GRID)."""
    at = grid(torch.tensor(box, dtype=torch.float32))
    return [
        F.grid_sample(torch.from_numpy(out[name]), at, align_corners=False)[0]
        for name in MAPS
    ]


def matched(out: dict, target) -> int | None:
    """The query of the bird in this box (x0, y0, x1, y1), as fractions of the view."""
    score = 1 / (1 + np.exp(-out["logits"][0, :, 0]))
    best = None
    for k in np.flatnonzero(score > 0.3):
        x, y, w, h = out["boxes"][0, k]
        iou = shared([x - w / 2, y - h / 2, x + w / 2, y + h / 2], target)
        if iou > 0.4 and (best is None or iou * score[k] > best[0]):
            best = iou * score[k], int(k)
    return best and best[1]


def whole(width: int, height: int) -> np.ndarray:
    """The matrix from pixels of the photo to the input of the network."""
    return np.array([[SIDE / width, 0, 0], [0, SIDE / height, 0]], float)


def close_up(box, width: int, height: int) -> np.ndarray:
    x0, y0, x1, y1 = box
    side = max(x1 - x0, y1 - y0) * (1 + 2 * MARGIN)
    across, down = min(side, width), min(side, height)
    x = np.clip((x0 + x1 - across) / 2, 0, width - across)
    y = np.clip((y0 + y1 - down) / 2, 0, height - down)
    a, b = SIDE / across, SIDE / down
    return np.array([[a, 0, -a * x], [0, b, -b * y]])


def mirrored(matrix: np.ndarray) -> np.ndarray:
    return np.array([[-1, 0, SIDE], [0, 1, 0]]) @ np.vstack([matrix, [0, 0, 1]])


def random_view(box, rng) -> np.ndarray:
    """The bird turned by up to 25 degrees, at a random place and size, sometimes mirrored, and a little squashed."""
    x0, y0, x1, y1 = box
    turn = np.radians(rng.uniform(-25, 25))
    size = SIDE * np.exp(rng.uniform(np.log(0.25), np.log(0.85)))
    scale = size / max(x1 - x0, y1 - y0) * np.exp(rng.uniform(-0.15, 0.15, 2) * [1, -1])
    turned = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    linear = np.diag(scale) @ turned
    slack = max(0, (SIDE - size) / 2)
    place = SIDE / 2 + rng.uniform(-slack, slack, 2)
    shift = place - linear @ [(x0 + x1) / 2, (y0 + y1) / 2]
    matrix = np.hstack([linear, shift[:, None]])
    return mirrored(matrix) if rng.random() < 0.5 else matrix


def seen_through(
    photo: np.ndarray, matrix: np.ndarray, rng=None, side: int = SIDE
) -> np.ndarray:
    """The input of a network. What is outside of the photo is black or gray, as at random."""
    zoom = np.sqrt(abs(np.linalg.det(matrix[:, :2])))
    if zoom < 0.9:  # smooth first, as a filter for a smaller picture does
        sigma = 0.4 * np.sqrt(1 / zoom**2 - 1)
        photo = cv2.GaussianBlur(photo, (0, 0), sigma)
    # Pixels have their centers at halves.
    moved = matrix.copy()
    moved[:, 2] += matrix[:, :2] @ [0.5, 0.5] - 0.5
    border = (0, 0, 0) if rng is None else [int(rng.integers(0, 200))] * 3
    flags, mode = cv2.INTER_LINEAR, cv2.BORDER_CONSTANT
    if rng is not None and rng.random() < 0.5:
        mode = cv2.BORDER_REFLECT_101
    seen = cv2.warpAffine(
        photo, moved, (side, side), flags=flags, borderMode=mode, borderValue=border
    )
    if rng is None:
        return seen
    seen = seen.astype("f4")
    gray = seen.mean(-1, keepdims=True)
    seen = gray + (seen - gray) * rng.uniform(0.6, 1.4)
    seen = (seen - 128) * rng.uniform(0.75, 1.25) + 128 + rng.uniform(-25, 25)
    return np.clip(seen * rng.uniform(0.93, 1.07, 3), 0, 255)


def views(bird, augmented: int, rng) -> list[tuple[str, np.ndarray, bool]]:
    width, height = bird.size
    box = np.array(bird.box) * [width, height, width, height]
    found = [
        ("whole", whole(width, height), False),
        ("close", close_up(box, width, height), False),
    ]
    if bird.split in ("train", "marked") and augmented:
        found += [(f"{name} mirrored", mirrored(m), False) for name, m, _ in found]
        found += [
            (f"random {k}", random_view(box, rng), True) for k in range(augmented)
        ]
    return found


class Worker:
    """One process with its own detector. It returns the features of all views of a bird."""

    this = None

    def __init__(self, args):
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        self.args, self.detector = args, Detector(args.detector, 1, args.device)

    @staticmethod
    def start(args) -> None:
        Worker.this = Worker(args)

    def look(self, bird, photo: np.ndarray, matrix: np.ndarray, rng):
        out = self.detector(seen_through(photo, matrix, rng))
        width, height = bird.size
        x0, y0, x1, y1 = np.array(bird.box) * [width, height, width, height]
        corners = np.array([[x0, y0, 1], [x1, y0, 1], [x1, y1, 1], [x0, y1, 1]])
        corners = corners @ matrix.T / SIDE
        low, high = corners.min(0), corners.max(0)
        if matrix[0, 1] != 0:
            # The box around a turned box is larger than the bird, so its sides count, too.
            middles = (corners + np.roll(corners, 1, 0)) / 2
            low, high = (low + middles.min(0)) / 2, (high + middles.max(0)) / 2
        return out, matched(out, [*low, *high])


def photo_of(bird, photos: Path) -> np.ndarray:
    return cv2.imread(str(photos / f"{bird.photo}.jpg"))[..., ::-1]


def sums_of(bird) -> list[list[tuple]]:
    """For the principal components: the number of cells, and the sums of their values and products, for each map."""
    worker, found = Worker.this, []
    photo = photo_of(bird, worker.args.photos)
    for _, matrix, _ in views(bird, 0, None):
        out, k = worker.look(bird, photo, matrix, None)
        if k is not None:
            maps = [v.flatten(1).double() for v in sampled(out, out["boxes"][0, k])]
            found.append(
                [(x.shape[1], x.sum(1).numpy(), (x @ x.T).numpy()) for x in maps]
            )
    return found


def features_of(bird) -> tuple[list[dict], list[np.ndarray], list[np.ndarray]]:
    """The rows of all views of a bird, and the cells and the queries of those in which the detector found it."""
    worker = Worker.this
    basis = {
        k: torch.from_numpy(v)
        for k, v in np.load(worker.args.out / "basis.npz").items()
    }
    photo, rng = (
        photo_of(bird, worker.args.photos),
        np.random.default_rng(int(bird.photo)),
    )
    rows, cells, queries = [], [], []
    for name, matrix, is_random in views(bird, worker.args.augmented, rng):
        out, k = worker.look(bird, photo, matrix, rng if is_random else None)
        row = {"bird": bird.name, "view": name, "matrix": matrix.ravel().tolist()}
        rows.append(row | {"found": k is not None})
        if k is None:
            continue
        box = out["boxes"][0, k]
        parts = [
            torch.einsum(
                "rc,cyx->ryx",
                basis[f"{key} rows"],
                values - basis[f"{key} mean"][:, None, None],
            )
            for key, values in zip(MAPS, sampled(out, box))
        ]
        # From -4 to 4 deviations with 8 bits
        packed = (torch.cat(parts) * 32).round().clamp(-128, 127)
        cells.append(packed.numpy().astype("i1"))
        queries.append(out[QUERIES][0, k].astype("f2"))
        rows[-1] |= {"box": box.tolist()}
        rows[-1] |= {
            name: out[name][0, k].tolist() for name in ("directions", "logits")
        }
    return rows, cells, queries


def components(birds: list, pool, out: Path) -> None:
    """Write the principal components of each map, over the boxes of some training birds."""
    few = [bird for bird in birds if bird.split == "train"][::4][:150]
    found = [each for part in pool.imap(sums_of, few) for each in part]
    basis = {}
    for m, (name, count) in enumerate(MAPS.items()):
        n, total, products = (sum(each[m][part] for each in found) for part in range(3))
        mean = total / n
        power, vectors = np.linalg.eigh(products / n - np.outer(mean, mean))
        best = np.argsort(-power)[:count]
        share = power[best].sum() / power.sum()
        print(name, f"{share:.3f} of the variance", flush=True)
        basis[f"{name} mean"] = mean.astype("f4")
        # Each component has the same spread as the first one, but at most ten times its own.
        spread = np.maximum(np.sqrt(power[best]), 0.1 * np.sqrt(power[best[0]]))
        basis[f"{name} rows"] = (vectors[:, best] / spread).T.astype("f4")
    np.savez(out, **basis)


def extract(args, split: str, birds: list, pool) -> None:
    """Store the features of all views. Started again, it continues after the last complete bird."""
    listed = args.out / f"{split}.jsonl"
    rows = [json.loads(line) for line in listed.open()] if listed.exists() else []
    done, at = {row["bird"] for row in rows}, sum(row["found"] for row in rows)
    most = sum(len(views(bird, args.augmented, np.random)) for bird in birds)

    def stored(name: str, shape: tuple, kind: str) -> np.memmap:
        path = args.out / f"{split}-{name}.npy"
        if path.exists() and done:
            return np.load(path, "r+")
        return np.lib.format.open_memmap(path, "w+", kind, (most, *shape))

    cells = stored("cells", (sum(MAPS.values()), GRID, GRID), "i1")
    queries = stored("queries", (256,), "f2")
    left, start = [bird for bird in birds if bird.name not in done], time.time()
    for n, (lines, its_cells, its_queries) in enumerate(
        pool.imap(features_of, left), 1
    ):
        places = iter(range(at, at + len(its_cells)))
        for each, query in zip(its_cells, its_queries):
            cells[at], queries[at], at = each, query, at + 1
        lines = [row | ({"at": next(places)} if row["found"] else {}) for row in lines]
        with listed.open("a") as file:
            file.write("".join(json.dumps(row) + "\n" for row in lines))
        rows += lines
        if n % 25 == 0:
            pace = (time.time() - start) / n
            print(split, len(done) + n, f"{pace:.2f} s per bird", flush=True)
    print(split, len(rows), "views, not found:", sum(not r["found"] for r in rows))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dir", type=Path)
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--augmented", type=int, default=12)
    parser.add_argument("--workers", type=int, default=3, help="with one thread each")
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("--splits", nargs="+", default=["dev", "train"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    birds = pd.read_parquet(args.dir / "birds.parquet")
    columns = ["name", "split", "photo", "box", "size"]
    rows = [Bird(*each) for each in birds[columns].itertuples(index=False, name=None)]
    with multiprocessing.get_context("spawn").Pool(
        args.workers, Worker.start, [args]
    ) as pool:
        if not (args.out / "basis.npz").exists():
            components(rows, pool, args.out / "basis.npz")
        for split in args.splits:
            extract(args, split, [b for b in rows if b.split == split], pool)


if __name__ == "__main__":
    main()
