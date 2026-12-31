"""Run the frozen detector on the labeled birds, and store what the head for the joints gets to see.

    python features.py DIR --photos PHOTOS --detector detector.onnx --out FEATURES [--augmented 4]

For each bird and view, it samples four maps of the released ONNX file on a grid over the box that the detector found, and
keeps the final feature of its query. The maps have 832 channels, which are reduced to the 144 principal components of
the training birds and stored with 8 bits. The views are the whole photo, a close-up as `beaker detect --close-ups` makes
it, and for training birds the mirror images of both and random crops.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime
import pandas as pd
import torch
import torch.nn.functional as F
from screen import shared

# The output of the first stage with 160 x 160 cells, and those of the encoder with 80, 40 and 20.
MAPS = {"653": 16, "784": 56, "7aa": 56, "7d0": 16}
QUERIES = "c30"
SIDE, GRID, ROOM = 640, 24, 1.15  # the grid covers this many times the box
MARGIN = 0.125  # of close-ups, as in beaker
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


class Detector:
    """The released file, with its inner maps as additional outputs."""

    def __init__(self, path: Path, threads: int):
        model = onnx.load(path)
        for name in [*MAPS, QUERIES]:
            model.graph.output.append(onnx.ValueInfoProto(name=name))
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = onnxruntime.InferenceSession(
            model.SerializeToString(), options, providers=["CPUExecutionProvider"]
        )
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


def seen_through(photo: np.ndarray, matrix: np.ndarray, rng=None) -> np.ndarray:
    """The input of the network. What is outside of the photo is black or gray, as at random."""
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
        photo, moved, (SIDE, SIDE), flags=flags, borderMode=mode, borderValue=border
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
    if bird.split == "train" and augmented:
        found += [(f"{name} mirrored", mirrored(m), False) for name, m, _ in found]
        found += [
            (f"random {k}", random_view(box, rng), True) for k in range(augmented)
        ]
    return found


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dir", type=Path)
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--augmented", type=int, default=4)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--splits", nargs="+", default=["dev", "train"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    birds = pd.read_parquet(args.dir / "birds.parquet")
    detector = Detector(args.detector, args.threads)

    def photo_of(bird):
        return cv2.imread(str(args.photos / f"{bird.photo}.jpg"))[..., ::-1]

    def look(bird, matrix, rng):
        out = detector(seen_through(photo_of(bird), matrix, rng))
        width, height = bird.size
        x0, y0, x1, y1 = np.array(bird.box) * [width, height, width, height]
        corners = np.array([[x0, y0, 1], [x1, y0, 1], [x1, y1, 1], [x0, y1, 1]])
        corners = corners @ matrix.T / SIDE
        # The box around a turned box is larger than the bird, so its sides count, too.
        low, high = corners.min(0), corners.max(0)
        middles = (corners + np.roll(corners, 1, 0)) / 2
        low, high = (low + middles.min(0)) / 2, (high + middles.max(0)) / 2
        if matrix[0, 1] == 0:
            low, high = corners.min(0), corners.max(0)
        return out, matched(out, [*low, *high])

    basis_file = args.out / "basis.npz"
    if not basis_file.exists():
        few = birds[birds.split == "train"].iloc[::4].head(150)
        sums = {name: [0, 0, 0] for name in MAPS}
        for bird in few.itertuples():
            for _, matrix, _ in views(bird, 0, None):
                out, k = look(bird, matrix, None)
                if k is None:
                    continue
                for name, values in zip(MAPS, sampled(out, out["boxes"][0, k])):
                    x = values.flatten(1).double().numpy()
                    s = sums[name]
                    s[0], s[1], s[2] = (
                        s[0] + x.shape[1],
                        s[1] + x.sum(1),
                        s[2] + x @ x.T,
                    )
        basis = {}
        for name, count in MAPS.items():
            n, total, products = sums[name]
            mean = total / n
            power, vectors = np.linalg.eigh(products / n - np.outer(mean, mean))
            best = np.argsort(-power)[:count]
            print(name, f"{power[best].sum() / power.sum():.3f} of the variance")
            basis[f"{name} mean"] = mean.astype("f4")
            # Each component has the same spread as the first one, but at most ten times its own.
            spread = np.maximum(np.sqrt(power[best]), 0.1 * np.sqrt(power[best[0]]))
            basis[f"{name} rows"] = (vectors[:, best] / spread).T.astype("f4")
        np.savez(basis_file, **basis)
    basis = {k: torch.from_numpy(v) for k, v in np.load(basis_file).items()}

    for split in args.splits:
        few = birds[birds.split == split]
        rows, cells, queries, start = [], [], [], time.time()
        for n, bird in enumerate(few.itertuples()):
            rng = np.random.default_rng(int(bird.photo))
            for name, matrix, is_random in views(bird, args.augmented, rng):
                out, k = look(bird, matrix, rng if is_random else None)
                row = {
                    "bird": bird.name,
                    "view": name,
                    "matrix": matrix.ravel().tolist(),
                }
                rows.append({**row, "found": k is not None})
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
                direction, logits = out["directions"][0, k], out["logits"][0, k]
                rows[-1] |= {"box": box.tolist(), "direction": direction.tolist()}
                rows[-1] |= {"logits": logits.tolist(), "at": len(cells) - 1}
            if n % 50 == 49:
                print(
                    split,
                    n + 1,
                    f"{(time.time() - start) / (n + 1):.1f} s per bird",
                    flush=True,
                )
        np.save(args.out / f"{split}-cells.npy", np.stack(cells))
        np.save(args.out / f"{split}-queries.npy", np.stack(queries))
        (args.out / f"{split}.jsonl").write_text(
            "\n".join(map(json.dumps, rows)) + "\n"
        )
        print(split, len(rows), "views, not found:", sum(not r["found"] for r in rows))


if __name__ == "__main__":
    main()
