"""What the detector already computes about each bird and its surroundings, for the pose and habitat heads.

    python -I features.py --model bird-orientation-detector-v2.0.0.onnx --photos DIR --out features.npz

Runs the released ONNX file with a few of its inner tensors as extra outputs, so that the heads learn from
exactly the numbers they get in beaker. For each photo it stores

- the outputs of the decoder's layers for every bird (`q0` to `q3`, and `q` after the last normalization),
- averages of the backbone's patches (`b3`, `b6`, `b9`, `b12`, by layer) and of the map between backbone and
  decoder (`map`), over regions around the bird and over the scene.

A region is a weight for each of the 36 x 36 patches: the share of the patch that it covers. So a bird smaller
than a patch still has one, and the averages are matrix products that fit into the network's graph.
"""

import argparse
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
from PIL import Image, ImageOps

SIDE, GRID = 576, 36
SUFFIXES = (".jpg", ".jpeg", ".png")
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

BACKBONE = "/backbone/backbone.0/encoder/encoder"
QUERIES = {
    **{
        f"q{k}": f"/transformer/decoder/layers.{k}/norm3/LayerNormalization_output_0"
        for k in range(4)
    },
    "q": "/transformer/decoder/norm/LayerNormalization_output_0",
}
MAPS = {
    "b3": f"{BACKBONE}/Reshape_2_output_0",
    "b6": f"{BACKBONE}/Reshape_5_output_0",
    "b9": f"{BACKBONE}/Reshape_8_output_0",
    "b12": f"{BACKBONE}/Reshape_11_output_0",
    "map": "/backbone/backbone.0/projector/stages.0/stages.0.1/Add_1_output_0",
}
WIDTHS = {name: 256 if name == "map" else 384 for name in MAPS}

BIRD_REGIONS = ("box", "ring", "below", "above", "beside")
SCENE_REGIONS = ("outside", "top", "middle", "bottom", "all")
# The ring reaches this far beyond the box, in lengths of its longer side.
MARGIN = 0.25
# What counts as outside the birds begins this far from their boxes, in the same unit.
CLEAR = 0.15
# A region that is empty falls back to this little of the one it was cut from.
REST = 1e-3
BIRD, LEAST = 0, 0.3


def with_taps(path: Path) -> onnx.ModelProto:
    """The model with the inner tensors as further outputs."""
    model = onnx.load(path)
    for name in (*QUERIES.values(), *MAPS.values()):
        model.graph.output.append(onnx.ValueInfoProto(name=name))
    return model


def session(model: onnx.ModelProto | Path, threads: int, providers=None):
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    source = str(model) if isinstance(model, (str, Path)) else model.SerializeToString()
    return onnxruntime.InferenceSession(
        source, options, providers=providers or ["CPUExecutionProvider"]
    )


def network_input(photo: Image.Image) -> np.ndarray:
    """The upright photo squashed as beaker does it: bilinear with antialiasing."""
    small = photo.convert("RGB").resize((SIDE, SIDE), Image.BILINEAR)
    small = np.asarray(small, np.float32) / 255
    return ((small - np.float32(MEAN)) / np.float32(STD)).transpose(2, 0, 1)[None]


def covered(boxes: np.ndarray) -> np.ndarray:
    """The share of each patch that a box covers: (boxes, rows, columns)."""
    edges = np.arange(GRID + 1) / GRID
    low, high = boxes[:, :2, None], boxes[:, 2:, None]
    share = np.minimum(high, edges[1:]) - np.maximum(low, edges[:-1])
    share = np.clip(share * GRID, 0, 1)
    return share[:, 1, :, None] * share[:, 0, None, :]


def grown(boxes: np.ndarray, margin: float) -> np.ndarray:
    """Boxes with a border, as wide on every side as `margin` of their longer side."""
    border = margin * (boxes[:, 2:] - boxes[:, :2]).max(1, keepdims=True)
    return np.concatenate([boxes[:, :2] - border, boxes[:, 2:] + border], 1)


def bird_regions(boxes: np.ndarray) -> dict[str, np.ndarray]:
    """Weights of the patches around each bird."""
    inside, window = covered(boxes), covered(grown(boxes, MARGIN))
    ring = np.clip(window - inside, 0, 1) + REST * inside
    # The parts of the ring under and over the box, as wide as the whole ring.
    wide = grown(boxes, MARGIN)
    below, above = wide.copy(), wide.copy()
    below[:, 1], above[:, 3] = boxes[:, 3], boxes[:, 1]
    below, above = covered(below), covered(above)
    beside = np.clip(ring - below - above, 0, 1)
    rest = REST * inside
    return {
        "box": inside,
        "ring": ring,
        "below": below + rest,
        "above": above + rest,
        "beside": beside + rest,
    }


def scene_regions(boxes: np.ndarray) -> dict[str, np.ndarray]:
    """Weights of the patches outside all birds, and of its thirds from top to bottom."""
    taken = np.zeros((GRID, GRID))
    if len(boxes):
        taken = covered(grown(boxes, CLEAR)).max(0)
    outside = 1 - taken + REST
    third = GRID // 3
    bands = {}
    for k, name in enumerate(("top", "middle", "bottom")):
        band = np.zeros_like(outside)
        band[k * third : (k + 1) * third] = outside[k * third : (k + 1) * third]
        bands[name] = band
    return {"outside": outside, **bands, "all": np.ones_like(outside)}


def average(weights: np.ndarray, values: np.ndarray) -> np.ndarray:
    """(regions, rows, columns) and (patches, width) to (regions, width)."""
    weights = weights.reshape(-1, GRID * GRID)
    # A box of no size at all: every patch.
    weights = weights + 1e-6
    return (weights @ values / weights.sum(1, keepdims=True)).astype(np.float32)


def corners(boxes: np.ndarray) -> np.ndarray:
    middle, half = boxes[:, :2], boxes[:, 2:] / 2
    return np.clip(np.concatenate([middle - half, middle + half], 1), 0, 1)


def distinct(boxes: np.ndarray, scores: np.ndarray, least: float, same: float = 0.5):
    """Beaker's rule: the most confident of the boxes that overlap by more than `same`, best first."""
    kept: list[int] = []
    for i in np.argsort(-scores, kind="stable"):
        if scores[i] < least:
            break
        low = np.maximum(boxes[i, :2], boxes[kept, :2])
        high = np.minimum(boxes[i, 2:], boxes[kept, 2:])
        both = np.clip(high - low, 0, None).prod(1)
        area = (boxes[:, 2:] - boxes[:, :2]).prod(1)
        if not (both / (area[i] + area[kept] - both + 1e-12) > same).any():
            kept.append(int(i))
    return np.array(kept, int)


def describe(outputs: dict[str, np.ndarray], most: int) -> dict[str, np.ndarray]:
    """The features of one look: rows are the birds; the scene has one row."""
    boxes = corners(outputs["boxes"][0].astype(np.float64))
    scores = 1 / (1 + np.exp(-outputs["logits"][0, :, BIRD].astype(np.float64)))
    kept = distinct(boxes, scores, LEAST)[:most]
    sure = boxes[scores >= 0.5]
    maps = {
        name: (values[0].transpose(1, 2, 0) if name == "map" else values[0]).reshape(
            GRID * GRID, -1
        )
        for name, values in ((name, outputs[name]) for name in MAPS)
    }
    found = {"boxes": boxes[kept].astype(np.float32), "scores": scores[kept]}
    found |= {name: outputs[name][0, kept] for name in QUERIES}
    for region, weights in bird_regions(boxes[kept]).items():
        for name, values in maps.items():
            found[f"{region}_{name}"] = average(weights, values)
    for region, weights in scene_regions(sure).items():
        for name, values in maps.items():
            found[f"{region}_{name}"] = average(weights[None], values)
    return found


def part_of(photo: Image.Image, bird: np.ndarray, key: str) -> Image.Image:
    """A random part of the photo, half to nine tenths as long, with the whole bird in it if that fits."""
    chance = np.random.default_rng(zlib.crc32(key.encode()))
    share = chance.uniform(0.5, 0.9)
    low, high = np.maximum(bird[2:] + 0.03 - share, 0), bird[:2] - 0.03
    middle = (bird[:2] + bird[2:]) / 2
    start = np.where(
        high > low, low + (high - low) * chance.uniform(size=2), middle - share / 2
    )
    left, top = np.clip(start, 0, 1 - share)
    w, h = photo.size
    return photo.crop(
        (int(left * w), int(top * h), int((left + share) * w), int((top + share) * h))
    )


def run(model, photos: list[Path], view: str, birds: dict, most: int, readers: int):
    """Yield (photo, its size, features)."""
    names = [o.name for o in model.get_outputs()]
    short = {v: k for k, v in (QUERIES | MAPS).items()}
    names = [short.get(name, name) for name in names]

    def read(path: Path):
        with Image.open(path) as photo:
            photo = ImageOps.exif_transpose(photo)
            if view == "part" and path.stem in birds:
                photo = part_of(photo, birds[path.stem], path.stem)
            pixels = network_input(photo)
        return pixels[..., ::-1].copy() if view == "mirror" else pixels, photo.size

    with ThreadPoolExecutor(readers) as pool:
        waiting = []
        rest = iter(photos)
        for path in rest:
            waiting.append((path, pool.submit(read, path)))
            if len(waiting) >= 4 * readers:
                yield finish(model, names, *waiting.pop(0), most)
        for pair in waiting:
            yield finish(model, names, *pair, most)


def finish(model, names, path, reading, most):
    pixels, size = reading.result()
    outputs = model.run(None, {model.get_inputs()[0].name: pixels})
    return path, size, describe(dict(zip(names, outputs, strict=True)), most)


def save(path: Path, rows: list, **more) -> None:
    """One table for the birds, with the photo's number, and one for the scenes."""
    names = [r[0].stem for r in rows]
    counts = [len(r[2]["scores"]) for r in rows]
    stored = {
        "photo": np.array(names),
        "size": np.array([r[1] for r in rows]),
        "bird_photo": np.repeat(np.arange(len(rows)), counts),
    }
    for key in rows[0][2]:
        values = np.concatenate([r[2][key] for r in rows])
        exact = key in ("boxes", "scores")
        stored[key] = values.astype(np.float32 if exact else np.float16)
    np.savez(path, **stored, **more)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--view", choices=("whole", "mirror", "part"), default="whole")
    parser.add_argument("--birds", type=Path, help="for --view part: the whole view's")
    parser.add_argument("--most", type=int, default=30, help="birds of a photo")
    parser.add_argument("--first", type=int, help="only this many photos")
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    photos = sorted(p for p in args.photos.rglob("*") if p.suffix in SUFFIXES)
    birds = {}
    if args.birds:
        known = np.load(args.birds)
        first = np.unique(known["bird_photo"], return_index=True)
        birds = dict(
            zip(known["photo"][first[0]], known["boxes"][first[1]], strict=True)
        )
    provider = "CUDAExecutionProvider" if args.cuda else "CPUExecutionProvider"
    model = session(with_taps(args.model), args.threads, [provider])
    rows, start = [], time.time()
    for row in run(
        model, photos[: args.first], args.view, birds, args.most, args.threads
    ):
        rows.append(row)
        if len(rows) % 200 == 0:
            speed = len(rows) / (time.time() - start)
            print(f"{len(rows)} of {len(photos)}, {speed:.1f} photos/s", flush=True)
    save(args.out, rows)
    print(f"{len(rows)} photos in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
