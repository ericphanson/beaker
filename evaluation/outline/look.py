# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "onnx", "onnxruntime", "opencv-python-headless", "pillow"]
# ///
"""What the detector sees in each cut-out: boxes, directions, the vectors behind them, a thumbnail, and how
sharp the bird is. PLAN.md says why each cut-out is looked at twice.

    uv run --with-requirements look.py python -I look.py MODEL FOLDER LIST OUT [--threads 3]
    uv run --with-requirements look.py python -I look.py MODEL FOLDER LIST OUT --check LINES
    uv run --with-requirements look.py python -I look.py MODEL FOLDER LIST OUT --photos

FOLDER holds MANIFEST.csv and the images of `user-pose-sequences/v1`, LIST names the images, one per line, OUT is
an .npz file. `--check` compares boxes and widths of edges with those of `beaker detect --json`, LINES, which
looked at the cut-outs themselves, the "close-up" here. With `--photos`, LIST names whole photos in FOLDER, and each
is looked at once.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sharpness/blur-score"))
import regions  # noqa: E402

cv2.setNumThreads(1)
VECTORS = "/transformer/decoder/norm/LayerNormalization_output_0"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
SD = np.array([0.229, 0.224, 0.225], np.float32)
# As in detector.rs
SIDE = 576
BIRD, HEAD = 0, 1
THRESHOLDS = 0.5, 0.42
SAME = 0.5
THUMBNAIL = 32


def open_model(path: Path, threads: int):
    """The released detector, with the vector behind each query as a fourth output"""
    model = onnx.load(path)
    model.graph.output.append(
        onnx.helper.make_tensor_value_info(VECTORS, onnx.TensorProto.FLOAT, None)
    )
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    # Waiting threads would only take time from other programs on a busy machine.
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return onnxruntime.InferenceSession(
        model.SerializeToString(), options, ["CPUExecutionProvider"]
    )


def iou(a, b) -> float:
    left, top = np.maximum(a[:2], b[:2])
    right, bottom = np.minimum(a[2:], b[2:])
    both = max(right - left, 0) * max(bottom - top, 0)
    area = [(c[2] - c[0]) * (c[3] - c[1]) for c in (a, b)]
    return both / (sum(area) - both)


def look(session, picture: Image.Image) -> tuple[list, list]:
    """Birds and heads: (confidence, box, angle, vector), the most certain first"""
    small = picture.resize((SIDE, SIDE), Image.BILINEAR)
    pixels = (np.asarray(small, np.float32) / 255 - MEAN) / SD
    names = [o.name for o in session.get_outputs()]
    out = dict(
        zip(names, session.run(names, {"photo": pixels.transpose(2, 0, 1)[None]}))
    )
    boxes, logits, directions = (out[k][0] for k in ("boxes", "logits", "directions"))
    width, height = picture.size
    centre, half = boxes[:, :2], boxes[:, 2:] / 2
    corners = np.concatenate([centre - half, centre + half], 1).clip(0, 1)
    corners *= [width, height, width, height]
    found = []
    for kind, sign in ((BIRD, -1), (HEAD, 1)):
        confidence = 1 / (1 + np.exp(-logits[:, kind]))
        kept = []
        for q in np.argsort(-confidence, kind="stable"):
            if confidence[q] < THRESHOLDS[kind]:
                break
            if all(iou(corners[q], other[1]) <= SAME for other in kept):
                x, y = sign * directions[q] * [width, height]
                angle = float(np.arctan2(y, x))
                kept.append(
                    (float(confidence[q]), corners[q], angle, out[VECTORS][0, q])
                )
        found.append(kept)
    return found[0], found[1]


def fits(head, bird) -> float:
    """`head_fits` in detector.rs"""
    (h, b), angle = (head[1], bird[1]), bird[2]
    centre = (h[:2] + h[2:]) / 2
    away = (centre - (b[:2] + b[2:]) / 2) / ((b[2:] - b[:2]) / 2)
    forward = np.clip(away @ [np.cos(angle), np.sin(angle)], -1, 1)
    inside = np.minimum(h[2:], b[2:]) - np.maximum(h[:2], b[:2])
    share = inside.clip(0).prod() / (h[2:] - h[:2]).prod()
    return float(share * (2 + forward) * head[0])


def attach(birds: list, heads: list) -> list:
    """Each bird with its head or None"""
    pairs = [
        (fits(h, b), i, j) for i, h in enumerate(heads) for j, b in enumerate(birds)
    ]
    given, taken = set(), {}
    for score, i, j in sorted(pairs, key=lambda p: -p[0]):
        if score > 0 and i not in given and j not in taken:
            given.add(i)
            taken[j] = heads[i]
    return [(bird, taken.get(j)) for j, bird in enumerate(birds)]


def edge(gray: np.ndarray, box) -> float:
    """Width of the edges in pixels, infinite if there are none"""
    x, y, width, height = regions.pixels_of(box, 1, gray.shape)
    found = (
        regions.edge_width(gray, (x, y, width, height))
        if min(width, height) > 0
        else None
    )
    return np.inf if found is None else float(found)


def judged(gray: np.ndarray, birds: list):
    """The bird that `cull` judges the photo by: heads first, then the narrowest edges"""
    rows = []
    for bird, head in birds:
        box = regions.middle(head[1]) if head else bird[1]
        rows.append((head is None, edge(gray, box), bird, head))
    return min(rows, key=lambda row: row[:2]) if rows else None


def framed(cut: Image.Image, row: dict) -> tuple[Image.Image, np.ndarray]:
    """The cut-out at its place in a photo that is empty otherwise, and where that place is"""
    pixels = np.asarray(cut)
    rim = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])
    size = int(row["photo_width"]), int(row["photo_height"])
    whole = Image.new("RGB", size, tuple(int(v) for v in rim.mean(0)))
    at = int(row["cut_x"]), int(row["cut_y"])
    whole.paste(cut, at)
    return whole, np.array(at + at, float)


def about(gray: np.ndarray, birds: list, prefix: str) -> dict:
    """All numbers of the judged bird, in pixels of the cut-out"""
    best = judged(gray, birds)
    out = {
        "birds": len(birds),
        "found": best is not None,
        "headless": True,
        "edge": np.inf,
    }
    out |= {"box": np.full(4, np.nan), "head": np.full(4, np.nan), "angle": np.nan}
    out |= {"head_angle": np.nan, "vector": np.full(256, np.nan, np.float32)}
    out |= {"head_vector": np.full(256, np.nan, np.float32)}
    out |= {"thumbnail": np.full((THUMBNAIL, THUMBNAIL), np.nan, np.float32)}
    if best:
        out["headless"], out["edge"], bird, head = best
        out |= {"box": bird[1], "angle": bird[2], "vector": bird[3]}
        if head:
            out |= {"head": head[1], "head_angle": head[2], "head_vector": head[3]}
        x, y, width, height = regions.pixels_of(bird[1], 1, gray.shape)
        inside = gray[y : y + height, x : x + width]
        side = THUMBNAIL, THUMBNAIL
        out["thumbnail"] = cv2.resize(inside, side, interpolation=cv2.INTER_AREA)
    return {f"{prefix}_{name}": value for name, value in out.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("model", "folder", "list", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--photos", action="store_true")
    options = parser.parse_args()
    if options.check:
        return check(options)
    rows = {}
    if not options.photos:
        with (options.folder / "MANIFEST.csv").open() as f:
            rows = {row["relative_path"]: row for row in csv.DictReader(f)}
    session = open_model(options.model, options.threads)
    found, seconds = [], []
    for name in options.list.read_text().split():
        cut = ImageOps.exif_transpose(Image.open(options.folder / name)).convert("RGB")
        gray = regions.grey(np.asarray(cut))
        whole, at = (cut, np.zeros(4)) if options.photos else framed(cut, rows[name])
        start = time.perf_counter()
        seen = look(session, whole)
        seconds.append(time.perf_counter() - start)
        moved = [[(c, box - at, *rest) for c, box, *rest in kind] for kind in seen]
        name = Path(name).stem if options.photos else rows[name]["uuid"]
        numbers = about(gray, attach(*moved), "whole")
        if not options.photos:
            numbers |= about(gray, attach(*look(session, cut)), "close")
        found.append({"uuid": name, "size": cut.size} | numbers)
    np.savez_compressed(
        options.out, **{key: np.array([row[key] for row in found]) for key in found[0]}
    )
    for look_ in ("whole",) if options.photos else ("whole", "close"):
        birds, heads = (
            sum(r[f"{look_}_{k}"] for r in found) for k in ("found", "headless")
        )
        print(
            f"{look_}: a bird in {birds} of {len(found)}, a head in {len(found) - heads}"
        )
    print(f"seconds per look: {np.median(seconds):.2f}")


def check(options):
    """How far this script is from the program"""
    here = np.load(options.out)
    where = {uuid: i for i, uuid in enumerate(here["uuid"])}
    boxes, edges, count, missed = [], [], 0, 0
    for line in options.check.open():
        row = json.loads(line)
        i = where[Path(row["photo"]).stem]
        judged_ = [b for b in row["birds"] if "sharpness" in b]
        count += 1
        if not judged_:
            missed += bool(here["close_found"][i])
            continue

        def width(bird):
            s = bird["sharpness"]
            return s["part"] != "head", s["pixels"] / s["resolved"] if s[
                "resolved"
            ] else np.inf

        best = min(judged_, key=width)
        box = np.array([best["bbox"][k] for k in ("x1", "y1", "x2", "y2")])
        boxes.append(iou(box, here["close_box"][i]) if here["close_found"][i] else 0)
        edges.append(here["close_edge"][i] / width(best)[1])
    print(f"{count} photos, {missed} birds here but not there")
    print(
        "overlap of the boxes, 1st percentile and median:",
        np.percentile(boxes, [1, 50]),
    )
    print("width of the edges, here / there, percentiles 1, 5, 50, 95, 99:")
    print(np.nanpercentile(edges, [1, 5, 50, 95, 99]))


if __name__ == "__main__":
    main()
