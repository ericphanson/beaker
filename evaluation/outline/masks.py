# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "onnx", "onnxruntime", "opencv-python-headless", "pillow"]
# ///
"""BiRefNet's masks of given birds, as `beaker cutout` makes them, but kept at the size of the model's output.

    uv run --with-requirements masks.py python -I masks.py MODEL LIST FOLDER [--threads 3]
    uv run --with-requirements masks.py python -I masks.py MODEL LIST FOLDER --check MASKS

LIST has a line of JSON for each bird: id, photo (a path) and box (x1, y1, x2, y2 in the upright photo). FOLDER gets
<id>.npz with `opacity`, 768 x 768 bytes, and `view`, the part of the photo that it covers: x, y, width, height. What is there is
not made again. `--check` compares with the files that `beaker cutout --mask` saved in MASKS as <id>_mask.png.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime
from PIL import Image, ImageOps

# As in cutout.rs
MARGIN = 0.25
AT_EDGE = 0.01
Image.MAX_IMAGE_PIXELS = None


def pixels(box, width: int, height: int) -> tuple[int, int, int, int]:
    """`BBox::pixels`: x, y, width, height"""
    x0, y0 = max(int(np.floor(box[0])), 0), max(int(np.floor(box[1])), 0)
    x1, y1 = min(int(np.ceil(box[2])), width), min(int(np.ceil(box[3])), height)
    return x0, y0, x1 - x0, y1 - y0


def up_to_the_edge(region, width: int, height: int):
    x, y, w, h = region
    room = int(AT_EDGE * max(w, h))

    def side(start, length, last):
        end = start + length
        start = 0 if start <= room else start
        return start, (last if end + room >= last else end) - start

    (x, w), (y, h) = side(x, w, width), side(y, h, height)
    return x, y, w, h


def numbers(model, key, default):
    found = {p.key: p.value for p in model.metadata_props}.get(key)
    return np.array(
        [float(v) for v in found.split(",")] if found else default, np.float32
    )


class Cutter:
    def __init__(self, path: Path, threads: int):
        model = onnx.load(path)
        self.mean = numbers(model, "beaker.mean", [0.5] * 3)
        self.sd = numbers(model, "beaker.sd", [1.0] * 3)
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = onnxruntime.InferenceSession(
            str(path), options, ["CPUExecutionProvider"]
        )
        self.input = self.session.get_inputs()[0]
        self.side = (
            self.input.shape[-1] if isinstance(self.input.shape[-1], int) else 768
        )

    def __call__(self, photo: Image.Image, box) -> tuple[np.ndarray, tuple]:
        width, height = photo.size
        region = pixels(box, width, height)
        x, y, w, h = region
        room = MARGIN * max(w, h)
        view = pixels((x - room, y - room, x + w + room, y + h + room), width, height)
        x, y, w, h = view
        size = self.side, self.side
        small = photo.resize(size, Image.BILINEAR, box=(x, y, x + w, y + h))
        data = (np.asarray(small, np.float32) / 255 - self.mean) / self.sd
        out = self.session.run(None, {self.input.name: data.transpose(2, 0, 1)[None]})[
            0
        ]
        opacity = out.reshape(out.shape[-2:]).clip(0, 1)
        # Nothing outside the bird's box
        rx, ry, rw, rh = up_to_the_edge(region, width, height)
        across = x + (np.arange(opacity.shape[1]) + 0.5) / opacity.shape[1] * w
        down = y + (np.arange(opacity.shape[0]) + 0.5) / opacity.shape[0] * h
        opacity[:, (across < rx) | (across > rx + rw)] = 0
        opacity[(down < ry) | (down > ry + rh)] = 0
        return np.rint(opacity * 255).astype(np.uint8), view


def upright(path: str) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("model", "list", "folder"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--check", type=Path)
    options = parser.parse_args()
    birds = [json.loads(line) for line in options.list.open()]
    if options.check:
        return check(options, birds)
    options.folder.mkdir(parents=True, exist_ok=True)
    cutter, seconds = Cutter(options.model, options.threads), []
    for bird in birds:
        to = options.folder / f"{bird['id']}.npz"
        if to.exists():
            continue
        photo = upright(bird["photo"])
        start, busy = time.perf_counter(), time.process_time()
        opacity, view = cutter(photo, bird["box"])
        seconds.append((time.perf_counter() - start, time.process_time() - busy))
        part = to.with_suffix(".part.npz")
        np.savez_compressed(part, opacity=opacity, view=view)
        part.rename(to)
        if len(seconds) % 50 == 0:
            print(len(seconds), "made", flush=True)
    if seconds:
        wall, busy = np.median(seconds, 0)
        print(
            f"{len(seconds)} masks, median seconds {wall:.2f}, of the processor {busy:.2f}"
        )


def check(options, birds):
    same = []
    for bird in birds:
        theirs = options.check / f"{bird['id']}_mask.png"
        if not theirs.exists():
            continue
        theirs = np.asarray(Image.open(theirs).convert("L")) >= 128
        made = np.load(options.folder / f"{bird['id']}.npz")
        x, y, w, h = made["view"]
        ours = np.zeros(theirs.shape, bool)
        large = cv2.resize(
            made["opacity"], (int(w), int(h)), interpolation=cv2.INTER_LINEAR
        )
        ours[y : y + h, x : x + w] = large >= 128
        same.append((ours & theirs).sum() / max((ours | theirs).sum(), 1))
    print(
        f"{len(same)} masks, overlap with the program's: least {min(same):.4f}, median {np.median(same):.4f}"
    )


if __name__ == "__main__":
    main()
