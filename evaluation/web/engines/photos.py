#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["numpy==2.5.2", "onnxruntime==1.32.0", "pillow==12.2.0", "zstandard==0.25.0"]
# ///
"""Compares beaker's engine with ONNX Runtime on photos: photos.py RUNTIME MODELS PHOTO ...

RUNTIME is a directory that `just web-runtime` made, and MODELS the one with the ONNX files that it has converted. The detector sees the
whole photo, and the other models a crop of each bird that it finds. The last column is how much ONNX Runtime differs from itself without
optimizations.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime
from PIL import Image

runtime, models, *photos = sys.argv[1:]
converted = json.loads(Path(runtime, "models.json").read_text())
RUN = Path(__file__).resolve().parents[3] / "beaker-engine" / "run.mjs"
NAMES = ["orientation", "species", "cutout", "quality"]
# Without add-ons, which cannot run alone
models = {
    name: path
    for path in Path(models).glob("*/*.onnx")
    for name in NAMES
    if name in path.stem
}
UNKNOWN = (
    -9999
)  # what the page writes for a place that is not known (beaker/src/session_web.rs)
MEAN, SD = np.float32([0.485, 0.456, 0.406]), np.float32([0.229, 0.224, 0.225])


def pixels(image, size, mean=MEAN, sd=SD):
    image = image.resize((size, size), Image.Resampling.BILINEAR)
    return ((np.asarray(image, np.float32) / 255 - mean) / sd).transpose(2, 0, 1)[None]


def run(name, inputs):
    """The outputs of the engine, of ONNX Runtime, and of ONNX Runtime without optimizations, for each list of inputs"""
    results = []
    for level in ("ORT_ENABLE_ALL", "ORT_DISABLE_ALL"):
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 2
        options.graph_optimization_level = getattr(
            onnxruntime.GraphOptimizationLevel, level
        )
        session = onnxruntime.InferenceSession(
            str(models[name]), options, providers=["CPUExecutionProvider"]
        )
        names = [entry.name for entry in session.get_inputs()]
        results.append(
            [session.run(None, dict(zip(names, values))) for values in inputs]
        )
    with tempfile.TemporaryDirectory() as folder:
        given, answer = Path(folder, "input"), Path(folder, "output")
        given.write_bytes(
            b"".join(
                np.float32(value).tobytes() for values in inputs for value in values
            )
        )
        own = converted[f"{models[name].parent.name}/{models[name].name}"]["file"]
        subprocess.run(
            ["node", RUN, Path(runtime, "one.wasm"), Path(runtime, own), given, answer],
            check=True,
        )
        numbers = np.fromfile(answer, np.float32)
    shapes = [value.shape for value in results[0][0]]
    ends = np.cumsum([np.prod(shape) for shape in shapes])[:-1]
    ours = [
        [part.reshape(shape) for part, shape in zip(np.split(row, ends), shapes)]
        for row in numbers.reshape(len(inputs), -1)
    ]
    return ours, *results


def match(outputs, others):
    """The rows in the order of the other outputs. Two of the 300 swap places if their chances are almost the same."""
    far = np.abs(others[1][0][:, None] - outputs[1][0][None]).max(2) + np.abs(
        others[0][0][:, None] - outputs[0][0][None]
    ).max(2)
    order = far.argmin(1)
    return [part[:, order] if part.shape[1] == len(order) else part for part in outputs]


def show(text, compare, others):
    ours, theirs, plain = others
    print(f"{text:64} {compare(ours, theirs):>12.6g} {compare(plain, theirs):>12.6g}")


def largest(get):
    return lambda a, b: max(float(np.abs(get(x) - get(y)).max()) for x, y in zip(a, b))


def count(get):
    return lambda a, b: sum(int((get(x) != get(y)).sum()) for x, y in zip(a, b))


images = [Image.open(photo).convert("RGB") for photo in photos]
ours, theirs, plain = run("orientation", [[pixels(image, 640)] for image in images])
found = (
    [match(a, b) for a, b in zip(ours, theirs)],
    theirs,
    [match(a, b) for a, b in zip(plain, theirs)],
)


def chances(outputs):
    return 1 / (1 + np.exp(-outputs[1][0]))


def boxes(outputs):
    return outputs[0][0] * (chances(outputs).max(1) > 0.3)[:, None]


print(f"{'':64} {'engine':>12} {'plain':>12}")
print(
    f"{len(images)} photos with {sum(int((chances(o) > 0.3).sum()) for o in theirs)} birds and parts above 0.3"
)
show("  boxes: largest difference of a chance", largest(chances), found)
for limit in (0.3, 0.7):
    show(
        f"  boxes above {limit} for one but not for the other",
        count(lambda o, limit=limit: chances(o) > limit),
        found,
    )
if not count(lambda o: chances(o) > 0.3)(found[0], theirs):
    show("  corners: largest difference, as a part of the photo", largest(boxes), found)

crops, places, whole = [], [], []
for image, outputs in zip(images, theirs):
    for box in outputs[0][0][chances(outputs)[:, 0] > 0.7]:
        x, y, w, h = box * np.float32([*image.size, *image.size])
        side = 1.25 * max(w, h)
        crops.append(
            image.crop(
                [
                    round(v)
                    for v in (x - side / 2, y - side / 2, x + side / 2, y + side / 2)
                ]
            )
        )
        places.append(np.float32([[UNKNOWN] * 3 if len(crops) % 2 else [40, -74, 150]]))
        whole.append(
            np.float32(
                [
                    [
                        0.5 - w / side / 2,
                        0.5 - h / side / 2,
                        0.5 + w / side / 2,
                        0.5 + h / side / 2,
                    ]
                ]
            )
        )
print(f"{len(crops)} birds")
named = run(
    "species", [[pixels(crop, 280), place] for crop, place in zip(crops, places)]
)
show("  names: other species", count(lambda o: np.argmax(o[0])), named)
show("  names: largest difference of a chance", largest(lambda o: o[0]), named)
cut = run("cutout", [[pixels(crop, 768, 0, 1), box] for crop, box in zip(crops, whole)])


def bytes_of(o):
    return np.round(o[0] * 255).astype(int)


show("  cutouts: largest difference of a pixel, of 255", largest(bytes_of), cut)
show(
    "  cutouts: pixels in a million that differ",
    lambda a, b: count(bytes_of)(a, b) / len(a) / 768**2 * 1e6,
    cut,
)
judged = run("quality", [[pixels(crop, 224, 0, 1)] for crop in crops])
show("  quality: largest difference, of 100", largest(lambda o: o[0]), judged)
