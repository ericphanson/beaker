"""Writes the inputs of a model for compare.mjs and run.mjs: python inputs.py MODEL.onnx OUTPUT [PHOTO]"""

import hashlib
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
from PIL import Image

MEAN, SD = np.array(
    [[[[0.485]], [[0.456]], [[0.406]]], [[[0.229]], [[0.224]], [[0.225]]]]
)


def base_of(source):
    """The model to which an add-on belongs, from the directory of another release. See tools/add_on.py."""
    facts = {p.key.split(".")[-1]: p.value for p in onnx.load(source).metadata_props}
    if "base" not in facts:
        return None
    base = next(Path(source).resolve().parents[1].glob(f"*/{facts['base']}.onnx"))
    if hashlib.md5(base.read_bytes()).hexdigest() != facts["base_md5"]:
        sys.exit(f"{source} was made for another {base.name}: run tools/add_on.py")
    return base


def load(source):
    """An ONNX model for one bird at a time: `birds`, a dimension of the species model without a number, becomes 1."""
    files = [file for file in (base_of(source), source) if file]
    # If a Protocol Buffers message has a field twice, readers add the lists of the second one to those of the first. An ONNX file is such a
    # message, so the two files in a row are a model with the steps, weights and outputs of both.
    model = onnx.load_from_string(b"".join(Path(f).read_bytes() for f in files))
    # Of an add-on, only its own outputs count
    for _ in range(len(model.graph.output) - len(onnx.load(source).graph.output)):
        del model.graph.output[0]
    for entry in model.graph.input:
        for dimension in entry.type.tensor_type.shape.dim:
            dimension.dim_value = dimension.dim_value or 1
    return model


def session_for(source):
    return onnxruntime.InferenceSession(
        load(source).SerializeToString(), providers=["CPUExecutionProvider"]
    )


def inputs_for(session, photo=None):
    """One array for each input of the model: made up, or the middle of a photo with a place, or with the boxes of birds."""
    entries = session.get_inputs()
    if not photo:
        return [
            np.sin(np.arange(np.prod(e.shape), dtype=np.float32) * 0.37).reshape(
                e.shape
            )
            for e in entries
        ]
    image = Image.open(photo).convert("RGB")
    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    image = image.crop((left, top, left + side, top + side)).resize(
        entries[0].shape[2:]
    )
    values = np.asarray(image, dtype=np.float32).transpose(2, 0, 1)[None] / 255
    names = [e.name for e in entries]
    if names[0] == "photo":  # The other models expect numbers from 0 to 1
        values = (values - MEAN) / SD
    box = [0.2, 0.2, 0.8, 0.8]
    others = {"place": [[40, -74, 150]], "box": [box], "birds": [box * 8]}
    return [np.float32(values), *(np.float32(others[name]) for name in names[1:])]


def write(path, inputs):
    with open(path, "wb") as file:
        file.write(b"".join(values.tobytes() for values in inputs))


if __name__ == "__main__":
    model, output, *photo = sys.argv[1:]
    write(
        output,
        inputs_for(session_for(model), *photo),
    )
