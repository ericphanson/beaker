"""Writes the inputs of a model for compare.mjs and run.mjs: python inputs.py MODEL.onnx OUTPUT [PHOTO]"""

import sys

import numpy as np
import onnxruntime
from PIL import Image

MEAN, SD = np.array(
    [[[[0.485]], [[0.456]], [[0.406]]], [[[0.229]], [[0.224]], [[0.225]]]]
)


def inputs_for(session, photo=None):
    """One array for each input of the model: made up, or the middle of a photo with a place, or with the box of a bird."""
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
    others = {"place": [[40, -74, 150]], "box": [[0.2, 0.2, 0.8, 0.8]]}
    return [np.float32(values), *(np.float32(others[name]) for name in names[1:])]


def write(path, inputs):
    with open(path, "wb") as file:
        file.write(b"".join(values.tobytes() for values in inputs))


if __name__ == "__main__":
    model, output, *photo = sys.argv[1:]
    write(
        output,
        inputs_for(
            onnxruntime.InferenceSession(model, providers=["CPUExecutionProvider"]),
            *photo,
        ),
    )
