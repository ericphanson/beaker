"""Writes the inputs of a model for compare.mjs: python inputs.py MODEL.onnx OUTPUT [PHOTO]

The values are made up, or the first input is the middle of a photo, scaled to the size of the model.
"""

import sys

import numpy as np
import onnxruntime
from PIL import Image

MEAN, SD = np.array([[[[0.485]], [[0.456]], [[0.406]]], [[[0.229]], [[0.224]], [[0.225]]]])

model, output, *photo = sys.argv[1:]
session = onnxruntime.InferenceSession(model, providers=["CPUExecutionProvider"])
inputs = []
for number, entry in enumerate(session.get_inputs()):
    values = np.sin(np.arange(np.prod(entry.shape), dtype=np.float32) * 0.37)
    if photo and number == 0:
        image = Image.open(photo[0]).convert("RGB")
        side = min(image.size)
        left, top = (image.width - side) // 2, (image.height - side) // 2
        image = image.crop((left, top, left + side, top + side))
        pixels = np.asarray(image.resize(entry.shape[2:]), dtype=np.float32)
        values = pixels.transpose(2, 0, 1) / 255
        if "box" not in [other.name for other in session.get_inputs()]:
            values = (values - MEAN) / SD
    elif photo:  # a place, or the box of a bird
        values = {
            3: np.array([40, -74, 150]),
            4: np.array([0.2, 0.2, 0.8, 0.8]),
        }[values.size]
    inputs.append(values.astype(np.float32).tobytes())
with open(output, "wb") as file:
    file.write(b"".join(inputs))
