"""Writes the inputs of a model for compare.mjs: python inputs.py MODEL.onnx OUTPUT [PHOTO]

The values are made up, or the first input is the middle of a photo, scaled to the size of the model.
"""

import sys

import numpy as np
import onnxruntime
from PIL import Image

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
        # The detector takes values from 0 to 1, and the others are roughly normalized
        values = pixels.transpose(2, 0, 1) / 255
        if entry.name != "photo" or len(session.get_inputs()) > 1:
            values = (values - 0.45) / 0.225
    elif photo:  # a place, or the box of a bird
        values = {
            3: np.array([40, -74, 150]),
            4: np.array([200, 200, 560, 560]),
        }[values.size]
    inputs.append(values.astype(np.float32).tobytes())
with open(output, "wb") as file:
    file.write(b"".join(inputs))
