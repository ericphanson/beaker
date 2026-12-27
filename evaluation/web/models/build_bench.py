"""Builds the benchmark page: puts a photo, the matrix kernel and the answers of native ONNX Runtime into benchmark.html and writes bench/index.html."""

import base64
import io
import json
import os
import sys
import numpy as np
import onnxruntime as ort
from PIL import Image

sys.path.insert(0, "scripts")
from native import NORM, SIDE

f = json.load(open("in/facts.json"))[0]
row = next(
    json.loads(line) for line in open("ref/identify.jsonl") if f["photo"] in line
)
im = Image.open(row["photo"]).convert("RGB")
s = 1024 / max(im.size)
im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
b = io.BytesIO()
im.save(b, "JPEG", quality=88)
im = Image.open(io.BytesIO(b.getvalue())).convert("RGB")
x1, y1, x2, y2 = (v * s for v in f["box"])
side = min(round(1.3 * max(x2 - x1, y2 - y1)), *im.size)
left = min(max(round((x1 + x2 - side) / 2), 0), im.width - side)
top = min(max(round((y1 + y2 - side) / 2), 0), im.height - side)
crop = [left, top, side, side]


def answer(model, file):
    z = (
        im.crop((left, top, left + side, top + side))
        if model in ("species", "cutout")
        else im
    )
    n = SIDE[model]
    m, d = NORM[model]
    x = (
        (
            (
                np.asarray(z.resize((n, n), Image.BILINEAR), np.float32) / 255
                - np.float32(m)
            )
            / np.float32(d)
        )
        .transpose(2, 0, 1)[None]
        .astype(np.float32)
    )
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    q = ort.InferenceSession(file, so, providers=["CPUExecutionProvider"])
    i = q.get_inputs()
    v = {i[0].name: x}
    if len(i) > 1:
        v[i[1].name] = np.full((1, 3), np.nan, np.float32)
    return q.run(None, v)


if os.path.exists("bench/expected.json"):
    text = json.load(open("bench/expected.json"))
else:
    d = answer("detect", "site/m/detect.onnx")
    k = int(d[1][0, :, 0].argmax())
    p = answer("species", "site/m/species.onnx")[0][0]
    c = answer("cutout", "site/m/cutout.onnx")[0]
    q = answer("quality", "site/m/quality-fixed.onnx")[0]
    text = f"bird {1 / (1 + np.exp(-d[1][0, k, 0])):.4f} at {','.join(f'{v:.4f}' for v in d[0][0, k])}; species {p.argmax()} at {p.max():.4f}; {100 * (c > 0.5).mean():.2f}% bird; score {q.ravel()[0]:.2f}. The browser scales the photo a little differently"
    json.dump(text, open("bench/expected.json", "w"))
t = (
    open("scripts/benchmark.html")
    .read()
    .replace(
        "__PHOTO__", "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()
    )
    .replace(
        "__KERNEL__", base64.b64encode(open("site/kernel.wasm", "rb").read()).decode()
    )
    .replace("__EXPECTED__", json.dumps(dict(crop=crop, text=text)))
)
open("bench/index.html", "w").write(t)
print(f["photo"], im.size, crop, len(b.getvalue()), len(t), text)
