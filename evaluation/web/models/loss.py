"""Compares the answers on 100 photos after rounding the weights with those of the 32-bit model: loss.py MODEL FORMAT..."""

import sys
import os
import time
import numpy as np

sys.path.insert(0, "scripts")
from native import run
import compare as C
import json

model = sys.argv[1]
n = int(os.environ.get("N", "100"))
th = int(os.environ.get("T", "2"))


def get(way):
    names = list(C.SHAPE[model])
    paths = [f"out/loss-{model}-{way}.{k}.npy" for k in names]
    if (
        all(os.path.exists(p) for p in paths)
        and len(np.load(paths[0], mmap_mode="r")) >= n
    ):
        return {k: np.load(p) for k, p in zip(names, paths)}
    while not os.path.exists(f"variants/{model}-{way}.onnx"):
        time.sleep(20)
    time.sleep(5)
    r, ms, _ = run(model, f"variants/{model}-{way}.onnx", n, th)
    r = {k: v.reshape(n, *C.SHAPE[model][k]) for k, v in r.items()}
    for k, p in zip(names, paths):
        np.save(p, r[k].astype(np.float16) if model == "cutout" else r[k])
    return r


full = get("32")
for way in sys.argv[2:]:
    print(model, way, json.dumps(getattr(C, model)(full, get(way), n)), flush=True)
