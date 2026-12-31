"""Runs a model in native ONNX Runtime: native.py MODEL FILE NAME [COUNT] [THREADS] writes out/NAME.OUTPUT.f32 and prints the time."""

import sys
import time
import os
import numpy as np
import onnxruntime as ort

SIDE = dict(detect=576, species=336, cutout=768, quality=224)
IM = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
NORM = dict(detect=IM, species=IM, cutout=IM, quality=((0, 0, 0), (1, 1, 1)))


def tensor(model, k, where="in"):
    s = SIDE[model]
    x = np.fromfile(
        f"{where}/{model}.u8", np.uint8, 3 * s * s, offset=k * 3 * s * s
    ).reshape(s, s, 3)
    mean, sd = NORM[model]
    return (
        ((x / np.float32(255) - np.float32(mean)) / np.float32(sd))
        .transpose(2, 0, 1)[None]
        .astype(np.float32)
    )


def nowhere(session):
    """An unknown place: -9999 for species files from tools/finish.py, which have the answers for the check of a GPU, and NaN for others"""
    is_finished = "beaker.check" in session.get_modelmeta().custom_metadata_map
    return np.full((1, 3), -9999 if is_finished else np.nan, np.float32)


def run(model, file, count, threads=4, level=None):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    if level is not None:
        so.graph_optimization_level = level
    t = time.time()
    s = ort.InferenceSession(file, so, providers=["CPUExecutionProvider"])
    load = time.time() - t
    names = [o.name for o in s.get_outputs()]
    got = {n: [] for n in names}
    ms = []
    i = s.get_inputs()
    for k in range(count):
        x = tensor(model, k)
        f = {i[0].name: x.astype(np.float16) if "16" in i[0].type else x}
        if len(i) > 1:
            f[i[1].name] = nowhere(s)
        t = time.time()
        r = s.run(None, f)
        ms.append((time.time() - t) * 1e3)
        for n, v in zip(names, r):
            got[n].append(np.asarray(v, np.float32))
    return {n: np.stack(v) for n, v in got.items()}, ms, load


if __name__ == "__main__":
    model, file, name = sys.argv[1:4]
    count = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    th = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    r, ms, load = run(model, file, count, th)
    for n, v in r.items():
        v.tofile(f"out/{name}.{n}.f32")
    s = sorted(ms)
    print(
        name,
        "threads",
        th,
        "load s",
        round(load, 2),
        "median ms",
        round(s[len(s) // 2]),
        "min",
        round(s[0]),
        "loadavg",
        os.getloadavg()[0],
    )
