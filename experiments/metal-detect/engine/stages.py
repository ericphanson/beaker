#!/usr/bin/env python
"""Compares the engine stage by stage with ONNX Runtime: stages.py [PHOTO_NUMBER]. Needs numpy, onnx, onnxruntime."""

import ctypes
import os
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime

sys.path.insert(0, str(Path(__file__).parent.parent / "harness"))
import judge  # noqa: E402

number = int(sys.argv[1]) if len(sys.argv) > 1 else 0
photo = np.load(judge.DATA / "photos.npy", mmap_mode="r")[number : number + 1].copy()
os.environ["DETECT_FRESH"] = "1"  # the prepared file does not keep the names of stages
engine = judge.Engine(Path(__file__).parent / "build/detect.dylib")
engine(photo)
library = engine.library
library.detect_stages.restype = ctypes.c_char_p
library.detect_stages.argtypes = [ctypes.c_void_p]
library.detect_stage.restype = ctypes.c_long
library.detect_stage.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
if os.environ.get("ONLY_TIMES"):
    library.detect_profile.argtypes = [ctypes.c_void_p]
    library.detect_profile(engine.handle)
    sys.exit()
names = library.detect_stages(engine.handle).decode().split()

model = onnx.load(judge.ONNX)
tensors = [name.rstrip("+") for name in names]
known = {o.name for o in model.graph.output}
model.graph.output.extend(
    onnx.ValueInfoProto(name=t) for t in tensors if t not in known
)
session = onnxruntime.InferenceSession(
    model.SerializeToString(), providers=["CPUExecutionProvider"]
)
order = {o: k for k, n in enumerate(model.graph.node) for o in n.output}
theirs = dict(zip(tensors, session.run(tensors, {"photo": photo})))
for name in sorted(names, key=lambda n: order[n.rstrip("+")]):
    ours = np.empty(
        library.detect_stage(engine.handle, name.encode(), None), np.float32
    )
    library.detect_stage(engine.handle, name.encode(), ours.ctypes.data)
    right = theirs[name.rstrip("+")]
    if name.endswith("+"):
        right = right.transpose(0, 2, 3, 1)
    right = right.ravel()
    off = np.abs(ours[: right.size] - right)
    print(
        f"{off.max():10.2e} {off.mean():10.2e}  of {np.abs(right).max():9.3g}  {name}"
    )
