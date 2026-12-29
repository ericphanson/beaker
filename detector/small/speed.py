"""Time ONNX files in the native ONNX Runtime: python speed.py THREADS RUNS FILE...

Prints one JSON line per file, with the median in milliseconds and the peak memory of a process that only runs this file.
"""

import json
import re
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime

threads, runs, *files = sys.argv[1:]
if len(files) > 1:
    for file in files:
        subprocess.run([sys.executable, __file__, threads, runs, file], check=False)
    sys.exit()
path = Path(files[0])
options = onnxruntime.SessionOptions()
options.intra_op_num_threads = int(threads)
session = onnxruntime.InferenceSession(
    path, options, providers=["CPUExecutionProvider"]
)
side = int((re.search(r"-(\d+)\.onnx$", path.name) or [0, 576])[1])
photo = np.random.default_rng(0).random((1, 3, side, side), np.float32)
times = []
for _ in range(int(runs) + 1):
    start = time.perf_counter()
    session.run(None, {session.get_inputs()[0].name: photo})
    times.append(1000 * (time.perf_counter() - start))
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1000
print(
    json.dumps(
        {
            "name": path.stem,
            "threads": int(threads),
            "ms": round(statistics.median(times[1:]), 1),
            "mb": peak,
        }
    ),
    flush=True,
)
