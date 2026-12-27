#!/usr/bin/env python
"""Engines on a hot GPU, in turns: hot.py [many] ENGINE.dylib ...

15 s of heating, then 3 s of each engine in turns without rest for 90 s. Prints ms per photo and the ratio to the first
engine with a 90% interval. Finer than sustain.py, which lets the machine rest between runs. Give the first engine twice to
see the noise.
"""

import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "harness"))
import judge  # noqa: E402

many = "many" in sys.argv
paths = [p for p in sys.argv[1:] if p != "many"]
photos = np.array(np.load(judge.DATA / "photos.npy", mmap_mode="r")[:16])
single = [np.ascontiguousarray(photo[None]) for photo in photos]
engines = []
for k, path in enumerate(paths):
    copy = Path(tempfile.gettempdir()) / f"hot{k}.dylib"
    shutil.copy(path, copy)
    engines.append(judge.Engine(copy))


def work(engine, seconds):
    """Mean ms per photo, without the first half second"""
    spent, start = [], time.perf_counter()
    while (now := time.perf_counter()) < start + seconds:
        engine(photos if many else single[len(spent) % 16], many=many)
        spent.append((now - start, time.perf_counter() - now))
    return np.mean([s for at, s in spent if at > 0.5]) * 1e3 / (16 if many else 1)


rows = []
with judge.alone():
    work(engines[0], 15)
    for turn in range(90 // (3 * len(engines))):
        row = [0.0] * len(engines)
        order = range(len(engines))
        for i in order if turn % 2 == 0 else reversed(order):
            row[i] = work(engines[i], 3)
        rows.append(row)
times = np.array(rows)
random = np.random.default_rng(0)
for k, path in enumerate(paths):
    ratio = times[:, k] / times[:, 0]
    draws = [np.median(random.choice(ratio, len(ratio))) for _ in range(2000)]
    low, high = np.percentile(draws, [5, 95])
    print(
        f"{path[-40:]:40} {np.median(times[:, k]):.3f} ms  {np.median(ratio):.3f} [{low:.3f}, {high:.3f}]"
    )
