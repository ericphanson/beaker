#!/usr/bin/env python
"""Speed over 20 s of continuous work: sustain.py [NAME=VALUE,...@]ENGINE.dylib ...

Each engine works for 20 s without pauses, Core ML first, then all of them again in the other order. Prints ms per photo in
the first second and over the last 10 s, for single photos and then for batches of 16. The judge's lock is held for one run
at a time, with 5 s of rest before it.
"""

import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "harness"))
import judge  # noqa: E402

photos = np.array(np.load(judge.DATA / "photos.npy", mmap_mode="r")[:16])
single = [np.ascontiguousarray(photo[None]) for photo in photos]
specs = [str(judge.DATA / "coreml.dylib"), *sys.argv[1:]]
engines = []
for k, spec in enumerate(specs):
    variables, _, path = spec.rpartition("@")
    given = dict(v.split("=") for v in variables.split(",") if v)
    os.environ.update(given)
    copy = Path(tempfile.gettempdir()) / f"sustain{k}.dylib"
    shutil.copy(path, copy)
    engines.append(judge.Engine(copy))
    for name in given:
        del os.environ[name]

for many in (False, True):
    seen = [[] for _ in engines]
    for i in [*range(len(engines)), *reversed(range(len(engines)))]:
        with judge.alone():
            time.sleep(5)
            start, times = time.perf_counter(), []
            while (now := time.perf_counter()) < start + 20:
                engines[i](photos if many else single[len(times) % 16], many=many)
                spent = (time.perf_counter() - now) * 1e3 / (16 if many else 1)
                times.append((now - start, spent))
        at, ms = np.array(times).T
        seen[i].append((np.median(ms[at < 1]), np.mean(ms[at > 10])))
    for spec, s in zip(specs, seen):
        first, last = np.mean(s, 0)
        ratio = last / np.mean(seen[0], 0)[1]
        print(
            f"{'batches' if many else 'single '} {spec[-60:]:60} first second {first:.3f} ms, last 10 s {last:.3f} ms, {ratio:.3f} of Core ML",
            flush=True,
        )
