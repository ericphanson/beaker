#!/usr/bin/env python
"""Times two builds of the engine in turn: ab.py OLD.dylib NEW.dylib [SECONDS]. Holds the judge's lock. Needs numpy."""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "harness"))
import judge  # noqa: E402

engines = [judge.Engine(Path(p)) for p in sys.argv[1:3]]
photos = np.array(np.load(judge.DATA / "photos.npy", mmap_mode="r")[:16])
single = [np.ascontiguousarray(photo[None]) for photo in photos]
times = {way: ([], []) for way in ("steady", "many")}
with judge.alone():
    end = time.time() + float(sys.argv[3] if len(sys.argv) > 3 else 12)
    r = 0
    while time.time() < end:
        for e in (0, 1) if r % 2 else (1, 0):
            for k in range(14):
                start = time.perf_counter()
                engines[e](single[k])
                if k > 1:
                    times["steady"][e].append(time.perf_counter() - start)
            start = time.perf_counter()
            engines[e](photos, many=True)
            times["many"][e].append((time.perf_counter() - start) / 16)
        r += 1
for way, pair in times.items():
    old, new = (np.array(t) * 1e3 for t in pair)
    cells = [
        f"{name} {q(old):.3f} -> {q(new):.3f} ({q(new) / q(old):.3f})"
        for name, q in (
            ("p10", lambda t: np.quantile(t, 0.1)),
            ("median", np.median),
        )
    ]
    print(f"{way:6s}", "   ".join(cells))
