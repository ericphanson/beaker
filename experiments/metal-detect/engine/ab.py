#!/usr/bin/env python
"""Times builds of the engine in turns: ab.py SECONDS [NAME=VALUE,...@]ENGINE.dylib ...

Prints ratios to the first, from paired rounds, with 90% intervals, and whether the answers equal the first's to the
bit: what is fast and different may be a race. The variables are set while that engine opens. Holds the judge's lock.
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

specs = sys.argv[2:]
rng = np.random.default_rng(0)
photos = np.array(np.load(judge.DATA / "photos.npy", mmap_mode="r")[:16])
single = [np.ascontiguousarray(photo[None]) for photo in photos]


def opened(k: int, spec: str) -> judge.Engine:
    variables, _, path = spec.rpartition("@")
    given = dict(v.split("=") for v in variables.split(",") if v)
    os.environ.update(given)
    copy = Path(tempfile.gettempdir()) / f"ab{k}.dylib"  # the same path loads only once
    shutil.copy(path, copy)
    engine = judge.Engine(copy)
    for name in given:
        del os.environ[name]
    return engine


def answers(engine: judge.Engine) -> list[np.ndarray]:
    alone = [np.copy(a) for photo in single for a in engine(photo)]
    return alone + [np.copy(a) for a in engine(photos, many=True)]


def ratio(times: np.ndarray, first: np.ndarray) -> str:
    r = times / first
    samples = [np.median(rng.choice(r, len(r))) for _ in range(300)]
    low, high = np.quantile(samples, [0.05, 0.95])
    return f"{np.median(r):.3f} [{low:.3f}, {high:.3f}]"


engines = [opened(k, spec) for k, spec in enumerate(specs)]
steady, many = [[] for _ in engines], [[] for _ in engines]
with judge.alone():
    all_answers = [answers(e) for e in engines]
    end = time.time() + float(sys.argv[1])
    while time.time() < end:
        for i in rng.permutation(len(engines)):
            times = []
            for photo in single[:8]:
                start = time.perf_counter()
                engines[i](photo)
                times.append(time.perf_counter() - start)
            steady[i].append(np.median(times[1:]) * 1e3)
        for i in rng.permutation(len(engines)):
            start = time.perf_counter()
            engines[i](photos, many=True)
            many[i].append((time.perf_counter() - start) / 16 * 1e3)
steady, many = np.array(steady), np.array(many)
for i, spec in enumerate(specs):
    same = all(map(np.array_equal, all_answers[i], all_answers[0]))
    print(
        f"{spec[-40:]:40s} steady {np.median(steady[i]):.3f} ms {ratio(steady[i], steady[0])}"
        f"   many {np.median(many[i]):.3f} ms {ratio(many[i], many[0])}   {'same' if same else 'OTHER ANSWERS'}"
    )
