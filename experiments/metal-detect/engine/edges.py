#!/usr/bin/env python
"""Cases that the judge does not try: edges.py ENGINE.dylib [CASE ...]

inputs     one colour, noise, stripes, many birds in one photo, against ONNX Runtime on the CPU, with Core ML beside it
nan        a photo with NaN or infinity must not change the answers of the photos around it or after it
sizes      batches of 0 to 17 and of 33 photos equal single calls to the bit
processes  two processes at once give the answers of one
long       1,000 photos in one process: memory, open files and the first answer again
reopen     30 engines opened and closed: memory

This checks answers, not times. It still holds the judge's lock, so as not to disturb the timings of others.

ONNX Runtime 1.32 opens nine files some seconds after it is loaded, so `inputs`, which needs it, comes last.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "harness"))
import judge  # noqa: E402

path = Path(sys.argv[1])
photos = np.array(np.load(judge.DATA / "photos.npy", mmap_mode="r")[:33])
MEAN = np.float32([0.485, 0.456, 0.406])[:, None, None]
SPREAD = np.float32([0.229, 0.224, 0.225])[:, None, None]
faults = 0


def say(name: str, good: bool, note: str = "") -> None:
    global faults
    faults += not good
    print("ok   " if good else "FAULT", name, note, flush=True)


def single(engine: judge.Engine, some: np.ndarray) -> list[np.ndarray]:
    return [np.concatenate(a) for a in zip(*[engine(p[None].copy()) for p in some])]


def equal(a: list[np.ndarray], b: list[np.ndarray]) -> bool:
    return all(x.tobytes() == y.tobytes() for x, y in zip(a, b))


def state() -> tuple[float, int]:
    """Memory of this process in MB, and its open files."""
    memory = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())])
    return int(memory) / 1024, len(os.listdir("/dev/fd"))


def inputs(engine: judge.Engine) -> None:
    import onnxruntime

    side = judge.SIDE
    rng = np.random.default_rng(0)
    flat = np.ones((3, side, side), np.float32)
    small = [p[:, ::4, ::4] for p in photos[:16]]
    cases = {
        "black": flat * 0,
        "white": flat,
        "grey": flat * 0.5,
        "red": flat * np.float32([1, 0, 0])[:, None, None],
        "noise": rng.random(flat.shape, np.float32),
        "stripes": flat * (np.arange(side) % 2),
    }
    cases = {k: ((v - MEAN) / SPREAD).astype(np.float32) for k, v in cases.items()}
    cases["16 photos in one"] = np.concatenate(
        [np.concatenate(small[k : k + 4], 2) for k in range(0, 16, 4)], 1
    )
    cases["ten times too bright"] = photos[0] * 10
    session = onnxruntime.InferenceSession(
        str(judge.ONNX), providers=["CPUExecutionProvider"]
    )
    coreml = judge.Engine(judge.DATA / "coreml.dylib")
    for name, photo in cases.items():
        photo = np.ascontiguousarray(photo[None], np.float32)
        right = session.run(["boxes", "logits", "directions"], {"photo": photo})
        ours, theirs = engine(photo), coreml(photo)
        mine = judge.differences(ours, right)
        limit = judge.differences(theirs, right)
        # The whole answer too: many of these photos have no box that counts
        off = [
            np.abs(
                np.sort(judge.sigmoid(a[1]), 1) - np.sort(judge.sigmoid(right[1]), 1)
            ).max()
            for a in (ours, theirs)
        ]
        good = all(np.isfinite(a).all() for a in ours)
        good &= mine["lost"] <= limit["lost"] + 2 and off[0] <= max(0.02, 1.5 * off[1])
        say(
            name,
            good,
            f"confidence off by {off[0]:.4f}, Core ML {off[1]:.4f}; {mine}; Core ML {limit}",
        )


def nan(engine: judge.Engine) -> None:
    clean = single(engine, photos[:9])
    for name, value in (("NaN", np.nan), ("infinity", np.inf)):
        for where in ("one value", "all values"):
            bad = photos[:9].copy()
            bad[4][(1, 100, 100) if where == "one value" else ...] = value
            many = engine(bad, many=True)
            keep = [k for k in range(9) if k != 4]
            good = equal([a[keep] for a in many], [a[keep] for a in clean])
            engine(bad[4:5].copy())
            after = equal(single(engine, photos[:1]), [a[:1] for a in clean])
            loud = not all(np.isfinite(a[4]).all() for a in many)
            sure = float(np.nanmax(judge.sigmoid(many[1][4]), initial=0))
            say(
                f"{name} in {where}",
                good and after,
                f"others kept {good}, next kept {after}; its own answer has "
                f"{'values that are not numbers' if loud else 'only numbers'}, highest confidence {sure:.3f}",
            )


def sizes(engine: judge.Engine) -> None:
    alone = single(engine, photos)
    for n in [*range(18), 33]:
        good = equal(engine(photos[:n].copy(), many=True), [a[:n] for a in alone])
        if not good or n in (0, 17, 33):
            say(f"batch of {n}", good)


def processes(engine: judge.Engine) -> None:
    code = (
        "import sys, hashlib, numpy as np; from pathlib import Path; sys.path.insert(0, sys.argv[1]); import judge\n"
        "p = np.array(np.load(judge.DATA / 'photos.npy', mmap_mode='r')[:16]); e = judge.Engine(Path(sys.argv[2])); seen = set()\n"
        "for r in range(20): seen.add(hashlib.sha256(b''.join(a.tobytes() for a in e(p, many=True))).hexdigest())\n"
        "print(*seen)"
    )
    import hashlib

    alone = engine(photos[:16].copy(), many=True)
    want = hashlib.sha256(b"".join(a.tobytes() for a in alone)).hexdigest()
    command = [sys.executable, "-c", code, str(Path(judge.__file__).parent), str(path)]
    two = [subprocess.Popen(command, stdout=subprocess.PIPE, text=True) for _ in "ab"]
    said = [p.communicate()[0].split() for p in two]
    say("two processes at once", all(s == [want] for s in said))


def long(engine: judge.Engine) -> None:
    first = engine(photos[:1].copy())
    for k in range(100):
        engine(photos[k % 33][None].copy())
    engine(photos[:16].copy(), many=True)
    before = state()
    for k in range(500):
        engine(photos[k % 33][None].copy())
    for k in range(32):
        engine(photos[:16].copy(), many=True)
    after = state()
    good = equal(engine(photos[:1].copy()), first)
    good &= after[0] - before[0] < 20 and after[1] == before[1]
    say(
        "1,000 photos",
        good,
        f"memory {before[0]:.0f} to {after[0]:.0f} MB, open files {before[1]} to {after[1]}",
    )


def reopen(_: judge.Engine) -> None:
    library = judge.Engine(path).library
    seen = []
    for _ in range(30):
        handle = library.detect_open(str(judge.ONNX).encode())
        library.detect_close(handle)
        seen.append(state())
    good = seen[-1][0] - seen[5][0] < 50 and seen[-1][1] == seen[5][1]
    say(
        "30 engines opened and closed",
        good,
        f"memory {seen[5][0]:.0f} to {seen[-1][0]:.0f} MB, open files {seen[5][1]} to {seen[-1][1]}",
    )


CASES = {f.__name__: f for f in (long, reopen, nan, sizes, processes, inputs)}
ours = judge.Engine(path)
for name in sys.argv[2:] or CASES:
    with judge.alone():
        CASES[name](ours)
sys.exit(faults > 0)
