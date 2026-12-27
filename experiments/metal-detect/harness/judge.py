#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "onnxruntime", "pillow"]
# ///
"""Judges an engine for the detector against Core ML: first whether it is right, then how fast it is.

    judge.py prepare PHOTO...            keeps the photos and ONNX Runtime's answers for them
    judge.py ENGINE.dylib [--quick]      prints one line of JSON at the end; fails if the engine is wrong

Right: its differences from ONNX Runtime (32 bits, on the processor) are no larger than 1.5 times those of
Core ML, and the same photo always gets the same answer to the bit, alone or among others.

Fast, each as the median, and as a ratio to Core ML's, measured in turn within one process:
  steady   ms per photo, one after another without pauses. This is the score.
  paced    ms per photo with 50 ms of rest before each
  many     ms per photo for 16 photos at once
  open     s in a new process for opening the engine and a first answer, after an earlier run has filled its cache

A lock keeps two of these from measuring at the same time.
"""

import argparse
import ctypes
import fcntl
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
DATA = Path(os.environ.get("DETECT_DATA", Path.home() / ".cache/beaker-perf/metal"))
ONNX = (
    Path.home()
    / "Library/Caches/onnx-models/bird-orientation-detector-v2.0.0-2584a6a18bbea49020e3568943784044.onnx"
)
SIDE, ROWS, COLUMNS = 576, 300, (4, 4, 2)
LOCK = Path.home() / ".cache/beaker-perf/gpu.lock"
SURE = 0.2  # beaker reports nothing below 0.25
os.environ.setdefault(
    "DETECT_COREML", str(Path.home() / ".cache/beaker-perf/metal/detect.mlmodelc")
)
os.environ.setdefault(
    "DETECT_CACHE", str(Path.home() / ".cache/beaker-perf/metal/cache")
)


@contextmanager
def alone():
    with open(LOCK, "w") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        yield


class Engine:
    def __init__(self, path: Path):
        self.library = ctypes.CDLL(str(Path(path).resolve()))
        self.library.detect_open.restype = ctypes.c_void_p
        self.library.detect_open.argtypes = [ctypes.c_char_p]
        floats = ctypes.POINTER(ctypes.c_float)
        self.library.detect_predict.argtypes = [ctypes.c_void_p] + [floats] * 4
        self.library.detect_predict_many.argtypes = [ctypes.c_void_p, ctypes.c_int] + [
            floats
        ] * 4
        self.library.detect_close.argtypes = [ctypes.c_void_p]
        self.handle = self.library.detect_open(str(ONNX).encode())
        if not self.handle:
            sys.exit(f"{path}: cannot be opened")

    def __call__(self, photos: np.ndarray, many: bool = False) -> list[np.ndarray]:
        """`photos`: n x 3 x SIDE x SIDE, and n is 1 unless `many`."""
        n = len(photos)
        # So that an engine that writes nothing is caught
        answer = [np.full((n, ROWS, c), np.nan, np.float32) for c in COLUMNS]
        pointers = [
            a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for a in (photos, *answer)
        ]
        if many:
            bad = self.library.detect_predict_many(self.handle, n, *pointers)
        else:
            assert n == 1
            bad = self.library.detect_predict(self.handle, *pointers)
        if bad:
            sys.exit("a prediction failed")
        return answer


def pixels(path: Path) -> np.ndarray:
    from PIL import Image

    x = (
        np.asarray(
            Image.open(path).convert("RGB").resize((SIDE, SIDE), Image.BILINEAR),
            np.float32,
        )
        / 255
    )
    x = (x - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def prepare(paths: list[Path]) -> None:
    import onnxruntime

    session = onnxruntime.InferenceSession(
        str(ONNX), providers=["CPUExecutionProvider"]
    )
    photos = np.concatenate([pixels(path) for path in paths])
    answers = [
        session.run(["boxes", "logits", "directions"], {"photo": photo[None]})
        for photo in photos
    ]
    DATA.mkdir(parents=True, exist_ok=True)
    np.save(DATA / "photos.npy", photos)
    np.savez(DATA / "answers.npz", *[np.concatenate(a) for a in zip(*answers)])
    print(
        len(photos),
        "photos,",
        int((sigmoid(np.concatenate([a[1] for a in answers])) > SURE).any(-1).sum()),
        "boxes that count",
    )


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def differences(ours: list[np.ndarray], theirs: list[np.ndarray]) -> dict:
    """Of the boxes that count, in either answer: each with the most similar one of the other answer."""
    box, sure, way, lost = [], [], [], 0
    for photo in range(len(theirs[0])):
        for one, two in ((ours, theirs), (theirs, ours)):
            (b, s, d), (b2, s2, d2) = [
                [a[photo].astype(np.float64) for a in x] for x in (one, two)
            ]
            p, p2 = sigmoid(s), sigmoid(s2)
            for k in np.flatnonzero((p > SURE).any(-1)):
                off = np.abs(b2 - b[k]).max(-1) * SIDE
                j = np.argmin(off / 5 + np.abs(p2 - p[k]).max(-1) / 0.1)
                if off[j] > 5 or np.abs(p2[j] - p[k]).max() > 0.1:
                    lost += 1
                    continue
                box.append(off[j])
                sure.append(np.abs(p2[j] - p[k]).max())
                # Only birds and heads have a direction
                if p[k][:2].max() > SURE:
                    turn = np.degrees(
                        np.arctan2(d[k][1], d[k][0]) - np.arctan2(d2[j][1], d2[j][0])
                    )
                    way.append(abs((turn + 180) % 360 - 180))
    result = {"lost": lost, "of": len(box) + lost}
    for name, values in (("pixels", box), ("confidence", sure), ("degrees", way)):
        result |= (
            {f"{name}_mean": np.mean(values), f"{name}_p99": np.quantile(values, 0.99)}
            if values
            else {}
        )
    return {
        k: v if isinstance(v, int) else float(f"{v:.3g}") for k, v in result.items()
    }


def wrong(
    engine: Engine, coreml: Engine, photos: np.ndarray, theirs: list[np.ndarray]
) -> tuple[list[str], dict]:
    def one_by_one(e: Engine) -> list[np.ndarray]:
        return [np.concatenate(a) for a in zip(*[e(photo[None]) for photo in photos])]

    ours, base = one_by_one(engine), one_by_one(coreml)
    if not all(np.isfinite(a).all() for a in ours):
        return ["some values are not numbers"], {}
    faults = []
    mine, limit = differences(ours, theirs), differences(base, theirs)
    for name, value in limit.items():
        if name == "lost" and mine["lost"] > value + max(2, 0.002 * limit["of"]):
            faults.append(f"{mine['lost']} boxes have no like, Core ML {value}")
        elif name not in ("lost", "of") and mine.get(name, np.inf) > 1.5 * value:
            faults.append(f"{name} is {mine.get(name)}, Core ML's {value}")
    order = np.random.default_rng(1).permutation(len(photos))
    for size in (1, 3, 16):
        for start in range(0, len(order), size):
            some = order[start : start + size]
            again = engine(np.ascontiguousarray(photos[some]), many=True)
            if any(a.tobytes() != b[some].tobytes() for a, b in zip(again, ours)):
                return faults + [f"other answers in groups of {size}"], {
                    "engine": mine,
                    "coreml": limit,
                }
    return faults, {"engine": mine, "coreml": limit}


def speed(engines: list[Engine], photos: np.ndarray, rounds: int) -> dict:
    """Seconds per photo, engines x samples, for each way of asking."""
    group = np.ascontiguousarray(photos[:16])
    single = [np.ascontiguousarray(photo[None]) for photo in photos]
    times = {way: [[] for _ in engines] for way in ("steady", "paced", "many")}
    for r in range(rounds):
        for way in times:
            for e in range(len(engines)) if r % 2 else reversed(range(len(engines))):
                engine = engines[e]
                for k in range({"steady": 12, "paced": 5, "many": 3}[way]):
                    if way == "paced":
                        time.sleep(0.05)
                    photo = single[(r * 12 + k) % len(single)]
                    start = time.perf_counter()
                    engine(group, many=True) if way == "many" else engine(photo)
                    spent = time.perf_counter() - start
                    # The first ones still feel the other engine
                    if way == "paced" or k >= (2 if way == "steady" else 1):
                        times[way][e].append(
                            spent / (len(group) if way == "many" else 1)
                        )
    return times


def opening(path: Path, rounds: int) -> list[float]:
    code = (
        "import sys, time, numpy as np; sys.path.insert(0, sys.argv[1]); import judge\n"
        "photo = np.zeros((1, 3, 576, 576), np.float32); start = time.perf_counter()\n"
        "judge.Engine(sys.argv[2])(photo); print(time.perf_counter() - start)"
    )
    command = [sys.executable, "-c", code, str(HERE), str(path)]

    def run() -> float:
        return float(subprocess.check_output(command).split()[-1])

    run()
    return [run() for _ in range(rounds)]


def main() -> None:
    if sys.argv[1:2] == ["prepare"]:
        return prepare([Path(p) for p in sys.argv[2:]])
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("engine", type=Path)
    parser.add_argument(
        "--quick", action="store_true", help="fewer photos and rounds, no opening"
    )
    args = parser.parse_args()
    baseline = DATA.parent / "metal/coreml.dylib"
    source = HERE / "coreml.m"
    if not baseline.exists() or baseline.stat().st_mtime < source.stat().st_mtime:
        subprocess.check_call(
            [
                "clang",
                "-O2",
                "-fobjc-arc",
                "-dynamiclib",
                str(source),
                "-o",
                str(baseline),
                "-framework",
                "CoreML",
                "-framework",
                "Foundation",
            ]
        )
    photos = np.load(DATA / "photos.npy", mmap_mode="r")
    theirs = [np.load(DATA / "answers.npz")[f"arr_{k}"] for k in range(3)]
    if args.quick:
        photos, theirs = photos[:16], [a[:16] for a in theirs]
    photos = np.array(photos)
    engine, coreml = Engine(args.engine), Engine(baseline)
    with alone():
        faults, accuracy = wrong(engine, coreml, photos, theirs)
        for name, values in accuracy.items():
            print(f"{name:7s}", values)
        for fault in faults:
            print("WRONG:", fault)
        times = speed([engine, coreml], photos, 6 if args.quick else 24)
        if not args.quick:
            times["open"] = [opening(args.engine, 7), opening(baseline, 7)]
    result = {"right": not faults}
    for way, (ours, base) in times.items():
        scale = 1 if way == "open" else 1000
        ours, base = np.array(ours) * scale, np.array(base) * scale
        result[way] = round(float(np.median(ours)), 3)
        result[way + "_ratio"] = round(float(np.median(ours) / np.median(base)), 3)
        print(
            f"{way:7s} {np.median(ours):8.3f}  (p10 {np.quantile(ours, .1):.3f}, p90 {np.quantile(ours, .9):.3f})"
            f"   Core ML {np.median(base):8.3f}   ratio {result[way + '_ratio']:.3f}"
        )
    print(json.dumps(result))
    sys.exit(bool(faults))


if __name__ == "__main__":
    main()
