#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "psutil"]
# ///
"""Measure how long beaker takes on your own photos, and compare several builds or options.

    tools/bench.py --photos FOLDER NEW=target/release/beaker OLD=/path/to/other/beaker
    tools/bench.py ... GPU=target/release/beaker "CPU=target/release/beaker --device cpu"

For each number of photos (--counts), this prints the median time of a run in seconds, and the ratio to the first build
with a 95% confidence interval. The builds take turns, so that changes in the load of the computer affect all of them.
Before each measured run, the same command runs once without being measured.
The photos are copied to a temporary directory first, so nothing is written next to them.

If other programs use too much of the CPU or GPU during a run, the run is repeated. GPU usage can only be measured on
Macs. evaluation/speed/PLAN.md explains the method.
"""

import argparse
import json
import os
import random
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import psutil

COMMANDS = {
    "detect": ["detect"],
    "detect, close-ups": ["detect", "--close-ups"],
    "identify": ["identify"],
    "crop": ["crop"],
    "boxes": ["boxes"],
    "cutout": ["cutout"],
    "quality": ["quality"],
    "cull": ["cull"],
}
SAVING = ("crop", "boxes", "cutout")
DRAWS = 5000


def gpu_seconds() -> Counter:
    """Total GPU time of each process so far, in seconds. Only works on Macs."""
    used = Counter()
    if sys.platform != "darwin":
        return used
    command = ["ioreg", "-r", "-w0", "-d1", "-c", "IOGPUDeviceUserClient"]
    text = subprocess.run(command, capture_output=True, check=True).stdout
    for client in text.decode(errors="replace").split("+-o "):
        if creator := re.search(r'"IOUserClientCreator" = "pid (\d+)', client):
            times = re.findall(r'"accumulatedGPUTime"=(\d+)', client)
            used[int(creator[1])] += sum(map(int, times)) / 1e9
    return used


def processor_seconds() -> float:
    """Total CPU time of all processes except this one so far, in seconds."""
    all_cores, own = psutil.cpu_times(), os.times()
    return all_cores.user + all_cores.nice + all_cores.system - own.user - own.system


def first_run(program: list[str], command: list[str], photos: Path) -> dict | None:
    """Measures a run with empty caches, except for the downloaded models. macOS caches compiled models by the name of the
    program, so we copy the program and give it a new name."""
    models = os.environ.get("ONNX_MODEL_CACHE_DIR")
    models = models or str(Path.home() / "Library/Caches/onnx-models")
    with tempfile.TemporaryDirectory() as home:
        copy = Path(home) / f"beaker-{Path(home).name}"
        shutil.copy(program[0], copy)
        environment = {"HOME": home, "ONNX_MODEL_CACHE_DIR": models}
        # macOS scans each new program when it starts for the first time, which we don't want to measure
        subprocess.run([copy, "--version"], capture_output=True, check=True)
        found = run([str(copy), *program[1:]], command, photos, environment)
        shutil.rmtree(Path.home() / "Library/Caches" / copy.name, ignore_errors=True)
    return found


def run(
    program: list[str], command: list[str], photos: Path, environment: dict = {}
) -> dict | None:
    """Measures a single run. Returns `None` if it fails, for example because this build doesn't have the command."""
    own = os.getpid()
    with tempfile.TemporaryDirectory() as results:
        output = ["-o", results] if command[0] in SAVING else []
        before = gpu_seconds(), processor_seconds()
        start = time.perf_counter()
        process = subprocess.Popen(
            [*program, *command, *output, str(photos)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=os.environ | environment,
        )
        _, status, used = os.wait4(process.pid, 0)
        seconds = time.perf_counter() - start
        after = gpu_seconds(), processor_seconds()
        # The usage of the other programs also covers the time it takes to measure it
        watched = time.perf_counter() - start
    if status != 0:
        return None

    # Processes that ended during the run are not included, because we can't get their GPU time any more.
    gpu = after[0] - before[0]
    others_gpu = sum(gpu[p] for p in gpu if p not in (own, process.pid))
    processor = used.ru_utime + used.ru_stime
    # ru_maxrss is in bytes on macOS, and in kilobytes on Linux
    unit = 1 if sys.platform == "darwin" else 1024
    return {
        "seconds": seconds,
        "processor": processor,
        "megabytes": used.ru_maxrss * unit / 2**20,
        "others_gpu": others_gpu / watched,
        "others_processor": max(after[1] - before[1] - processor, 0) / watched,
    }


def quiet_run(args, program: list[str], command: list[str], photos: Path):
    """Repeats a run until the other programs are below the limits. Returns the result and the number of discarded runs."""
    for thrown in range(args.patience + 1):
        time.sleep(args.pause)
        if not args.first:
            # Core ML opens a model more slowly if another program has used a different version of it in the meantime
            run(program, command, photos)
        found = (first_run if args.first else run)(program, command, photos)
        if found is None:
            return None, thrown
        if (
            found["others_gpu"] <= args.others_gpu
            and found["others_processor"] <= args.others_processor
        ):
            return found, thrown
        time.sleep(2)
    sys.exit(f"other programs are too busy: {found}")


def interval(ratios: np.ndarray) -> tuple[float, float]:
    """95% confidence interval of the median, from a bootstrap over the rounds."""
    draws = np.random.default_rng(0).choice(ratios, (DRAWS, len(ratios)))
    return tuple(np.quantile(np.median(draws, axis=1), [0.025, 0.975]))


def show(rows: list[dict], first: str) -> None:
    runs = defaultdict(dict)
    for row in rows:
        runs[row["command"], row["count"], row["build"]][row["round"]] = row
    print(
        f"{'command':22s}{'photos':>7s} {'build':10s}{'seconds':>9s}{'per photo':>10s}"
        f"{'ratio':>7s}  {'95% interval':16s}{'processor':>10s}{'MB':>7s}"
    )
    for (command, count, build), found in runs.items():
        median = {
            key: np.median([row[key] for row in found.values()])
            for key in ("seconds", "processor", "megabytes")
        }
        base = runs.get((command, count, first), {})
        both = sorted(set(found) & set(base))
        ratios = [found[k]["seconds"] / base[k]["seconds"] for k in both]
        ratio = ""  # if the first build doesn't support this command
        if ratios:
            low, high = interval(np.array(ratios))
            ratio = f"{np.median(ratios):.3f}  {low:.3f} to {high:.3f}"
        print(
            f"{command:22s}{count:7d} {build:10s}{median['seconds']:9.3f}"
            f"{median['seconds'] / count:10.4f}"
            f"  {ratio:23s}{median['processor'] / count:10.3f}"
            f"{median['megabytes']:7.0f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--counts", type=int, nargs="+", default=[1, 24])
    parser.add_argument(
        "--first",
        action="store_true",
        help="measure the first run on a Mac, when macOS has to prepare the models",
    )
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--only", nargs="+", choices=COMMANDS, default=list(COMMANDS))
    parser.add_argument(
        "--pause", type=float, default=1, help="pause before each run, in seconds"
    )
    parser.add_argument(
        "--save",
        type=Path,
        help="append the results of each run to this JSON Lines file",
    )
    parser.add_argument(
        "--others-gpu",
        type=float,
        default=0.1,
        help="repeat a run if other programs used more than this fraction of the GPU",
    )
    parser.add_argument(
        "--others-processor",
        type=float,
        default=2,
        help="repeat a run if other programs used more than this many CPU cores",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=20,
        help="maximum number of times to repeat a run",
    )
    parser.add_argument("builds", nargs="+", metavar="NAME=PROGRAM")
    args = parser.parse_args()
    builds = {}
    for build in args.builds:
        name, program = build.split("=", 1)
        builds[name] = shlex.split(program)
    photos = sorted(
        p for p in args.photos.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg")
    )
    if not photos:
        sys.exit(f"there are no photos in {args.photos}")

    rows, thrown, cannot = [], 0, set()
    with tempfile.TemporaryDirectory() as folder:
        for count in args.counts:
            copies = Path(folder) / str(count)
            copies.mkdir()
            for k in range(count):
                shutil.copy(photos[k % len(photos)], copies / f"{k:05d}.jpg")
        # Run each build once without measuring it, to fill the caches
        for name, program in builds.items():
            for command in args.only:
                photo = Path(folder) / str(min(args.counts))
                if run(program, COMMANDS[command], photo) is None:
                    cannot.add((name, command))
                    print(f"{name} cannot do: {command}")
        turns = [
            (command, count, name)
            for command in args.only
            for count in args.counts
            for name in builds
            if (name, command) not in cannot
        ]
        for number in range(args.rounds):
            random.Random(number).shuffle(turns)
            for command, count, name in turns:
                copies = Path(folder) / str(count)
                found, again = quiet_run(args, builds[name], COMMANDS[command], copies)
                thrown += again
                if found is None:
                    sys.exit(f"{name} failed at {command}")
                about = {"command": command, "count": count, "build": name}
                rows.append(about | {"round": number} | found)
                if args.save:
                    with args.save.open("a") as file:
                        print(json.dumps(rows[-1]), file=file)
    order = {name: k for k, name in enumerate(builds)}
    commands = {name: k for k, name in enumerate(COMMANDS)}
    rows.sort(key=lambda r: (commands[r["command"]], r["count"], order[r["build"]]))
    print(
        f"{args.rounds} rounds on {os.cpu_count()} cores; {thrown} disturbed runs repeated"
    )
    show(rows, next(iter(builds)))


if __name__ == "__main__":
    main()
