#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# ///
"""Time whole beaker runs on your own photos, for one or more builds.

    tools/bench.py --photos FOLDER [--runs 3] NEW=target/release/beaker OLD=/path/to/other/beaker

Prints seconds per photo (best and median run) and the most memory used. The photos are copied to a
temporary folder first, so nothing is written next to them. Run it on an idle machine.
"""

import argparse
import os
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

COMMANDS = {
    "detect": ["detect"],
    "detect, heads cropped": ["detect", "--crop=head"],
    "detect, all results": ["detect", "--crop=all", "--metadata"],
    "cutout": ["cutout"],
    "quality": ["quality", "--metadata"],
    "cull": ["cull"],
}


def run(
    program: str, command: list[str], photos: list[Path]
) -> tuple[float, float] | None:
    """Seconds and peak megabytes, or None if this build cannot do that."""
    with tempfile.TemporaryDirectory() as folder:
        for photo in photos:
            shutil.copy(photo, folder)
        start = time.perf_counter()
        process = subprocess.Popen(
            [program, *command, folder],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        _, status, used = os.wait4(process.pid, 0)
        seconds = time.perf_counter() - start
    return (seconds, used.ru_maxrss / 1024) if status == 0 else None


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument(
        "--count", type=int, default=12, help="how many of the photos to use"
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--only", nargs="+", choices=COMMANDS, default=list(COMMANDS))
    parser.add_argument("builds", nargs="+", metavar="NAME=PROGRAM")
    args = parser.parse_args()
    photos = sorted(
        p for p in args.photos.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg")
    )
    photos = photos[: args.count]
    print(
        f"{len(photos)} photos, {args.runs} runs, load {os.getloadavg()[0]:.1f} on {os.cpu_count()} cores"
    )
    print(
        f"{'command':24s}{'build':10s}{'best s/photo':>14s}{'median':>8s}{'peak MB':>9s}"
    )
    for name in args.only:
        for build in args.builds:
            label, program = build.split("=", 1)
            runs = [run(program, COMMANDS[name], photos) for _ in range(args.runs)]
            if None in runs:
                print(f"{name:24s}{label:10s}{'cannot':>14s}")
                continue
            times = [seconds / len(photos) for seconds, _ in runs]
            memory = max(megabytes for _, megabytes in runs)
            print(
                f"{name:24s}{label:10s}{min(times):14.2f}{statistics.median(times):8.2f}{memory:9.0f}"
            )


if __name__ == "__main__":
    main()
