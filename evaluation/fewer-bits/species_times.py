# /// script
# requires-python = ">=3.12"
# ///
"""How long do programs take to name birds, with one bird in each photo and with a flock?

    uv run species_times.py PHOTO DETECTOR.onnx NAME=BEAKER[,MODEL.onnx] NAME=BEAKER[,MODEL.onnx] [--rounds 15] [--out OUT.json]

Each BEAKER is a program, and MODEL.onnx the species model that it uses instead of its own. The programs take turns. We time
`beaker identify` with few and with many copies of the photo and take the difference, so that the start of the program doesn't count.
All use the same detector, which finds one bird in PHOTO. For a flock, the script makes 11 more with other boxes."""

import argparse
import json
import os
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

FLOCK = 12
BIRDS = 24  # more in the long run than in the short one


def run(program: str, detector: Path, *args: str) -> str:
    beaker, _, model = program.partition(",")
    environment = os.environ | {"BEAKER_DETECT_MODEL_PATH": str(detector)}
    if model:
        environment["BEAKER_IDENTIFY_MODEL_PATH"] = model
    command = [beaker, *args, "--json", "--device", "cpu"]
    return subprocess.run(
        command, env=environment, check=True, stdout=subprocess.PIPE, text=True
    ).stdout


def shifted(bird: dict, k: int) -> dict:
    """The same bird with another box, and only what `identify` needs."""
    box = dict(bird["bbox"])
    width = box["x2"] - box["x1"]
    for side in ("x1", "x2"):
        box[side] -= 0.02 * k * width
    return bird | {"bbox": box}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("photo", type=Path)
    parser.add_argument("detector", type=Path)
    parser.add_argument("programs", nargs="+", metavar="NAME=BEAKER[,MODEL]")
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    programs = dict(program.split("=", 1) for program in args.programs)
    times, answers = {}, {}
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        first = next(iter(programs.values()))
        found = json.loads(run(first, args.detector, "detect", str(args.photo)))
        bird = found["birds"][0]
        inputs = {}
        for birds in (1, FLOCK):
            flock = [shifted(bird, k) for k in range(birds)]
            for kind, count in (
                ("few", FLOCK // birds),
                ("many", (FLOCK + BIRDS) // birds),
            ):
                lines = []
                for k in range(count):
                    photo = folder / f"{birds}-{kind}-{k}{args.photo.suffix}"
                    shutil.copy(args.photo, photo)
                    lines.append(
                        json.dumps(found | {"photo": str(photo), "birds": flock})
                    )
                inputs[birds, kind] = folder / f"{birds}-{kind}.jsonl"
                inputs[birds, kind].write_text("\n".join(lines) + "\n")
        for turn in range(args.rounds + 1):
            for birds in (1, FLOCK):
                order = list(programs.items())
                for title, program in order if turn % 2 else order[::-1]:
                    took = []
                    for kind in ("few", "many"):
                        start = time.perf_counter()
                        output = run(
                            program, args.detector, "identify", str(inputs[birds, kind])
                        )
                        took.append(time.perf_counter() - start)
                    answers[title, birds] = [
                        (bird["species"]["scientific"], bird["species"]["probability"])
                        for line in output.splitlines()
                        for bird in json.loads(line)["birds"]
                    ]
                    if turn:  # the first round warms up
                        times.setdefault((title, birds), []).append(
                            1000 * (took[1] - took[0]) / BIRDS
                        )
    result = {}
    base = next(iter(programs))
    for (title, birds), each in times.items():
        middle, reference = (statistics.median(times[t, birds]) for t in (title, base))
        ratios = sorted(a / b for a, b in zip(each, times[base, birds]))
        pairs = list(zip(answers[title, birds], answers[base, birds], strict=True))
        entry = result.setdefault(f"{birds} per photo", {})[title] = {
            "ms per bird": round(middle, 1),
            "against the first": round(middle / reference, 3),
            "middle half of the rounds": [
                round(ratios[len(ratios) * q // 4], 3) for q in (1, 3)
            ],
            "same names": all(a[0] == b[0] for a, b in pairs),
            "largest difference of a probability": max(
                abs(a[1] - b[1]) for a, b in pairs
            ),
        }
        print(birds, title, entry)
    if args.out:
        args.out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
