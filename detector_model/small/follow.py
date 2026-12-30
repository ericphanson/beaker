"""Measures the weights that train.py saves on both validation sets while it trains, and ends the training if it goes wrong.

    python follow.py OUT --data DIR --dfine D-FINE --photos 1500000 [--fall 3] [--gate 0.4]

Every ema-*.pth in OUT gives a line in OUT/dev.jsonl, with dev.summary. The training ends if two results in a row are
--fall points below the best one, or if the first result after the fraction --gate is no better than the one at the
start. The results are the means of dev.levels for `dev` and the second validation set. The reason goes to OUT/stop.txt,
which train.py looks for. This program ends when there is a final.pth or stop.txt and nothing is left to measure.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dev


def level(line: dict) -> float:
    return (line["levels"]["dev"] + line["levels"]["val2"]) / 2


def verdict(lines: list[dict], photos: int, fall: float, gate: float) -> str | None:
    """Why the training should end, after the last of these results."""
    first = [level(line) for line in lines if not line["photos"]]
    later = [(line["photos"] / photos, level(line)) for line in lines if line["photos"]]
    if not later:
        return None
    best = max(value for _, value in later)
    if len(later) > 2 and all(value < best - fall for _, value in later[-2:]):
        return f"the last two results are {fall} points below the best one"
    passed = [part >= gate for part, _ in later]
    if first and passed[-1] and sum(passed) == 1 and later[-1][1] <= first[0]:
        return f"after {gate:.0%} it is not better than at the start"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--dfine", type=Path, required=True)
    parser.add_argument("--photos", type=int, required=True)
    parser.add_argument("--fall", type=float, default=3.0)
    parser.add_argument("--gate", type=float, default=0.4)
    parser.add_argument("--side", type=int, default=640)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    out, log = args.out.resolve(), args.out.resolve() / "dev.jsonl"
    data, dfine = args.data.resolve(), args.dfine.resolve()
    while True:
        ended = (out / "final.pth").exists() or (out / "stop.txt").exists()
        text = log.read_text() if log.exists() else ""
        lines = [json.loads(line) for line in text.splitlines()]
        done = {line["file"] for line in lines}
        names = (path.name for path in out.glob("ema-*k.pth"))
        new = [name for name in names if name not in done]
        if not new:
            if ended:
                return
            time.sleep(20)
            continue
        name = min(new, key=lambda name: int(re.sub(r"\D", "", name)))
        network = dev.opened(f"{out / name}@{args.side}", dfine)
        found, levels = dev.summary(network, data, args.workers)
        photos = 1000 * int(re.sub(r"\D", "", name))
        lines.append({"file": name, "photos": photos, "levels": levels, "dev": found})
        with log.open("a") as file:
            file.write(json.dumps(lines[-1]) + "\n")
        print(lines[-1], flush=True)
        why = verdict(lines, args.photos, args.fall, args.gate)
        if why and not ended:
            (out / "stop.txt").write_text(why + "\n")


if __name__ == "__main__":
    main()
