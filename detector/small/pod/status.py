"""One line about a training: python status.py OUT PHOTOS"""

import json
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

out, total = Path(sys.argv[1]), int(sys.argv[2])
read = lambda name: (out / name).read_text().strip() if (out / name).exists() else ""  # noqa: E731
lines = [json.loads(line) for line in read("log.jsonl").splitlines() if line]
steps = [e for e in lines if "loss" in e]
levels = [json.loads(line) for line in read("dev.jsonl").splitlines() if line]
now, phase = datetime.now(UTC), read("phase.txt")
if read("stop.txt"):
    phase = f"{'stopped, evaluation' if phase != 'finished' else 'finished'} ({read('stop.txt')})"
parts = [now.strftime("%F %H:%MZ"), phase.upper()]
if steps:
    last = steps[-1]
    age = time.time() - (out / "log.jsonl").stat().st_mtime
    speed = sorted(e["photos_per_s"] for e in steps[-15:])[len(steps[-15:]) // 2]
    end = now + timedelta(seconds=(total - last["photos"]) / max(speed, 1))
    parts.append(f"{last['photos'] / 1e6:.2f} of {total / 1e6:.2f} million samples")
    parts.append(f"{speed:.0f}/s, loss {last['loss']:.2f}, last log {age:.0f} s ago")
    if phase == "training":
        parts.append(f"training ends {end:%d %b %H:%MZ}")
if levels:
    show = lambda e: "/".join(
        f"{e['levels'][k]:.1f}" for k in ("dev", "flocks", "val2")
    )  # noqa: E731
    best = max(
        levels[1:] or levels, key=lambda e: e["levels"]["dev"] + e["levels"]["val2"]
    )
    parts.append(
        f"dev/flocks/val2 {show(levels[-1])} (start {show(levels[0])}, best {show(best)})"
    )
query = "nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits"
busy = subprocess.run(query.split(), capture_output=True, text=True).stdout.split()
parts.append(f"GPU {'/'.join(busy)}%, crashes {read('crashes.txt')}")
print(" | ".join(parts))
