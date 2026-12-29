"""Evaluates the last weights of a training on both validation sets: python finish.py OUT

The present and the first small detector are measured in the same way for comparison, once. If the training ended early,
the weights with the best second validation set take the place of the last ones. The results are printed, and the boxes on both sets go to OUT.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
WORK = Path("/work")
out = Path(sys.argv[1]).resolve()
weights = out / "final.pth"
if not weights.exists():
    lines = [json.loads(line) for line in (out / "dev.jsonl").read_text().splitlines()]
    lines = [line for line in lines if line["photos"]]
    lines.sort(key=lambda line: -line["levels"]["val2"])
    kept = [out / line["file"] for line in lines if (out / line["file"]).exists()]
    if not kept:
        sys.exit("there are no weights")
    print("the training ended early, using", kept[0].name)
    shutil.copy(kept[0], out / "best.pth")
    weights = out / "best.pth"
detectors = {
    "now": f"{WORK / 'ck/now.pth'}@576",
    "first": f"{WORK / 'ck/run2-final.pth'}@672",
    **{f"new{side}": f"{weights}@{side}" for side in (576, 640, 672, 704)},
}
for name in detectors:  # dev.py reuses these files, but they may be from other weights
    if name.startswith("new"):
        (WORK / "data" / f"dev-{name}.parquet").unlink(missing_ok=True)
common = ["--data", str(WORK / "data"), "--dfine", str(WORK / "D-FINE")]
names = [f"{name}={path}" for name, path in detectors.items()]
for script, more in (
    ("dev.py", [*common, "--workers", "12", *names]),
    ("compare.py", ["--data", str(WORK / "data"), *detectors]),
    ("dev.py", [*common, "--workers", "12", "--levels", *names]),
):
    print("==", script, flush=True)
    subprocess.run([sys.executable, str(HERE / script), *more], check=False)
for name in detectors:
    for part in ("dev", "val2"):
        saved = WORK / "data" / f"{part}-{name}.parquet"
        if saved.exists():
            shutil.copy(saved, out)
