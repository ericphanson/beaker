"""Test the exported ONNX files under the same conditions as in beaker: one photo at a time, on the CPU, with ONNX Runtime.

    python check.py --photos check.parquet --out check.json bird-species-32-bit.onnx bird-species.onnx

--photos is a table of test photos. A few hundred rows of the test-photos.parquet that evaluate.py writes are enough. The
script downloads each photo at full size, scales the bounding box accordingly and crops the bird, so it tests the
preprocessing as well as the model. It prints the accuracy, the agreement with the first file, and the time per photo.
"""

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import onnxruntime
import pandas as pd
from pack import URL
from PIL import Image


def crop(photo: np.ndarray, box: np.ndarray, facts: dict) -> np.ndarray:
    """Prepares the input of the model with the same steps as beaker: crop a square, pad it, resize it, normalize it."""
    side = int(facts["beaker.input_size"])
    grey, mean, std = (
        np.array(facts[f"beaker.{key}"].split(","), np.float32)
        for key in ("pad_rgb", "mean", "std")
    )
    centre = (box[:2] + box[2:]) / 2
    half = max(box[2:] - box[:2]) * (0.5 + float(facts["beaker.crop_margin"]))
    x0, y0 = np.floor(centre - half).astype(int)
    size = max(1, round(2 * half))
    height, width = photo.shape[:2]
    whole = np.empty((size, size, 3), np.uint8)
    whole[:] = grey.astype(np.uint8)
    top, left = max(0, y0), max(0, x0)
    inside = photo[top : min(height, y0 + size), left : min(width, x0 + size)]
    whole[top - y0 :, left - x0 :][: inside.shape[0], : inside.shape[1]] = inside
    small = Image.fromarray(whole).resize((side, side), Image.Resampling.BILINEAR)
    pixels = (np.asarray(small, np.float32) / 255 - mean) / std
    return pixels.transpose(2, 0, 1)[None]


def unknown(session: onnxruntime.InferenceSession) -> float:
    """What stands for an unknown value of the place: -9999 in files from ../../../tools/finish.py, which have the answers for the check
    of a GPU, and NaN in all others."""
    is_finished = "beaker.check" in session.get_modelmeta().custom_metadata_map
    return -9999 if is_finished else np.nan


def fetch(row) -> np.ndarray | None:
    url = URL.format(row.photo, row.extension).replace("large", "original")
    request = urllib.request.Request(url, headers={"User-Agent": "beaker-tools/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            data = np.frombuffer(response.read(), np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR_RGB)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("models", type=Path, nargs="+")
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    table = pd.read_parquet(args.photos)
    sessions = {}
    for path in args.models:
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = args.threads
        sessions[path.name] = onnxruntime.InferenceSession(
            path, options, providers=["CPUExecutionProvider"]
        )
    facts = next(iter(sessions.values())).get_modelmeta().custom_metadata_map
    nowhere = {name: unknown(session) for name, session in sessions.items()}
    found = {name: {"plain": [], "place": [], "ms": []} for name in sessions}
    kept = []
    with ThreadPoolExecutor(4) as pool:
        for row, photo in zip(
            table.itertuples(), pool.map(fetch, table.itertuples()), strict=True
        ):
            if photo is None:
                continue
            kept.append(row.label)
            box = np.array([row.x0, row.y0, row.x1, row.y1])
            box = box * photo.shape[1] / row.seen_width
            pixels = crop(photo, box, facts)
            day = np.nan if pd.isna(row.day) else pd.Timestamp(row.day).day_of_year
            here = np.array([[row.lat, row.lon, day]], np.float32)
            for name, session in sessions.items():
                for kind, place in (
                    ("plain", np.full_like(here, np.nan)),
                    ("place", here),
                ):
                    place = np.nan_to_num(place, nan=nowhere[name])
                    started = time.perf_counter()
                    chance = session.run(None, {"photo": pixels, "place": place})[0]
                    found[name]["ms"].append(1000 * (time.perf_counter() - started))
                    found[name][kind].append(chance[0])
    truth = np.array(kept)
    report = {"photos": len(kept), "threads": args.threads}
    first = None
    for name, own in found.items():
        entry = {"ms": round(float(np.median(own["ms"])), 1)}
        for kind in ("plain", "place"):
            chance = np.stack(own[kind])
            entry[f"top1 {kind}"] = round(float((chance.argmax(1) == truth).mean()), 4)
        first = chance if first is None else first
        same = chance.argmax(1) == first.argmax(1)
        entry["same answer as the first file"] = round(float(same.mean()), 4)
        gap = abs(chance.max(1) - first.max(1))
        entry["mean change of the confidence"] = round(float(gap.mean()), 4)
        report[name] = entry
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
