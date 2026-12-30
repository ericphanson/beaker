"""Run a finished model with the pose and habitat outputs on photos, and store all its answers.

python -I answers.py --model bird-orientation-detector-v2.1.0.onnx --photos DIR --out answers.npz
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).parents[2] / "archive" / "detector_v2"))
from features import SUFFIXES, corners, network_input, session  # noqa: E402

OUTPUTS = ("boxes", "logits", "pose", "habitat")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--photos", type=Path, nargs="+", required=True)
    parser.add_argument("--only", type=Path, help="a list of names without suffix")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=1, help="photos at a time")
    args = parser.parse_args()
    photos = sorted(
        p for d in args.photos for p in d.iterdir() if p.suffix.lower() in SUFFIXES
    )
    if args.only:
        names = set(args.only.read_text().split())
        photos = [p for p in photos if p.stem in names]
    model = session(args.model, args.threads)
    outputs = [o for o in OUTPUTS if o in {x.name for x in model.get_outputs()}]

    def answer(path: Path) -> dict[str, np.ndarray]:
        with Image.open(path) as photo:
            pixels = network_input(ImageOps.exif_transpose(photo))
        found = dict(zip(outputs, model.run(outputs, {"photo": pixels}), strict=True))
        found = {name: value[0] for name, value in found.items()}
        found["boxes"] = corners(found["boxes"])
        found["scores"] = 1 / (1 + np.exp(-found.pop("logits")[:, 0]))
        return found

    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(answer, photos))
    names = np.array([p.stem for p in photos])
    np.savez(
        args.out, photo=names, **{k: np.stack([r[k] for r in rows]) for k in rows[0]}
    )
    print(f"{len(photos)} photos")


if __name__ == "__main__":
    main()
