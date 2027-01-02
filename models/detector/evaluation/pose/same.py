"""Check that a detector with more outputs still gives the old ones bit for bit, and what the new ones cost.

    python -I same.py --old v2.0.0.onnx --new v2.1.0.onnx --photos DIR [--count 200] [--threads 4]

Both models look at each photo in turn, the first one alternating. The time is that of the network alone.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).parents[4] / "archive" / "detector_v2"))
from features import SUFFIXES, network_input, session  # noqa: E402

OUTPUTS = ["boxes", "logits", "directions"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    photos = sorted(p for p in args.photos.iterdir() if p.suffix.lower() in SUFFIXES)
    chance = np.random.default_rng(0)
    photos = [photos[i] for i in chance.permutation(len(photos))[: args.count]]
    models = [session(path, args.threads) for path in (args.old, args.new)]
    names = [[o.name for o in model.get_outputs()] for model in models]
    print("outputs:", *names)

    same, times = 0, np.zeros((len(photos), 2))
    for k, path in enumerate(photos):
        with Image.open(path) as photo:
            pixels = network_input(ImageOps.exif_transpose(photo))
        found, spent = [None, None], np.zeros((args.rounds, 2))
        for r in range(args.rounds):
            for m in (0, 1) if (k + r) % 2 else (1, 0):
                start = time.perf_counter()
                found[m] = models[m].run(None, {"photo": pixels})
                spent[r, m] = time.perf_counter() - start
        times[k] = spent.min(0)
        old, new = (
            dict(zip(n, values, strict=True))
            for n, values in zip(names, found, strict=True)
        )
        same += all(old[n].tobytes() == new[n].tobytes() for n in OUTPUTS)
    print(f"bit-identical {', '.join(OUTPUTS)}: {same} of {len(photos)} photos")

    ratio = times[:, 1] / times[:, 0]
    draws = np.median(chance.choice(ratio, (10_000, len(ratio))), 1)
    low, high = np.percentile(draws, [2.5, 97.5]) - 1
    print(
        f"{np.median(times[:, 0]) * 1e3:.1f} ms and {np.median(times[:, 1]) * 1e3:.1f} ms; "
        f"the same photo takes {np.median(ratio) - 1:+.2%} [{low:+.2%}, {high:+.2%}] with {args.threads} threads"
    )


if __name__ == "__main__":
    main()
