"""Write examples for the test that compares `beaker-animation/src/scene/surfaces.rs` with `stage_of`.

    python examples.py EXAMPLES.json OUT [NAME ...]

EXAMPLES.json has the logits (`surfaces`) and the birds of photos. OUT.png has 40 rows for each of them, with the cells of sky,
water, ground and something else beside each other. A logit is (value - 128) / 16. OUT.json has the birds and what
`stage_of` finds for these logits.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from cells import GRID
from stages import larger, stage_of


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("examples", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("names", nargs="*", help="all if none is given")
    args = parser.parse_args()
    examples = json.loads(args.examples.read_text())
    if args.names:
        by_name = {each["name"]: each for each in examples}
        examples = [by_name[name] for name in args.names]
    rows, expected = [], []
    for each in examples:
        logits = np.array(each["surfaces"]).reshape(-1, GRID, GRID)
        values = np.clip(np.round(logits * 16) + 128, 0, 255).astype("u1")
        rows.append(np.hstack(values))
        logits = torch.from_numpy((values.astype("f4") - 128) / 16)
        expected.append(stage_of(larger(logits[None])[0], each["birds"]))
    cv2.imwrite(str(args.out.with_suffix(".png")), np.vstack(rows))
    args.out.with_suffix(".json").write_text(json.dumps(expected, indent=1) + "\n")


if __name__ == "__main__":
    main()
