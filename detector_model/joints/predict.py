"""Write the joints that a trained head finds, in the form of the labels, for compare.py and draw.py.

    python predict.py DIR FEATURES HEAD.pt OUT --split dev --limit 0.6

This reads no labels. It writes OUT/dev-whole.jsonl from the features of the whole photo, and OUT/dev-close.jsonl from
those of a close-up. Joints whose logit for being visible is below the limit are null.
"""

import argparse
from pathlib import Path

import pandas as pd
import torch
from fit import Views, outputs, said, write
from head import Head, centers


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dir", type=Path)
    parser.add_argument("features", type=Path)
    parser.add_argument("head", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--limit", type=float, default=0.0)
    args = parser.parse_args()
    torch.set_num_threads(2)
    birds = pd.read_parquet(args.dir / "birds.parquet")
    birds = birds[birds.split == args.split]
    views = Views(args.features, args.split, birds, truth={})
    saved = torch.load(args.head)
    known = saved["args"]
    head = Head(views.cells[0].shape[1], known["width"], known["dilations"])
    head.load_state_dict(saved["head"])
    at = centers(views.cells[0].shape[-1], known["room"])
    args.out.mkdir(parents=True, exist_ok=True)
    for view, found in said(*outputs(head, views), views, at, args.limit).items():
        write(args.out / f"{args.split}-{view}.jsonl", found)
        print(f"{view}: {len(found)} of {len(birds)} birds")


if __name__ == "__main__":
    main()
