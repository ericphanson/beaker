"""The bands, the rough horizon and the score of photos, from a trained head and the stored cells.

    python stages.py CELLS SPLIT HEAD.pt [--birds BIRDS.jsonl] --out stages.json

CELLS has the cells of the split from cells.py, and BIRDS.jsonl is the output of `beaker detect --json` for the same photos. The
stages have the names of `Stage` in `beaker-animation/src/scene/stage.rs`.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from bands import KINDS, bands, boxes_of, horizon_of
from fit import Cells, logits_of
from head import Head
from score import numbers

# The map is drawn larger before the bands are read from it, because a cell has 2.5% of the height.
SIDE = 160


def load(path: Path, cells: Cells) -> Head:
    saved = torch.load(path)
    known, sizes = saved["args"], (cells.fine.shape[1], cells.coarse.shape[1])
    head = Head(*sizes, known["width"], known["dilations"])
    head.load_state_dict(saved["head"])
    return head.eval()


def larger(logits: torch.Tensor) -> np.ndarray:
    """The kinds on 160 x 160 cells."""
    size = (SIDE, SIDE)
    grown = F.interpolate(logits, size=size, mode="bilinear", align_corners=False)
    return grown.argmax(1).numpy().astype("u1")


def stage_of(kinds: np.ndarray, boxes: list) -> dict:
    horizon = horizon_of(kinds, boxes)
    found = bands(kinds, boxes, -1.0 if horizon is None else horizon)
    return found | {"horizon": horizon, "birds": boxes}


def rounded(value):
    return None if value is None else np.round(value, 3).tolist()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("cells", type=Path)
    parser.add_argument("split")
    parser.add_argument("head", type=Path)
    parser.add_argument("--birds", type=Path, help="none if not given")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cells = Cells(args.cells, args.split)
    listed = pd.read_parquet(args.cells / f"{args.split}.parquet")
    names = listed.photo
    if args.birds:
        records = [json.loads(line) for line in args.birds.open()]
        records = {Path(record["photo"]).stem: record for record in records}
    else:
        records = {
            row.photo: {"width": row.width, "height": row.height, "birds": []}
            for row in listed.itertuples()
        }
    maps, stages = larger(logits_of(load(args.head, cells), cells)), []
    for name, kinds in zip(names, maps):
        record = records[name]
        found = stage_of(kinds, boxes_of(record))
        habitat = (record.get("habitat") or {}).get("name")
        stages.append(
            {
                "name": name,
                "ratio": round(record["width"] / record["height"], 4),
                **{key: rounded(value) for key, value in found.items()},
                "habitats": [habitat] if habitat else [],
                "numbers": numbers(kinds, found),
            }
        )
    args.out.write_text(json.dumps(stages, indent=1) + "\n")
    np.save(args.out.with_suffix(".npy"), maps)
    print(
        len(stages),
        "photos,",
        *(f"{kind} {(maps == k).mean():.2f}" for k, kind in enumerate(KINDS)),
    )


if __name__ == "__main__":
    main()
