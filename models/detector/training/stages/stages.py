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
from bands import GROUND, KINDS, REST, WATER, bands, boxes_of, horizon_of
from fit import Cells, load, logits_of
from score import TOO_LARGE, largest, means, scores

# Cells of water and ground count only if the head is this certain. High grass is the most common reason why it isn't.
SURE = 0.8
# A band of ground continues toward the camera where the head is only this certain, as on a meadow that gets rougher.
LIKELY = 0.5
# The map is drawn larger before the bands are read from it, because a cell has 2.5% of the height.
SIDE = 160


def larger(logits: torch.Tensor) -> np.ndarray:
    """The chances of the kinds on 160 x 160 cells."""
    size = (SIDE, SIDE)
    grown = F.interpolate(logits, size=size, mode="bilinear", align_corners=False)
    return grown.softmax(1).numpy()


def stage_of(chances: np.ndarray, boxes: list, sure: float = SURE) -> dict:
    kinds = chances.argmax(0).astype("u1")
    horizon = horizon_of(kinds, boxes)
    likely = np.where(chances.max(0) >= LIKELY, kinds, REST)
    surface = (kinds == WATER) | (kinds == GROUND)
    kinds[surface & (chances.max(0) < sure)] = REST
    found = bands(kinds, boxes, -1.0 if horizon is None else horizon, likely)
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
    parser.add_argument("--score", type=Path, help="score.json of score.py")
    parser.add_argument("--sure", type=float, default=SURE)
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
    score_of = {}
    if args.score:
        weights = np.array(json.loads(args.score.read_text())["weights"])
        score_of = {
            name: round(float(scores(value, weights)), 4)
            * (largest(boxes_of(records[name])) < TOO_LARGE)
            for name, value in means(args.cells, args.split).items()
        }
    maps, stages = larger(logits_of(load(args.head, cells), cells)), []
    for name, chances in zip(names, maps):
        record = records[name]
        found = stage_of(chances, boxes_of(record), args.sure)
        habitat = (record.get("habitat") or {}).get("name")
        stages.append(
            {
                "name": name,
                "ratio": round(record["width"] / record["height"], 4),
                **{key: rounded(value) for key, value in found.items()},
                "habitats": [habitat] if habitat else [],
                **({"score": score_of[name]} if score_of else {}),
            }
        )
    args.out.write_text(json.dumps(stages, indent=1) + "\n")
    maps = maps.argmax(1).astype("u1")
    np.save(args.out.with_suffix(".npy"), maps)
    print(
        len(stages),
        "photos,",
        *(f"{kind} {(maps == k).mean():.2f}" for k, kind in enumerate(KINDS)),
    )


if __name__ == "__main__":
    main()
