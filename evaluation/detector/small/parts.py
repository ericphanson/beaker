"""Does the present detector label heads, eyes, beaks and directions better in close-ups than in the whole photo?

    python parts.py --data DIR --checkpoint final.pth

Uses the photos of `teachers.py fetch` that have parts labeled by people: PASCAL-Part, Birdsnap and the validation split
of CUB-200-2011. The close-up is a square around the labeled bird. A second table repeats this with photos that were
shrunk until the bird is as long as 8% of the network's input, which is what a small bird in a large photo looks like.
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "archive" / "detector_v2"))
from model import load, normalise  # noqa: E402

SIDE = 576
LEAST = (0.5, 0.42, 0.36, 0.25)
SMALL = 0.08


def birds(data: Path) -> list[dict]:
    """One bird of each photo: its box, and the center of each labeled part, in pixels."""
    found = []
    pack = pd.read_parquet(data / "train-parts.parquet")
    for r in pack[(pack.split == "dev") & (pack.source == "cub")].itertuples():
        kinds, boxes = np.asarray(r.classes, int), np.reshape(r.boxes, (-1, 4))
        parts = [(int(k), b) for k, b in zip(kinds, boxes, strict=True) if k]
        turned = dict(
            zip(kinds.tolist(), np.asarray(r.orient, float).tolist(), strict=True)
        )
        found.append(
            {
                "id": r.id,
                "set": "cub",
                "bird": boxes[0],
                "parts": parts,
                "turned": turned,
                "whole": False,
            }
        )
    files = pd.read_parquet(HERE.parent / "files.parquet").set_index("id")
    labels = pd.read_parquet(HERE.parent / "labels.parquet")
    for key, rows in labels.groupby("id"):
        p = files.loc[key]
        if (
            p.split != "dev"
            or not (rows.kind > 0).any()
            or p.source not in ("voc07", "voc12", "birdsnap")
        ):
            continue
        boxes = rows[["x0", "y0", "x1", "y1"]].to_numpy(float)
        for bird in rows.bird[rows.kind > 0].unique():
            own = (rows.bird == bird).to_numpy()
            body = boxes[own & (rows.kind == 0).to_numpy()]
            if len(body):
                parts = [
                    (int(k), b)
                    for k, b in zip(rows.kind[own], boxes[own], strict=True)
                    if k
                ]
                name = "birdsnap" if p.source == "birdsnap" else "voc"
                found.append(
                    {
                        "id": key,
                        "set": name,
                        "bird": body[0],
                        "parts": parts,
                        "turned": {},
                        "whole": bool(p.parts_complete),
                    }
                )
    return [p for p in found if (data / "photos" / f"{p['id']}.jpg").exists()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    model = load(args.checkpoint).cuda().eval()
    everything = birds(args.data)
    for small in (False, True):
        rows = []
        for look in ("whole", "close-up"):

            def view(p, small=small, look=look):
                picture = cv2.imread(str(args.data / "photos" / f"{p['id']}.jpg"))[
                    ..., ::-1
                ]
                x0, y0, x1, y1 = p["bird"]
                shrink = 1.0
                if small:  # the photo, as if the bird were a small part of a larger one
                    shrink = min(1.0, SMALL * SIDE * 2 / max(x1 - x0, y1 - y0))
                    picture = cv2.resize(
                        picture,
                        None,
                        fx=shrink,
                        fy=shrink,
                        interpolation=cv2.INTER_AREA,
                    )
                height, width = picture.shape[:2]
                box = np.array([0, 0, width, height], float)
                if look == "close-up":
                    side = 1.25 * max(x1 - x0, y1 - y0) * shrink
                    cx, cy = (x0 + x1) / 2 * shrink, (y0 + y1) / 2 * shrink
                    box = np.array(
                        [cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2]
                    ).clip(0, [width, height] * 2)
                elif (
                    small
                ):  # half as many pixels as the close-up has, on a gray background
                    side = int(max(x1 - x0, y1 - y0) * shrink / SMALL)
                    ground = np.full(
                        (max(side, height), max(side, width), 3), 114, np.uint8
                    )
                    ground[:height, :width] = picture
                    picture, box = (
                        ground,
                        np.array([0, 0, ground.shape[1], ground.shape[0]], float),
                    )
                a, b, c, d = box.round().astype(int)
                part = picture[b:d, a:c]
                shrinks = max(part.shape[:2]) > SIDE
                part = cv2.resize(
                    part,
                    (SIDE, SIDE),
                    interpolation=cv2.INTER_AREA if shrinks else cv2.INTER_LINEAR,
                )
                return part, np.array([a, b, c, d], float) / shrink

            with ThreadPoolExecutor(12) as pool:
                for start in range(0, len(everything), 16):
                    some = everything[start : start + 16]
                    views = list(pool.map(view, some))
                    batch = (
                        torch.from_numpy(np.stack([v for v, _ in views]))
                        .cuda()
                        .permute(0, 3, 1, 2)
                    )
                    with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
                        out = model(normalise(batch))
                    scores = out["pred_logits"].float().sigmoid().cpu().numpy()
                    boxes, turned = (
                        out[k].float().cpu().numpy()
                        for k in ("pred_boxes", "pred_orient")
                    )
                    for k, (p, (_, region)) in enumerate(zip(some, views, strict=True)):
                        rows += judge(p, look, scores[k], boxes[k], turned[k], region)
        table = pd.DataFrame(rows, columns=["look", "set", "what", "value"])
        table["set"] = pd.Categorical(table["set"])
        print(
            "\nbirds as small as 8% of the photo" if small else "\nphotos as they are"
        )
        print(
            table.groupby(["what", "set", "look"], observed=True)
            .value.agg(["mean", "median", "size"])
            .round(3)
            .unstack()
            .to_string()
        )


def judge(p, look, scores, boxes, turned, region) -> list[tuple]:
    size = region[2:] - region[:2]
    places = boxes[:, :2] * size + region[:2]
    rows = []
    x0, y0, x1, y1 = p["bird"]
    inside = ((places >= [x0, y0]) & (places <= [x1, y1])).all(1)
    heads = [b for k, b in p["parts"] if k == 1]
    head = max(heads[0][2:] - heads[0][:2]) if heads else 0.25 * max(x1 - x0, y1 - y0)
    for kind, name in ((1, "head"), (2, "eye"), (3, "beak")):
        wanted = [(b[:2] + b[2:]) / 2 for k, b in p["parts"] if k == kind]
        said = np.flatnonzero(inside & (scores[:, kind] >= LEAST[kind]))
        said = said[np.argsort(-scores[said, kind])][: max(1, len(wanted))]
        near = {1: 0.5, 2: 0.1, 3: 0.25}[kind] * head
        for center in wanted:
            right = len(said) > 0 and np.abs(places[said] - center).max(1).min() <= near
            rows.append((look, p["set"], f"{name} found", float(right)))
        if wanted or p["whole"]:
            for s in said:
                right = any(
                    np.abs(places[s] - center).max() <= near for center in wanted
                )
                rows.append((look, p["set"], f"{name} wrong", float(not right)))
    for kind, name in ((0, "body angle"), (1, "head angle")):
        angle = p["turned"].get(kind, np.nan)
        best = np.argmax(np.where(inside, scores[:, kind], 0))
        if np.isfinite(angle) and scores[best, kind] >= LEAST[kind]:
            dx, dy = turned[best] * size
            rows.append(
                (
                    look,
                    p["set"],
                    name,
                    abs((np.degrees(np.arctan2(dy, dx) - angle) + 180) % 360 - 180),
                )
            )
    return rows


if __name__ == "__main__":
    main()
