"""Label the crops of prepare.py with two large models, and with the outlines that people drew.

    python label.py DIR [--part 0/2] [--drawn] [--not-in OLD]
    python label.py DIR --again OLD

BiRefNet has fine, soft edges, but does not know which object is meant. SAM 2.1 gets the box and finds the right object,
with coarse edges. The label takes its edges from BiRefNet, and the bird from a person's outline or else from SAM. Where
they contradict each other, the label is UNKNOWN and does not count in training, and a crop on which they do not agree
at all is left out. Writes DIR/labels.bin with a PNG for each crop, and DIR/labels.parquet.

BiRefNet misses some of the legs that people have outlined, and `with_legs` puts them back. `--again` does this for the labels
of an earlier run, which needs no GPU. `--drawn` labels only crops with outlines, and `--not-in` leaves out those of an earlier run.
"""

import argparse
import io
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

SOLID, UNKNOWN = 250, 255  # 0 to 250 is the opacity
AGREE = 0.80


class Crops(Dataset):
    def __init__(self, folder: Path, table: pd.DataFrame):
        self.path, self.rows = folder / "crops.bin", table.to_dict("records")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, k: int):
        row = self.rows[k]
        with self.path.open("rb") as file:
            file.seek(row["offset"])
            picture = np.asarray(Image.open(io.BytesIO(file.read(row["size"]))))
            drawn = file.read(row["outline"])
        return torch.from_numpy(picture.copy()), torch.from_numpy(row["box"].copy()), k, drawn


def together(batch):
    pictures, boxes, numbers, drawn = zip(*batch)
    return torch.stack(pictures), torch.stack(boxes), numbers, drawn


def disk(reach: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))


def iou(one: np.ndarray, other: np.ndarray) -> float:
    return float((one & other).sum() / max((one | other).sum(), 1))


def read(png: bytes) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(png, np.uint8), 0)


def work(edges: np.ndarray, sam: np.ndarray, drawn: bytes, row: dict, reach: int):
    """The label of a crop as PNG, and facts about it."""
    person = read(drawn) > 127 if drawn else None
    label, facts = merge(edges, sam, person, row["box"], reach)
    return finished(label, person, row, facts)


def work_again(row: dict):
    """The same for a label of an earlier run."""
    with open(row["crops"], "rb") as file:
        file.seek(row["offset"] + row["size"])
        drawn = file.read(row["outline"])
    with open(row["old"], "rb") as file:
        file.seek(row["at"])
        label = read(file.read(row["length"]))
    facts = {k: row[k] for k in ("area", "agree", "sam", "all")}
    return finished(label, read(drawn) > 127 if drawn else None, row, facts)


def finished(label: np.ndarray, person: np.ndarray | None, row: dict, facts: dict):
    label, more = with_legs(label, person, row["box"], row["view"])
    area = max(((label > SOLID // 2) & (label < UNKNOWN)).sum(), 1)
    facts |= more | dict(unknown=float((label == UNKNOWN).sum() / area))
    return cv2.imencode(".png", label, [cv2.IMWRITE_PNG_COMPRESSION, 4])[1].tobytes(), facts


def merge(edges: np.ndarray, sam: np.ndarray, person: np.ndarray | None, box, reach: int):
    """The label, and how well the three agree. `edges` and `sam` have values from 0 to 255."""
    a, s = edges > 127, sam > 127
    bird = s if person is None else person
    area = int(bird.sum())
    near = cv2.dilate(bird.astype(np.uint8), disk(reach)) > 0
    core = cv2.erode(bird.astype(np.uint8), disk(reach)) > 0
    clean = a & near
    facts = dict(area=area / bird.size, agree=iou(clean, bird), sam=iou(s, bird), all=iou(a, bird))
    label = (edges.astype(np.float32) * (SOLID / 255)).round().astype(np.uint8)
    holes = core & ~a
    label[holes] = UNKNOWN if person is None else np.where(s, SOLID, UNKNOWN)[holes]
    if facts["agree"] < 0.9:  # the edges are not to be trusted either, unless they are close to the outline
        thin = cv2.erode(bird.astype(np.uint8), disk(3)) > 0
        wide = cv2.dilate(bird.astype(np.uint8), disk(3)) > 0
        label[(near & ~core) & ((thin & ~a) | (~wide & a))] = UNKNOWN
    beyond = a & ~near
    label[~near] = 0
    if beyond.any() and area:
        # Legs and the tips of feathers are often missing in the outline. Larger pieces are something else.
        high, wide = bird.shape
        rows, columns = np.ogrid[:high, :wide]
        slack = 0.02
        within = (
            (columns >= (box[0] - slack) * wide) & (columns <= (box[2] + slack) * wide)
            & (rows >= (box[1] - slack) * high) & (rows <= (box[3] + slack) * high)
        )  # fmt: skip
        count, numbers, stats, _ = cv2.connectedComponentsWithStats(beyond.astype(np.uint8))
        sizes = stats[:, cv2.CC_STAT_AREA] / area
        small, medium = sizes < 0.015, sizes < 0.05
        small[0] = medium[0] = False
        soft = cv2.dilate((small[numbers]).astype(np.uint8), disk(3)) > 0
        keep = within & soft & ~near
        label[keep] = (edges[keep] * (SOLID / 255)).round().astype(np.uint8)
        label[within & medium[numbers] & ~small[numbers]] = UNKNOWN
        if person is not None:
            label[beyond & s & ~keep] = UNKNOWN
    return label, facts


def thin_parts(shape: np.ndarray, view, length: float, width: float = 0.04, least: float = 0.04) -> np.ndarray:
    """What an opening with a disk of `width` removes, where it stands out by `least` of the bird's length: legs, beaks and
    tails. The same as in models/cutout/evaluation/thin.py. The view is not squeezed for this, so that thin means the same in both
    directions."""
    wide, high = view[2] - view[0], view[3] - view[1]
    scale = shape.shape[0] / max(wide, high)
    size = (max(round(wide * scale), 8), max(round(high * scale), 8))
    whole = cv2.resize(shape.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    solid = cv2.morphologyEx(whole, cv2.MORPH_OPEN, disk(max(int(width * length) // 2, 1)))
    if not solid.any():
        return np.zeros(shape.shape, bool)
    away = cv2.distanceTransform(1 - solid, cv2.DIST_L2, 5)
    count, numbers = cv2.connectedComponents(((whole > 0) & (solid == 0)).astype(np.uint8))
    farthest = np.zeros(count)
    np.maximum.at(farthest, numbers.ravel(), away.ravel())
    keep = farthest >= least * length
    keep[0] = False
    parts = keep[numbers].astype(np.uint8)
    return (cv2.resize(parts, shape.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0) & shape


def with_legs(label: np.ndarray, person: np.ndarray | None, box, view):
    """The label with the legs of a person's outline that BiRefNet has missed, and how much of the bird is thin."""
    found = (label > SOLID // 2) & (label < UNKNOWN)
    bird = found if person is None else person
    area = max(int(bird.sum()), 1)
    sides = np.array([view[2] - view[0], view[3] - view[1]] * 2, np.float32)
    corners = np.asarray(box) * sides * (label.shape[0] / sides.max())
    length = max(corners[2] - corners[0], corners[3] - corners[1])
    parts = thin_parts(bird, view, length)
    facts = dict(thin=float(parts.sum() / area), added=0.0)
    if person is None or not parts.any():
        return label, facts
    # Outlines are often wider than the leg, so only what is farther from BiRefNet's shape than a leg is wide is missing
    away = cv2.distanceTransform((~found).astype(np.uint8), cv2.DIST_L2, 5)
    missed = parts & (away > 0.02 * length)
    ring = cv2.dilate(missed.astype(np.uint8), disk(4)) > 0
    label = label.copy()
    label[(ring | parts) & (away > 2)] = UNKNOWN
    # In the upper half it is more often a twig
    legs = missed & (cv2.erode(person.astype(np.uint8), disk(1)) > 0)
    legs[: int((box[1] + box[3]) / 2 * len(label))] = False
    label[legs] = SOLID
    return label, facts | dict(added=float(legs.sum() / area))


def chosen(table: pd.DataFrame, count: int) -> pd.DataFrame:
    """All crops with an outline, and as many of the others, more often large birds, which have finer edges."""
    rng = np.random.default_rng(0)
    others = table[~table["drawn"]]
    weight = (others["side"] / 250).clip(0.35, 3).to_numpy()
    more = min(count - int(table["drawn"].sum()), len(others))
    picked = rng.choice(others.index, more, replace=False, p=weight / weight.sum())
    table = table.loc[np.concatenate([table.index[table["drawn"]], picked])]
    return table.loc[rng.permutation(table.index)]


def earlier(folder: Path) -> pd.DataFrame:
    """The labels of an earlier run, by crop."""
    tables = [
        pd.read_parquet(path).assign(old=str(path.with_suffix(".bin")))
        for path in sorted(folder.glob("labels*.parquet"))
    ]
    return pd.concat(tables).drop_duplicates("crop").set_index("crop")


def again(args):
    table = pd.read_parquet(args.folder / "crops.parquet").join(earlier(args.again), how="inner")
    table = table.assign(crops=str(args.folder / "crops.bin"))[: args.limit]
    rows = []
    with (args.folder / "labels-again.bin").open("wb") as out, ProcessPoolExecutor(args.jobs) as pool:
        jobs = pool.map(work_again, table.to_dict("records"), chunksize=16)
        for crop, (png, facts) in zip(table.index, jobs):
            rows.append(dict(crop=int(crop), at=out.tell(), length=len(png)) | facts)
            out.write(png)
    pd.DataFrame(rows).to_parquet(args.folder / "labels-again.parquet")
    print("done", len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--part", default="0/1")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--count", type=int, default=85_000)
    parser.add_argument("--drawn", action="store_true", help="only crops that people have outlined")
    parser.add_argument("--not-in", type=Path, help="without the crops of an earlier run in this folder")
    parser.add_argument("--again", type=Path, help="repair the labels of an earlier run in this folder")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.again:
        return again(args)
    from teachers import birefnet, sam

    part, parts = map(int, args.part.split("/"))
    table = pd.read_parquet(args.folder / "crops.parquet")
    if args.not_in:
        table = table.drop(earlier(args.not_in).index)
    if args.drawn:
        table = table[table["drawn"]].sample(frac=1, random_state=0)
    else:
        table = chosen(table, args.count)
    table = table.iloc[part::parts][: args.limit]
    find_edges, find_bird = birefnet("ZhengPeng7/BiRefNet"), sam("facebook/sam2.1-hiera-large")
    loader = DataLoader(
        Crops(args.folder, table), args.batch, num_workers=4, collate_fn=together, pin_memory=True
    )
    name = f"labels-{part}" if parts > 1 else "labels"
    rows, waiting = [], []
    with (args.folder / f"{name}.bin").open("wb") as out, ProcessPoolExecutor(args.jobs) as pool:

        def collect(least: int):
            while len(waiting) > least:
                k, future = waiting.pop(0)
                png, facts = future.result()
                rows.append(dict(crop=int(table.index[k]), at=out.tell(), length=len(png)) | facts)
                out.write(png)
                if len(rows) % 2000 == 0:
                    out.flush()
                    pd.DataFrame(rows).to_parquet(args.folder / f"{name}.parquet")
                    print(len(rows), "of", len(table), flush=True)

        for pictures, boxes, numbers, drawn in loader:
            pictures, boxes = pictures.cuda(non_blocking=True), boxes.cuda()
            maps = [
                (find(pictures, boxes).float() * 255).round().byte().cpu().numpy()
                for find in (find_edges, find_bird)
            ]
            for edges, bird, k, lines in zip(*maps, numbers, drawn):
                row = table.iloc[k]
                # An outline of COCO is a few pixels of the photo off
                scale = 1024 / max(row["view"][2] - row["view"][0], 1)
                reach = int(np.clip(3 * scale, 10, 40)) if row["source"] == "coco-bird" else 10
                waiting.append((k, pool.submit(work, edges, bird, lines, row.to_dict(), reach)))
            collect(20 * args.batch)
        collect(0)
    pd.DataFrame(rows).to_parquet(args.folder / f"{name}.parquet")
    print("done", len(rows))


if __name__ == "__main__":
    main()
