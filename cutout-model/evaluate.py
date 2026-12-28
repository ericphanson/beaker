"""Run cutout models on the photos of evaluation/cutout, with the boxes that beaker detected.

    python evaluate.py --data DATA --boxes BOXES.jsonl MODEL [MODEL ...] [--part dev] [--every 4]

DATA is the folder of evaluation/cutout/score.py. MODEL is a name from teachers.py, or a checkpoint of train.py. The
measures are those of score.py, and the results are saved where `score.py report` finds them, in
DATA/runs/<name>/PART. For a part of the test set, nothing is printed: `score.py report` opens it. Everything but the network runs on the CPU in the same way as in beaker/src/cutout.rs.
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import polars as pl
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import crops

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "evaluation" / "cutout"))
import score  # noqa: E402
from models import REFINE  # noqa: E402


class Photos(Dataset):
    def __init__(self, data: Path, part: str, boxes: dict, every: int, size: int):
        files = score.listed(part).filter(pl.col("birds") > 0)
        rejected = pl.read_csv(score.HERE / "checks" / f"{part}.csv").filter("rejected")
        files = files.filter(~pl.col("id").is_in(rejected["id"].implode()))
        self.rows = files.sort("id").to_dicts()[::every]
        photos = score.photo_paths(data / part / "photos")
        for row in self.rows:
            row |= dict(path=photos[row["id"]], small=False, part=part)
        for path in sorted((data / "small" / part / "photos").iterdir()):
            self.rows.append(dict(id=path.stem, path=path, small=True, complete=True, part=part))
        self.boxes, self.size = boxes, size
        self.full = {row["id"]: row for row in files.to_dicts()}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        photo = Image.open(row["path"]).convert("RGB")
        found = np.array(self.boxes.get(row["id"], [])).reshape(-1, 5)[:, :4]
        if row["small"]:
            full = self.full.get(row["id"])
            found = found * (photo.width / full["width"]) if full else found[:0]
        regions = [crops.whole(box, *photo.size) for box in found]
        regions = [region for region in regions if region]
        views = [crops.view_of(region, *photo.size) for region in regions]
        pictures = [crops.seen(photo, view, self.size) for view in views]
        inner = [crops.inside(r, v) for r, v in zip(regions, views)]
        shape = (0, self.size, self.size, 3)
        pictures = np.stack(pictures) if pictures else np.zeros(shape, np.uint8)
        inner = np.array(inner, np.float32).reshape(-1, 4)
        about = (index, photo.size, regions, views, found.tolist())
        return torch.from_numpy(pictures), torch.from_numpy(inner), about


def judge(row: dict, data: Path, about, maps: np.ndarray, spare: float | None, keep, refine):
    _, (width, height), regions, views, boxes = about
    mask = np.zeros((height, width), np.uint8)
    photo = Image.open(row["path"]).convert("RGB") if refine else None
    for region, view, opacity in zip(regions, views, maps):
        area = None if spare is None else crops.allowed(region, width, height, spare)
        opacity = refine(photo, view, opacity) if refine else opacity
        crops.join(mask, view, opacity.astype(np.float32), area)
    if keep:
        Image.fromarray(mask).save(keep / f"{row['id']}.png", compress_level=1)
    if row["small"]:
        truth = np.load(data / "small" / row["part"] / "truth" / f"{row['id']}.npz")
        facts = score.compare(truth["label"], mask, row["complete"])
        facts.pop("boxes")
        return dict(id=row["id"], edge=score.edge_error(mask, truth["opacity"])) | facts
    label = score.read(data / row["part"] / "labels" / f"{row['id']}.png")
    facts = score.compare(label, mask, row["complete"], boxes)
    fine = row["source"] in ("cod10k", "entityseg", "big") and row["largest"] >= 200
    facts["rim"] = rim(label, mask, row["largest"]) if fine else None
    return dict(id=row["id"], error=None, detected=len(boxes), shown=bool((mask >= 128).any())) | facts


def rim(label: np.ndarray, mask: np.ndarray, length: int) -> float:
    """Mean difference in opacity along the outline, 1% of the bird's length to either side, where the bird is not
    mostly missing. Only for the sources with careful outlines."""
    bird = ((label > 0) & (label < score.BOX_ONLY)).astype(np.uint8)
    if (mask[bird > 0] >= 128).mean() < 0.5:
        return float("nan")
    reach = max(2, round(0.01 * length))
    kernel = np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)
    along = (cv2.dilate(bird, kernel) > 0) & (cv2.erode(bird, kernel) == 0) & (label < score.BOX_ONLY)
    return float(np.abs(mask[along] / 255 - bird[along]).mean())


def evaluate(predict, size: int, args, names: dict[str, float | None]) -> dict:
    """`predict` maps pictures [n, size, size, 3] in 8 bits and boxes [n, 4] to opacities [n, h, w]. `names` lists the
    variants, and how far the bird may reach out of its box in each."""
    dataset = Photos(args.data, args.part, args.found, args.every, size)
    loader = DataLoader(
        dataset, batch_size=None, num_workers=args.jobs, prefetch_factor=4
    )
    waiting, results = [], {name: ([], []) for name in names}
    folders = {name: args.data / "runs" / name / args.part for name in names}
    for folder in folders.values():
        (folder / "masks").mkdir(parents=True, exist_ok=True)
        (folder / "small").mkdir(exist_ok=True)

    def collect(least: int):
        while len(waiting) > least:
            name, small, future = waiting.pop(0)
            results[name][small].append(future.result())

    with ProcessPoolExecutor(args.jobs) as pool:
        for pictures, inner, about in loader:
            maps = [
                predict(some.cuda(), boxes.cuda()).float().cpu().numpy()
                for some, boxes in zip(pictures.split(16), inner.split(16))
                if len(some)
            ]
            maps = np.concatenate(maps).astype(np.float16) if maps else np.zeros((0,))
            row = dataset.rows[about[0]]
            for name, spare in names.items():
                keep = None
                if args.masks:
                    keep = folders[name] / ("small" if row["small"] else "masks")
                task = pool.submit(
                    judge, row, args.data, about, maps, spare, keep, args.refine
                )
                waiting.append((name, row["small"], task))
            collect(64)
        collect(0)
    for name, (facts, edges) in results.items():
        frame = pl.DataFrame(facts, infer_schema_length=None)
        frame.write_parquet(folders[name] / "facts.parquet")
        pl.DataFrame(edges).write_parquet(folders[name] / "edges.parquet")
    if args.part in score.SEALED:
        return {name: {} for name in names}
    return {name: summary(args.data, name) for name in names}


def summary(data: Path, name: str) -> dict:
    facts = score.load(data, ["dev"], name, "facts")
    failed = score.spoiled(facts)
    edges = pl.read_parquet(data / "runs" / name / "dev" / "edges.parquet")
    ours = facts["gone_unseen"].to_numpy() == 0
    out = dict(
        failed=100 * failed.mean(),
        failed_5=100 * score.spoiled(facts, 0.05).mean(),
        seen=100 * failed[ours].mean(),  # where the detector found all birds
        lost=100 * (facts["lost"] > score.SPOILED).mean(),
        stray=100 * (facts["stray"].fill_null(0) > score.SPOILED).mean(),
        gone=100 * (facts["gone"] > 0).mean(),
        hazy=100 * (facts["haze"].fill_null(0) > score.HAZY).mean(),
        edge=edges["edge"].fill_nan(None).drop_nulls().mean(),
        rim=facts["rim"].cast(pl.Float64).fill_nan(None).drop_nulls().mean(),
    )
    for kind, rule in score.SUBGROUPS.items():
        if kind in ("COCONut", "Open Images", "2 birds or more", "something in front"):
            chosen = facts.select(rule.fill_null(False)).to_series().to_numpy()
            out[kind] = 100 * failed[chosen].mean()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--boxes", type=Path, required=True)
    parser.add_argument("--part", choices=score.PARTS, default="dev")
    parser.add_argument("--every", type=int, default=1, help="only every nth photo")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--masks", action="store_true", help="save the masks")
    parser.add_argument("--spare", nargs="*", type=float, default=[0.0])
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    args.found = {row["id"]: row["boxes"] for row in score.jsonl(args.boxes)}
    from teachers import load

    for model in args.models:
        start = time.time()
        predict, size, name = load(model)
        name = name.lower()
        # EdgeTAM leaves haze and holes, and evaluation/cutout/models.py has the remedy for both
        args.refine = REFINE["filled"] if "edgetam" in name else None
        names = {f"{name}-{s}" if s else name: s for s in args.spare}
        for name, numbers in evaluate(predict, size, args, names).items():
            line = "  ".join(f"{k} {v:.3g}" for k, v in numbers.items())
            print(f"{name}: {line}  ({time.time() - start:.0f} s)", flush=True)
            with (args.data / "runs" / "summary.jsonl").open("a") as file:
                print(json.dumps(dict(name=name, every=args.every) | numbers), file=file)


if __name__ == "__main__":
    main()
