"""Compare models for `beaker cutout` on the validation photos. MODELS.md has the results.

    python models.py --data DATA --boxes BOXES.jsonl [--every 6] NAME...

Every model gets the crops that beaker makes, and its masks go through beaker's rules: this file repeats
beaker/src/cutout.rs. BOXES.jsonl has the birds that beaker found, one photo per line: `id`, `boxes`, and optionally
`heads` with a point for each box. The measures are those of score.py, which also reads the results in DATA/runs/NAME.
The models are in `adapters.py`. This needs a GPU, and the packages in models.sh.
"""

import argparse
import json
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import polars as pl
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import score

MARGIN = 0.25  # of the longer side of the box
AT_EDGE = 0.01
PALE = 0.05  # of the inside of the birds
CLEAR = 64  # pixels; shorter birds are left out of the measure of the outline
cv2.setNumThreads(1)  # there are many processes


def whole(box, width: int, height: int):
    """The pixels that a box covers, as x0, y0, x1, y1."""
    x0, y0 = (max(int(np.floor(v)), 0) for v in box[:2])
    x1, y1 = min(int(np.ceil(box[2])), width), min(int(np.ceil(box[3])), height)
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def view_of(region, width: int, height: int):
    room = max(region[2] - region[0], region[3] - region[1]) * MARGIN
    x0, y0, x1, y1 = region
    return whole((x0 - room, y0 - room, x1 + room, y1 + room), width, height)


def allowed(region, width: int, height: int):
    """The box, up to the edge of the photo if it almost reaches it."""
    room = int(AT_EDGE * max(region[2] - region[0], region[3] - region[1]))
    x0, y0, x1, y1 = region
    return (
        0 if x0 <= room else x0,
        0 if y0 <= room else y0,
        width if x1 + room >= width else x1,
        height if y1 + room >= height else y1,
    )


def join(mask: np.ndarray, view, opacity: np.ndarray, area):
    """Clears what lies outside the box, enlarges the opacity to the crop, and merges it by maximum."""
    x0, y0, x1, y1 = view
    rows, columns = opacity.shape
    x = x0 + (np.arange(columns) + 0.5) / columns * (x1 - x0)
    y = y0 + (np.arange(rows) + 0.5) / rows * (y1 - y0)
    opacity = opacity * ((x >= area[0]) & (x <= area[2]))
    opacity *= ((y >= area[1]) & (y <= area[3]))[:, None]
    picture = Image.fromarray(opacity.astype(np.float32), mode="F")
    large = np.asarray(picture.resize((x1 - x0, y1 - y0), Image.Resampling.BICUBIC))
    alpha = np.round(large.clip(0, 1) * 255).astype(np.uint8)
    np.maximum(mask[y0:y1, x0:x1], alpha, out=mask[y0:y1, x0:x1])


def coarse(photo: Image.Image, view, most: int):
    """The size at which a mask is refined, and the crop in this size."""
    width, height = view[2] - view[0], view[3] - view[1]
    scale = min(1, most / max(width, height))
    size = max(round(width * scale), 1), max(round(height * scale), 1)
    guide = photo.resize(size, Image.Resampling.BILINEAR, box=view)
    return size, np.asarray(guide).astype(np.float32) / 255


def sharpened(photo: Image.Image, view, opacity: np.ndarray, steeper=3.0, more=0.0):
    """Enlarges the logits instead of the opacity, and makes them steeper. This removes haze and narrows soft edges."""
    size, _ = coarse(photo, view, 1536)
    opacity = opacity.astype(np.float32).clip(1e-4, 1 - 1e-4)
    logits = np.log(opacity / (1 - opacity)).clip(-6, 6)
    grows = size[0] >= logits.shape[1]
    how = cv2.INTER_CUBIC if grows else cv2.INTER_AREA
    logits = cv2.resize(logits, size, interpolation=how) + more
    return 1 / (1 + np.exp(-steeper * logits))


def filtered(photo: Image.Image, view, opacity: np.ndarray):
    """Moves the edges of a coarse mask to those of the photo with a guided filter (He et al., 2010)."""
    size, guide = coarse(photo, view, 1024)
    mask = cv2.resize(opacity.astype(np.float32), size, interpolation=cv2.INTER_CUBIC)
    # About the width of a cell of a mask with 100 cells on a side
    radius = max(round(max(size) / 100), 2)
    fine = cv2.ximgproc.guidedFilter(guide, mask, radius, 1e-4)
    # The filter blurs where the photo has no edge
    return (1.5 * (fine - 0.5) + 0.5).clip(0, 1)


def matted(photo: Image.Image, view, opacity: np.ndarray, most: int = 640):
    """Computes the opacity again near the outline, by closed-form matting (Levin et al., 2008)."""
    from pymatting import estimate_alpha_cf

    size, guide = coarse(photo, view, most)
    known = trimap(cv2.resize(opacity.astype(np.float32), size))
    if not (known == 0).any() or not (known == 1).any() or not (known == 0.5).any():
        return opacity
    try:
        return estimate_alpha_cf(guide.astype(np.float64), known.astype(np.float64))
    except (ValueError, RuntimeError):
        return opacity


def trimap(opacity: np.ndarray) -> np.ndarray:
    """0, 1, and 0.5 within 1.5% of the crop's side of the outline."""
    reach = max(round(0.015 * max(opacity.shape)), 2)
    circle = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2)
    seen = (opacity >= 0.5).astype(np.uint8)
    inner, outer = cv2.erode(seen, circle), cv2.dilate(seen, circle)
    return np.where(inner > 0, 1.0, np.where(outer > 0, 0.5, 0.0)).astype(np.float32)


REFINE = {
    "sharp": sharpened,
    # EdgeTAM is less sure of what it sees, and leaves holes in the birds
    "filled": partial(sharpened, steeper=6, more=0.5),
    "guided": filtered,
    "closed-form": matted,
}


class Photos(Dataset):
    def __init__(self, data: Path, found: dict, every: int, side: int, pad: bool):
        files = score.listed("dev").filter(pl.col("birds") > 0)
        rejected = pl.read_csv(score.HERE / "checks" / "dev.csv").filter("rejected")
        files = files.filter(~pl.col("id").is_in(rejected["id"].implode()))
        photos = score.photo_paths(data / "dev" / "photos")
        self.full = {row["id"]: row for row in files.to_dicts()}
        self.rows = [
            row | dict(path=photos[row["id"]], small=False)
            for row in files.sort("source", "id").to_dicts()[::every]
        ]
        # Photos whose true opacity at the edges is known
        for path in sorted((data / "small" / "dev" / "photos").iterdir()):
            if path.stem in self.full:
                self.rows.append(dict(id=path.stem, path=path, small=True))
        self.found, self.side, self.pad = found, side, pad

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index: int):
        row, side = self.rows[index], self.side
        photo = Image.open(row["path"]).convert("RGB")
        width, height = photo.size
        found = self.found.get(row["id"], dict(boxes=[]))
        ratio = width / self.full[row["id"]]["width"] if row["small"] else 1
        boxes = [[v * ratio for v in box[:4]] for box in found["boxes"]]
        heads = found.get("heads") or [None] * len(boxes)
        regions, views, pictures, hints = [], [], [], []
        for box, head in zip(boxes, heads):
            region = whole(box, width, height)
            view = region and view_of(region, width, height)
            if not view:
                continue
            w, h = view[2] - view[0], view[3] - view[1]
            fit = side / max(w, h)
            size = (round(w * fit), round(h * fit)) if self.pad else (side, side)
            size = max(size[0], 1), max(size[1], 1)
            picture = np.zeros((side, side, 3), np.uint8)
            picture[: size[1], : size[0]] = np.asarray(
                photo.resize(size, Image.Resampling.BILINEAR, box=view)
            )

            def inside(x, y):
                return (
                    (x - view[0]) / w * size[0] / side,
                    (y - view[1]) / h * size[1] / side,
                )

            hint = dict(size=size, box=[*inside(*box[:2]), *inside(*box[2:])])
            hint["head"] = inside(*(v * ratio for v in head)) if head else None
            regions.append(region)
            views.append(view)
            pictures.append(picture)
            hints.append(hint)
        shape = (0, side, side, 3)
        pictures = np.stack(pictures) if pictures else np.zeros(shape, np.uint8)
        about = dict(size=photo.size, regions=regions, views=views, boxes=boxes)
        return index, torch.from_numpy(pictures), hints, about


def outlines(label: np.ndarray, mask: np.ndarray) -> dict:
    """`outline` is the fraction of the band around the outlines on which mask and label disagree, and `pale` the
    fraction of the birds inside of the band with an opacity below 90%. Only for birds that were found."""
    seen, wrong, area, pale, inner = mask >= 127.5, 0, 0, 0, 0
    for number in set(np.unique(label).tolist()) - {0, score.BOX_ONLY, score.OPEN}:
        x0, y0, x1, y1 = score.box_of(label == number)
        length = max(x1 - x0, y1 - y0)
        if length < CLEAR:
            continue
        band = max(score.LEAST_BAND, round(score.BAND * length))
        room = band + 1
        window = np.s_[max(y0 - room, 0) : y1 + room, max(x0 - room, 0) : x1 + room]
        shape = (label[window] == number).astype(np.uint8)
        if seen[window][shape > 0].mean() < 0.5:
            continue
        apart = cv2.distanceTransform(shape, cv2.DIST_L2, 5)
        apart += cv2.distanceTransform(1 - shape, cv2.DIST_L2, 5)
        near = (apart <= band) & ((label[window] == number) | (label[window] == 0))
        area += int(near.sum())
        wrong += int((near & (seen[window] != (shape > 0))).sum())
        inside = (apart > band) & (shape > 0)
        inner += int(inside.sum())
        pale += int((inside & (mask[window] < 0.9 * 255)).sum())
    return dict(
        outline=wrong / area if area else None, pale=pale / inner if inner else None
    )


def judge(row: dict, data: Path, about: dict, maps, refine: str | None, keep):
    width, height = about["size"]
    mask = np.zeros((height, width), np.uint8)
    photo = Image.open(row["path"]).convert("RGB") if refine else None
    for region, view, opacity in zip(about["regions"], about["views"], maps):
        opacity = opacity.astype(np.float32)
        if refine:
            opacity = REFINE[refine](photo, view, opacity)
        join(mask, view, opacity, allowed(region, width, height))
    if keep:
        keep.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask).save(keep / f"{row['id']}.png", compress_level=1)
    if row["small"]:
        truth = np.load(data / "small" / "dev" / "truth" / f"{row['id']}.npz")
        return dict(id=row["id"], edge=score.edge_error(mask, truth["opacity"]))
    label = score.read(data / "dev" / "labels" / f"{row['id']}.png")
    facts = score.compare(label, mask, row["complete"], about["boxes"])
    facts |= outlines(label, mask)
    return dict(id=row["id"], error=None, detected=len(about["boxes"])) | facts


def evaluate(model, args, names: dict[str, str | None]):
    """`names` lists the variants, and how the mask is refined in each."""
    dataset = Photos(args.data, args.found, args.every, model.side, model.pad)
    loader = DataLoader(
        dataset, batch_size=None, num_workers=args.jobs, prefetch_factor=4
    )
    results = {name: ([], []) for name in names}
    folders = {name: args.data / "runs" / name / "dev" for name in names}
    waiting = []

    def collect(least: int):
        while len(waiting) > least:
            name, small, future = waiting.pop(0)
            results[name][small].append(future.result())

    with ProcessPoolExecutor(args.jobs) as pool:
        for index, pictures, hints, about in loader:
            row, maps = dataset.rows[index], []
            for start in range(0, len(pictures), model.batch):
                some = slice(start, start + model.batch)
                found = model(pictures[some].cuda(), hints[some])
                for map_, hint in zip(found, hints[some]):
                    if model.pad:
                        w, h = (v / model.side for v in hint["size"])
                        rows, columns = map_.shape
                        map_ = map_[: round(h * rows) or 1, : round(w * columns) or 1]
                    maps.append(map_.astype(np.float16))
            for name, refine in names.items():
                folder = folders[name] / ("small" if row["small"] else ".") / "masks"
                keep = folder if args.masks else None
                task = pool.submit(judge, row, args.data, about, maps, refine, keep)
                waiting.append((name, row["small"], task))
            collect(64)
        collect(0)
    for name, (facts, edges) in results.items():
        folders[name].mkdir(parents=True, exist_ok=True)
        pl.DataFrame(facts, infer_schema_length=None).write_parquet(
            folders[name] / "facts.parquet"
        )
        pl.DataFrame(edges).write_parquet(folders[name] / "edges.parquet")


def summary(data: Path, name: str) -> dict:
    facts = score.load(data, ["dev"], name, "facts")
    edges = pl.read_parquet(data / "runs" / name / "dev" / "edges.parquet")
    failed = score.spoiled(facts)
    return dict(
        n=len(facts),
        failed=100 * failed.mean(),
        lost=100 * (facts["lost"] > score.SPOILED).mean(),
        stray=100 * (facts["stray"].fill_null(0) > score.SPOILED).mean(),
        gone=100 * (facts["gone"] > 0).mean(),
        detected=100 * failed[(facts["gone_unseen"] == 0).to_numpy()].mean(),
        outline=100 * facts["outline"].mean(),
        hazy=100 * (facts["haze"] > score.HAZY).mean(),
        pale=100 * (facts["pale"] > PALE).mean(),
        edge=100 * edges["edge"].fill_nan(None).mean(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--boxes", type=Path, required=True)
    parser.add_argument("--every", type=int, default=1, help="only every nth photo")
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--masks", action="store_true", help="save the masks")
    parser.add_argument("--refine", nargs="*", default=[], choices=REFINE)
    parser.add_argument("--suffix", default="", help="added to the names of results")
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    args.found = {row["id"]: row for row in score.jsonl(args.boxes)}
    from adapters import load

    for name in args.models:
        start = time.time()
        try:
            model = load(name)
            names = {name + args.suffix: None}
            names |= {f"{name}+{how}{args.suffix}": how for how in args.refine}
            evaluate(model, args, names)
        except Exception:  # one model that does not work should not stop the others
            print(f"{name}: failed\n{traceback.format_exc()[-900:]}", flush=True)
            continue
        finally:
            model = None
            torch.cuda.empty_cache()
        for each in names:
            numbers = summary(args.data, each)
            line = "  ".join(f"{k} {v:.4g}" for k, v in numbers.items())
            print(f"{each}: {line}  ({time.time() - start:.0f} s)", flush=True)
            with (args.data / "runs" / "summary.jsonl").open("a") as file:
                about = dict(name=each, every=args.every)
                print(json.dumps(about | numbers), file=file)


if __name__ == "__main__":
    main()
