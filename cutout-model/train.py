"""Train the cutout model on the crops of prepare.py with the labels of label.py.

    python train.py DIR --out RUN [--encoder NAME] [--samples 2000000] [--share 0.1]

The CPU only decodes and flips; crops, colors and blur are varied on the GPU. RUN/last.pt has the averaged weights.
"""

import argparse
import io
import json
import math
import time
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from label import AGREE, SOLID, UNKNOWN
from model import Cutout

cv2.setNumThreads(1)
MARGIN = 0.25


def table_of(folder: Path) -> pd.DataFrame:
    """The crops worth learning from, with their labels and weights."""
    crops = pd.read_parquet(folder / "crops.parquet")
    labels = []
    for path in sorted(folder.glob("labels*.parquet")):
        labels.append(pd.read_parquet(path).assign(file=path.with_suffix(".bin").name))
    table = crops.join(pd.concat(labels).set_index("crop"), how="inner")
    good = (table["unknown"] < 0.3) & (table["area"] > 0.02)
    good &= table["drawn"] | (table["agree"] >= AGREE)
    # A person's outline that neither model confirms is often of another bird, or wrong
    good &= ~table["drawn"] | (table[["agree", "sam"]].max(axis=1) >= 0.6)
    table = table[good].reset_index(drop=True)
    table["weight"] = 1.0 + 1.0 * table["drawn"] + 1.0 * (table["agree"] < 0.92)
    return table


class Crops(Dataset):
    def __init__(self, folder: Path, table: pd.DataFrame, samples: int):
        self.folder, self.rows, self.samples = folder, table.to_dict("records"), samples
        weight = table["weight"].to_numpy()
        rng = np.random.default_rng(0)
        self.order = rng.choice(len(table), samples, p=weight / weight.sum())

    def __len__(self):
        return self.samples

    def __getitem__(self, turn: int):
        row = self.rows[self.order[turn]]
        with (self.folder / "crops.bin").open("rb") as file:
            file.seek(row["offset"])
            picture = np.asarray(Image.open(io.BytesIO(file.read(row["size"]))))
        with (self.folder / row["file"]).open("rb") as file:
            file.seek(row["at"])
            label = cv2.imdecode(np.frombuffer(file.read(row["length"]), np.uint8), 0)
        box = row["box"].copy()
        size = np.array(row["view"][2:] - row["view"][:2], np.float32)
        return torch.from_numpy(picture.copy()), torch.from_numpy(label), box, size


def vary(pictures, labels, boxes, sizes, size: int):
    """Another view for each crop: as at run time, but with an imprecise box, a margin that varies, and other colors.
    Returns pictures from 0 to 1, opacities, what is known, and boxes, all as fractions of the view."""
    n, device = len(pictures), pictures.device
    rand = lambda *shape: torch.rand(*shape, device=device)  # noqa: E731
    x = pictures.permute(0, 3, 1, 2).float() / 255
    y = labels[:, None].float()
    known, y = (y != UNKNOWN).float(), (y / SOLID).clamp(max=1)
    # Detected boxes are off by a few percent, and now and then by more
    spread = torch.where(rand(n, 1) < 0.15, 0.06, 0.02)
    wide = (boxes[:, 2:] - boxes[:, :2]).repeat(1, 2)
    box = (boxes + torch.randn(n, 4, device=device) * spread * wide).clamp(0, 1)
    box = torch.where((box[:, 2:] - box[:, :2]).min(1, True)[0] > 0.05, box, boxes)
    pixels = box * sizes.repeat(1, 2)
    longer = (pixels[:, 2:] - pixels[:, :2]).max(1, True)[0]
    margin = longer * (MARGIN + 0.05 * torch.randn(n, 1, device=device)).clamp(0.12, 0.4)
    room = margin / sizes
    view = torch.cat([box[:, :2] - room, box[:, 2:] + room], 1).clamp(0, 1)
    # The photo ends somewhere else for some of them, which cuts the bird off
    cut = rand(n) < 0.08
    side, depth = torch.randint(0, 4, (n,), device=device), 0.3 * rand(n)
    for k in range(4):
        chosen = cut & (side == k)
        length = box[:, (k + 2) % 4] - box[:, k]
        ends = box[:, k] + depth * length
        view[:, k] = torch.where(chosen, ends, view[:, k])
        box[:, k] = torch.where(chosen, ends, box[:, k])
    start, end = view[:, :2], view[:, 2:]
    flip = torch.where(rand(n, 1) < 0.5, -1.0, 1.0)
    place = (torch.arange(size, device=device) + 0.5) / size * 2 - 1
    grid = torch.stack(torch.meshgrid(place, place, indexing="xy"), -1)[None].repeat(n, 1, 1, 1)
    grid[..., 0] *= flip[:, :, None]
    grid = grid * (end - start)[:, None, None] + (end + start - 1)[:, None, None]
    look = lambda z: F.grid_sample(z, grid, align_corners=False, padding_mode="border")  # noqa: E731
    x, y, known = look(x), look(y), (look(known) > 0.99).float()
    inner = (box - start.repeat(1, 2)) / (end - start).repeat(1, 2)
    left, top, right, bottom = inner.split(1, 1)
    turned = flip < 0
    inner = torch.cat(
        [torch.where(turned, 1 - right, left), top, torch.where(turned, 1 - left, right), bottom], 1
    )
    # Colors, light, and pictures that are blurred, small or noisy
    shape = (n, 1, 1, 1)
    x = x.clamp(1e-4, 1) ** torch.exp(0.35 * torch.randn(shape, device=device))
    x = x * torch.exp(0.08 * torch.randn(n, 3, 1, 1, device=device))
    mean = x.mean((1, 2, 3), True)
    x = (x - mean) * torch.exp(0.2 * torch.randn(shape, device=device)) + mean
    gray = x.mean(1, True)
    x = gray + (x - gray) * torch.where(rand(shape) < 0.05, 0.0, (1 + 0.3 * torch.randn(shape, device=device)).clamp(0, 2))
    if rand(1) < 0.3:
        small = int(size / (1.5 + 6 * float(rand(1)) ** 2))
        chosen = rand(shape) < 0.5
        less = F.interpolate(x, (small, small), mode="area")
        x = torch.where(chosen, F.interpolate(less, (size, size), mode="bilinear"), x)
    noise = torch.randn_like(x[:, :1]) * 0.7 + torch.randn_like(x) * 0.5
    x = x + noise * 0.04 * rand(shape) ** 2 * (rand(shape) < 0.4)
    return x.clamp(0, 1), y, known, inner


def loss_of(logits, coarse, y, known):
    """Cross-entropy with more weight along the edges, the overlap, and the shape of the soft edges."""
    logits, found = logits.float(), logits.float().sigmoid()
    soft = ((y > 0.02) & (y < 0.98)).float()
    small = F.max_pool2d(soft, 4)
    along = F.interpolate(F.max_pool2d(small, 5, 1, 2), size=y.shape[-2:])
    weight = known * (1 + 4 * along)
    cross = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    cross = (cross * weight).sum((1, 2, 3)) / weight.sum((1, 2, 3)).clamp(min=1)
    both, either = (found * y * known).sum((1, 2, 3)), ((found + y) * known).sum((1, 2, 3))
    overlap = 1 - (both + 1) / (either - both + 1)
    off = (found - y).abs() * known * along
    edge = off.sum((1, 2, 3)) / (along * known).sum((1, 2, 3)).clamp(min=1)
    slope = 0
    for axis in (2, 3):
        same = known.narrow(axis, 1, known.shape[axis] - 1) * along.narrow(axis, 1, y.shape[axis] - 1)
        steps = (found.diff(dim=axis) - y.diff(dim=axis)).abs() * same
        slope = slope + steps.sum((1, 2, 3)) / same.sum((1, 2, 3)).clamp(min=1)
    total = cross + overlap + edge + 2 * slope
    for guess in coarse:
        size = guess.shape[-2:]
        less, sure = F.interpolate(y, size, mode="area"), F.interpolate(known, size, mode="area")
        rough = F.binary_cross_entropy_with_logits(guess.float(), less, reduction="none")
        total = total + 0.3 * (rough * sure).sum((1, 2, 3)) / sure.sum((1, 2, 3)).clamp(min=1)
    return total.mean(), dict(cross=cross.mean(), overlap=overlap.mean(), edge=edge.mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--encoder", default="mobilenetv4_conv_medium.e500_r256_in1k")
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--samples", type=int, default=2_000_000)
    parser.add_argument("--share", type=float, default=1, help="of the crops")
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--rate", type=float, default=1e-3)
    parser.add_argument("--jobs", type=int, default=13)
    parser.add_argument("--init", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    table = table_of(args.folder)
    if args.share < 1:
        table = table.sample(frac=args.share, random_state=0).reset_index(drop=True)
    print(table.groupby(["source", "drawn"]).agg(n=("size", "size"), agree=("agree", "mean")), flush=True)
    data = Crops(args.folder, table, args.samples)
    loader = DataLoader(
        data, args.batch, num_workers=args.jobs, pin_memory=True, drop_last=True, prefetch_factor=4
    )
    model = Cutout(args.encoder, args.size)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=True)["model"])
    model = model.cuda().to(memory_format=torch.channels_last)
    average = deepcopy(model).eval()
    old = [p for p in model.encoder.parameters()]
    ids = {id(p) for p in old}
    new = [p for p in model.parameters() if id(p) not in ids]
    groups = [
        dict(params=[p for p in some if (p.ndim > 1) == decays], lr=rate, weight_decay=0.05 * decays)
        for some, rate in ((old, 0.3 * args.rate), (new, args.rate))
        for decays in (True, False)
    ]
    optimizer = torch.optim.AdamW(groups, fused=True)
    steps = args.samples // args.batch
    plan = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda k: min((k + 1) / 500, 1) * (0.01 + 0.99 * (1 + math.cos(math.pi * k / steps)) / 2),
    )
    fast = torch.compile(model)
    start, waited, log = time.time(), 0.0, (args.out / "log.jsonl").open("a")
    seen, before = {}, time.time()

    def save():
        torch.save(dict(about=model.about, model=average.state_dict()), args.out / "last.pt")

    for step, batch in enumerate(loader):
        waited += time.time() - before
        pictures, labels, boxes, sizes = (t.cuda(non_blocking=True) for t in batch)
        with torch.no_grad():
            x, y, known, inner = vary(pictures, labels, boxes, sizes, args.size)
        with torch.autocast("cuda", torch.bfloat16):
            logits, coarse = fast(x.contiguous(memory_format=torch.channels_last), inner)
        loss, parts = loss_of(logits, coarse, y, known)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        plan.step()
        with torch.no_grad():
            keep = min(0.9995, (step + 1) / (step + 20))
            mine, theirs = average.state_dict(), model.state_dict()
            floats = [k for k in mine if mine[k].is_floating_point()]
            torch._foreach_lerp_([mine[k] for k in floats], [theirs[k] for k in floats], 1 - keep)
        for key, value in (parts | dict(loss=loss)).items():
            seen[key] = seen.get(key, 0) + value.detach()
        if (step + 1) % 200 == 0:
            line = {k: round(float(v) / 200, 4) for k, v in seen.items()}
            line |= dict(
                step=step + 1, of=steps, per_second=round(200 * args.batch / (time.time() - start)),
                waited=round(waited / (time.time() - start), 2),
            )  # fmt: skip
            print(json.dumps(line), file=log, flush=True)
            seen, start, waited = {}, time.time(), 0.0
        if (step + 1) % 5000 == 0:
            save()
        before = time.time()
    save()
    print("done")


if __name__ == "__main__":
    main()
