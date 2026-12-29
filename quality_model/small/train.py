"""Train the small quality model to copy the scores of the present one.

    python train.py DATA... --present quality-model-v1-web.onnx --out RUN [--samples 3000000]

DATA comes from prepare.py. RUN/last.pt has the averaged weights, and RUN/log.jsonl the losses and the results on the
validation photos.
"""

import argparse
import json
import math
import threading
import time
from copy import deepcopy
from pathlib import Path
from queue import Queue

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch import nn

from model import SPREAD, Present, Small, pixels

LUMA = [[16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55], [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62], [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99]]  # fmt: skip


def like_jpeg(x, strength):
    """Rounds the 8 x 8 blocks of each channel like a JPEG encoder does. `strength` is 1 at quality 50."""
    k = torch.arange(8, device=x.device).float()
    waves = (
        torch.cos((2 * k[None] + 1) * k[:, None] * math.pi / 16)
        * torch.where(k == 0, 0.5**0.5, 1.0)[:, None]
        / 2
    )
    table = (
        torch.tensor(LUMA, device=x.device).float()
        * strength.view(-1, 1, 1, 1, 1, 1)
        / 255
    )
    n, c, h, w = x.shape
    blocks = x.view(n, c, h // 8, 8, w // 8, 8).permute(0, 1, 2, 4, 3, 5)
    rounded = torch.round(waves @ blocks @ waves.T / table) * table
    return (waves.T @ rounded @ waves).permute(0, 1, 2, 4, 3, 5).reshape(n, c, h, w)


def blurred(x, width):
    """Gaussian blur with a width of its own for each photo, and for some a motion blur along a line."""
    n, reach = len(x), 7
    k = torch.arange(-reach, reach + 1, device=x.device).float()
    round_ = torch.exp(-0.5 * (k / width.view(-1, 1)) ** 2)
    round_ = round_[:, :, None] * round_[:, None]
    angle = math.pi * torch.rand(n, 1, 1, device=x.device)
    along = angle.cos() * k[None, None] + angle.sin() * k[None, :, None]
    across = -angle.sin() * k[None, None] + angle.cos() * k[None, :, None]
    long = 2.5 * width.view(-1, 1, 1)
    line = torch.sigmoid(4 * (long - along.abs())) * torch.exp(-2 * across**2)
    kernel = torch.where(torch.rand(n, 1, 1, device=x.device) < 0.4, line, round_)
    kernel = (kernel / kernel.sum((1, 2), True))[:, None].repeat_interleave(3, 0)
    padded = F.pad(x, (reach,) * 4, mode="replicate").flatten(0, 1)[None]
    return F.conv2d(padded, kernel, groups=3 * n).view_as(x)


def worse(x):
    """Photos that are blurred, enlarged, noisy, compressed, or too dark or bright. Each fault affects a third."""
    n, d = len(x), x.device
    some = lambda p: (torch.rand(n, 1, 1, 1, device=d) < p).float()  # noqa: E731
    rand = lambda: torch.rand(n, 1, 1, 1, device=d)  # noqa: E731
    pick = lambda chosen, a, b: chosen * a + (1 - chosen) * b  # noqa: E731
    x = pick(some(0.35), blurred(x, 0.35 + 2.8 * rand().flatten() ** 2), x)
    if torch.rand(1) < 0.5:  # a small photo, enlarged
        side = int(224 / (1.2 + 3 * float(torch.rand(1)) ** 2))
        less = F.interpolate(x, (side, side), mode="bilinear", antialias=True)
        x = pick(some(0.3), F.interpolate(less, (224, 224), mode="bilinear"), x)
    light = torch.exp(0.8 * torch.randn(n, 1, 1, 1, device=d))
    x = pick(some(0.35), pick(some(0.5), x * light, x.clamp(1e-4) ** light), x)
    mean = x.mean((2, 3), True)
    x = pick(some(0.2), (x - mean) * (0.3 + 1.2 * rand()) + mean, x)
    x = pick(some(0.15), x * torch.exp(0.15 * torch.randn(n, 3, 1, 1, device=d)), x)
    grain = torch.randn(n, 1, 224, 224, device=d) * 0.7 + torch.randn_like(x) * 0.6
    x = x.clamp(0, 1) + some(0.35) * grain * 0.12 * rand() ** 2
    x = pick(some(0.3), like_jpeg(x.clamp(0, 1), 0.1 + 3 * rand().flatten() ** 2), x)
    return x.clamp(0, 1)


def vary(x, share):
    """Mirrors half of the photos and makes `share` of them worse. The rest is as beaker sees them."""
    n = len(x)
    x = torch.where(torch.rand(n, 1, 1, 1, device=x.device) < 0.5, x.flip(3), x)
    k = round(n * share)
    return torch.cat(
        [(worse(x[:k]) * 255).round() / 255, x[k:]]
    )  # beaker's input has 8 bits


def batches(
    places: list, size: int, count: int, crops: float, seed: int = 0, readers: int = 6
):
    """Random photos, some of them as crops. `places` lists them as (file, row). Threads read ahead from the disk."""
    queues = [Queue(6) for _ in range(readers)]

    def fill(who: int):
        rng = np.random.default_rng((seed, who))
        for _ in range(who, count, readers):
            which = np.sort(rng.integers(0, len(places), size))
            part = (rng.random(size) < crops).astype(int)
            some = torch.from_numpy(
                np.stack([places[i][0][places[i][1], p] for i, p in zip(which, part)])
            )
            queues[who].put(some[torch.from_numpy(rng.permutation(size))].pin_memory())

    for who in range(readers):
        threading.Thread(target=fill, args=(who,), daemon=True).start()
    for k in range(count):
        yield queues[k % readers].get()


@torch.no_grad()
def scores(model, photos: np.ndarray) -> np.ndarray:
    given = [
        model(pixels(photos[k : k + 256]).cuda()) for k in range(0, len(photos), 256)
    ]
    return (
        torch.cat([g[0] if isinstance(g, tuple) else g for g in given])
        .flatten()
        .float()
        .cpu()
        .numpy()
    )


def compared(theirs: np.ndarray, mine: np.ndarray) -> dict:
    """`theirs` and `mine` are [photos, 2]: the whole photo and a crop of it."""
    (a, b), (c, d) = theirs.T, mine.T
    far = np.abs(a - b) >= 1
    off = np.abs(a - c)
    return dict(
        rank=round(float(spearmanr(a, c)[0]), 4), off=round(float(off.mean()), 3), bias=round(float((c - a).mean()), 3),
        worst=round(float(np.quantile(off, 0.95)), 2), crops=round(float(spearmanr(b, d)[0]), 4),
        order=round(float(((a - b > 0) == (c - d > 0))[far].mean()), 4), pairs=int(far.sum()),
    )  # fmt: skip


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data",
        type=Path,
        nargs="+",
        help="directories of prepare.py; the first one has the validation photos",
    )
    parser.add_argument("--present", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--encoder", default="mobilenetv4_conv_small.e2400_r224_in1k")
    parser.add_argument(
        "--sources", nargs="+", help="only train with photos of these sources"
    )
    parser.add_argument("--samples", type=int, default=3_000_000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--rate", type=float, default=2e-3)
    parser.add_argument(
        "--worse", type=float, default=0.5, help="share of the photos with faults"
    )
    parser.add_argument(
        "--crops", type=float, default=0.3, help="share of the photos that are crops"
    )
    parser.add_argument(
        "--features",
        type=float,
        default=1,
        help="weight of the loss for the present model's features",
    )
    parser.add_argument("--every", type=int, default=1000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    places = []
    for folder in args.data:
        store = np.load(folder / "train.npy", mmap_mode="r")
        for row, source in enumerate(pd.read_parquet(folder / "train.parquet").source):
            if not args.sources or source in args.sources:
                places.append((store, row))
    check = np.load(args.data[0] / "val2.npy")[
        : len(pd.read_parquet(args.data[0] / "val2.parquet"))
    ]
    present = Present(args.present).cuda().eval()
    truth = np.stack([scores(present, check[:, k]) for k in (0, 1)], 1)
    model = Small(args.encoder).cuda().to(memory_format=torch.channels_last)
    width = model.score.in_features // 2
    guess = nn.Sequential(nn.Conv2d(width, 512, 1)).cuda()
    average = deepcopy(model).eval()
    groups = [
        dict(
            params=[p for p in some.parameters() if (p.ndim > 1) == decays],
            lr=rate,
            weight_decay=0.05 * decays,
        )
        for some, rate in (
            (model.encoder, 0.5 * args.rate),
            (model.score, args.rate),
            (guess, args.rate),
        )
        for decays in (True, False)
    ]
    optimizer = torch.optim.AdamW(groups, fused=True)
    steps = args.samples // args.batch
    plan = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda k: min((k + 1) / 500, 1)
        * (0.005 + 0.995 * (1 + math.cos(math.pi * k / steps)) / 2),
    )
    see, know = (
        torch.compile(model.features),
        torch.compile(present.half().to(memory_format=torch.channels_last)),
    )
    log, start, waited, seen, before = (
        (args.out / "log.jsonl").open("a"),
        time.time(),
        0.0,
        {},
        time.time(),
    )
    print(
        json.dumps(vars(args) | dict(photos=len(places)), default=str),
        file=log,
        flush=True,
    )

    def save():
        torch.save(
            dict(about=model.about, model=average.state_dict()), args.out / "last.pt"
        )

    for step, photos in enumerate(batches(places, args.batch, steps, args.crops)):
        waited += time.time() - before
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            x = photos.cuda(non_blocking=True).permute(0, 3, 1, 2).float() / 255
            x = vary(x, args.worse).contiguous(memory_format=torch.channels_last)
        with torch.no_grad():
            score, last = know(x.half())
        with torch.autocast("cuda", torch.bfloat16):
            features = see(x)
            alike = guess(features)
        off = (model.read(features.float()) - score.float()) / SPREAD
        copied = F.smooth_l1_loss(off, torch.zeros_like(off), beta=0.15)
        spread = last.float().std((0, 2, 3), keepdim=True) + 0.05
        near = F.smooth_l1_loss(alike.float() / spread, last.float() / spread)
        loss = copied + args.features * 0.2 * near
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        plan.step()
        with torch.no_grad():
            keep = min(0.9995, (step + 1) / (step + 20))
            mine, theirs = average.state_dict(), model.state_dict()
            floats = [k for k in mine if mine[k].is_floating_point()]
            torch._foreach_lerp_(
                [mine[k] for k in floats], [theirs[k] for k in floats], 1 - keep
            )
        for key, value in dict(points=off.abs().mean() * SPREAD, features=near).items():
            seen[key] = seen.get(key, 0) + value.detach()
        if (step + 1) % args.every == 0 or step + 1 == steps:
            count = step % args.every + 1
            passed = time.time() - start
            line = {k: round(float(v) / count, 4) for k, v in seen.items()}
            line |= dict(
                step=step + 1,
                of=steps,
                per_second=round(count * args.batch / passed),
                waited=round(waited / passed, 2),
            )
            line |= compared(
                truth, np.stack([scores(average, check[:, k]) for k in (0, 1)], 1)
            )
            print(json.dumps(line), file=log, flush=True)
            save()
            seen, start, waited = {}, time.time(), 0.0
        before = time.time()
    print("done")


if __name__ == "__main__":
    main()
