"""Train the small detector on the photos and labels from label.py.

    python train.py --data DIR --dfine D-FINE --out DIR --photos 1500000

Progress goes to `log.jsonl` in the output directory, with the results on the development photos (dev.py). A checkpoint is
saved to `last.pth` regularly. To resume an interrupted run, start it again with the same arguments.
"""

import argparse
import copy
import faulthandler
import json
import math
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data
import dev
from network import DENOISED, Criterion, Small, load, published
from online import Teacher

# The share of each source in the training samples.
SHARES = {
    "cub": 0.09,
    "inat17": 0.30,
    "openimages": 0.12,
    "inat-flocks": 0.09,
    "inat-flocks-2": 0.15,
    "coco-bird": 0.02,
    "coco-nobird": 0.05,
    "openimages-nobird": 0.10,
    "nonbirds": 0.08,
}
# Photos in which people looked for birds and found none.
EMPTY = ("nonbirds", "coco-nobird", "openimages-nobird")
data.WEIGHTS.clear()
data.WEIGHTS.update(SHARES)


class Pack(data.Pack):
    """The packed photos with the columns of small.parquet. An object's `extra` numbers are its trust and its pose."""

    def labels(self, i: int) -> data.Labels:
        labels = super().labels(i)
        pose = np.asarray(self.table.pose.iat[i], np.float32).reshape(-1, 6)
        trust = np.asarray(self.table.trust.iat[i], np.float32)
        labels.extra = np.concatenate([trust[:, None], pose], 1)
        return labels


class TrainSet(data.TrainSet):
    def __getitem__(self, item):
        i, _, draw = item
        # The same first number as in the parent class, which decides about a mosaic. A mosaic has no habitat.
        mosaic = np.random.default_rng((self.seed, i, draw)).random() < self.mosaic
        habitat = np.asarray(self.pack.table.habitat.iat[i], np.float32)
        empty = not mosaic and self.pack.table.source.iat[i] in EMPTY
        nothing = np.full(10, np.nan, np.float32)
        return *super().__getitem__(item), nothing if mosaic else habitat, empty


def collate(batch):
    photos, targets = data.collate([(pixels, labels) for pixels, labels, *_ in batch])
    extra = torch.from_numpy(
        np.concatenate([labels.extra.reshape(-1, 7) for _, labels, *_ in batch])
    )
    targets |= {"trust": extra[:, 0], "pose": extra[:, 1:]}
    targets["habitat"] = torch.from_numpy(
        np.stack([habitat for _, _, habitat, _ in batch])
    )
    targets["empty"] = torch.tensor([empty for *_, empty in batch])
    start, chosen = 0, []
    for n in targets["counts"]:  # the labels that get denoising queries
        chosen.append(torch.from_numpy(start + np.random.permutation(n)[:DENOISED]))
        start += n
    targets["denoised"] = chosen
    return photos, targets


def shares(text: str) -> dict:
    """`cub=0.05,nonbirds=0.2` replaces the shares of these sources."""
    pairs = (pair.split("=") for pair in text.split(",") if pair)
    return {name: float(share) for name, share in pairs}


def parameter_groups(
    model: Small, lr: float, encoder_lr: float, decay: float
) -> list[dict]:
    groups = {}
    for name, value in model.named_parameters():
        if value.requires_grad:
            rate = encoder_lr if "backbone" in name else lr
            groups.setdefault((rate, 0.0 if value.ndim < 2 else decay), []).append(
                value
            )
    return [
        {"params": p, "lr": rate, "weight_decay": d} for (rate, d), p in groups.items()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--dfine", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--labels", default="small.parquet")
    parser.add_argument(
        "--init",
        type=Path,
        help="checkpoint to start from (default: the published weights)",
    )
    parser.add_argument(
        "--photos", type=int, required=True, help="total number of training samples"
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=40,
        help="batch size for 576 px; fewer for larger photos",
    )
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[512, 576, 640, 704, 768]
    )
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--encoder-lr", type=float, default=1.25e-4)
    parser.add_argument("--mosaic", type=float, default=0.2)
    parser.add_argument(
        "--warm", type=int, default=500, help="steps until the full learning rate"
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--save-every",
        type=int,
        default=100_000,
        help="training samples between checkpoints",
    )
    parser.add_argument("--dev-every", type=int, default=250_000)
    parser.add_argument(
        "--few",
        type=int,
        help="train on this many photos only, to see if the network can learn them",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shares", type=shares, default={})
    parser.add_argument(
        "--smoothing", type=float, default=0.9998, help="of the average"
    )
    parser.add_argument(
        "--matchability", action="store_true", help="use DEIM's loss for the scores"
    )
    parser.add_argument(
        "--teacher", type=Path, help="checkpoint of the present detector, to learn from"
    )
    parser.add_argument(
        "--learn", nargs="+", default=["scores", "features"], help="what from it"
    )
    parser.add_argument(
        "--crowd",
        type=int,
        default=1000,
        help="no soft labels for birds in photos with more labeled birds than this",
    )
    parser.add_argument(
        "--plain",
        action="store_true",
        help="do not compile the network: slower, but on some processors compiling takes a quarter of an hour",
    )
    args = parser.parse_args()
    faulthandler.register(signal.SIGUSR1)  # kill -USR1 shows what a slow run is doing
    for name in ("data", "dfine", "out"):
        setattr(args, name, getattr(args, name).resolve())
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")

    data.WEIGHTS.update(args.shares)
    model = published(args.dfine)
    if args.init:
        load(model, torch.load(args.init, map_location="cpu")["ema"])
    model.cuda().train().to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    ema = Small.hooked(ema)
    averages, lives = (
        [v for v in m.state_dict().values() if v.is_floating_point()]
        for m in (ema, model)
    )
    others = [
        (a, b)
        for a, b in zip(
            ema.state_dict().values(), model.state_dict().values(), strict=True
        )
        if not a.is_floating_point()
    ]
    loss_of = Criterion(matchability=args.matchability)
    teacher = args.teacher and Teacher(args.teacher, model, args.learn, args.crowd)
    optimizer = torch.optim.AdamW(
        parameter_groups(model, args.lr, args.encoder_lr, 1.25e-4), fused=True
    )
    if teacher:
        optimizer.add_param_group(
            {"params": list(teacher.parameters()), "lr": 1e-3, "weight_decay": 0.0}
        )
    rates = [group["lr"] for group in optimizer.param_groups]
    scaler = torch.amp.GradScaler()

    step = seen = 0
    if (args.out / "last.pth").exists():
        saved = torch.load(args.out / "last.pth", map_location="cpu")
        for part, name in (
            (model, "model"),
            (ema, "ema"),
            (optimizer, "optimizer"),
            (scaler, "scaler"),
            *([(teacher.bridge, "bridge")] if teacher else []),
        ):
            part.load_state_dict(saved[name])
        step, seen = saved["step"], saved["photos"]
        print(f"continuing after {seen} photos")

    pack = Pack(args.data / args.labels, "train")
    if args.few:
        pack.table = (
            pack.table[pack.table.source != "nonbirds"]
            .sample(args.few, random_state=1)
            .reset_index(drop=True)
        )
    batches = data.BalancedBatches(
        pack.table, args.batch, args.sizes, args.photos, start=seen, seed=args.seed
    )
    loader = DataLoader(
        TrainSet(pack, args.mosaic, args.seed),
        batch_sampler=batches,
        collate_fn=collate,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=6,
    )
    log = (args.out / "log.jsonl").open("a")

    def write(entry: dict) -> None:
        log.write(json.dumps(entry) + "\n")
        log.flush()
        print(entry, flush=True)

    write({"args": {k: str(v) for k, v in vars(args).items()}, "photos": len(pack)})
    for part in () if args.plain else (model.net.backbone, model.net.encoder):
        part.compile(dynamic=False)  # once for each size
    totals, count, waited, since, before = {}, 0, 0.0, time.time(), seen
    ready = time.time()
    for photos, targets in loader:
        waited += time.time() - ready
        warm = min(1.0, (step + 1) / args.warm)
        cosine = 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * seen / args.photos))
        for group, rate in zip(optimizer.param_groups, rates, strict=True):
            group["lr"] = rate * warm * cosine
        photos = (
            photos.cuda(non_blocking=True)
            .float()
            .div_(255)
            .to(memory_format=torch.channels_last)
        )
        targets = {
            k: v.cuda(non_blocking=True) if torch.is_tensor(v) else v
            for k, v in targets.items()
        }
        targets["denoised"] = [
            rows.cuda(non_blocking=True) for rows in targets["denoised"]
        ]
        noisy = [
            {"labels": targets["labels"][rows], "boxes": targets["boxes"][rows]}
            for rows in targets["denoised"]
        ]
        if teacher:
            targets = teacher.teach(photos, targets)
        with torch.autocast("cuda", torch.float16):
            out = model(photos, noisy)
        if teacher:
            out |= teacher.compared(model.maps[0])
        loss, parts = loss_of(out, targets)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
        scaler.step(optimizer)
        scaler.update()
        step += 1
        seen += len(photos)
        with torch.no_grad():
            torch._foreach_lerp_(
                averages, lives, 1 - args.smoothing * (1 - math.exp(-step / 1000))
            )
            for a, b in others:
                a.copy_(b)
        for name, value in ({"loss": loss.detach()} | parts).items():
            totals[name] = totals.get(name, 0) + value
        count += 1
        ends = seen >= args.photos
        crossed = lambda every: ends or seen // every > (seen - len(photos)) // every  # noqa: E731
        if step % 200 == 0 or ends:
            entry = {
                name: round(float(total) / count, 3) for name, total in totals.items()
            }
            seconds = time.time() - since
            entry |= {
                "step": step,
                "photos": seen,
                "photos_per_s": round((seen - before) / seconds, 1),
            }
            entry |= {
                "waiting_for_data": round(waited / seconds, 3),
                "gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
            }
            write(entry)
            totals, count, waited, since, before = {}, 0, 0.0, time.time(), seen
        if crossed(args.save_every):
            state = {
                "model": model.state_dict(),
                "ema": ema.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
            }
            if teacher:
                state["bridge"] = teacher.bridge.state_dict()
            torch.save(state | {"step": step, "photos": seen}, args.out / "last.tmp")
            (args.out / "last.tmp").rename(args.out / "last.pth")
        if crossed(args.dev_every) and not args.few:
            torch.save(
                {"ema": ema.state_dict(), "photos": seen},
                args.out / f"ema-{seen // 1000}k.pth",
            )
            write(
                {
                    "dev": dev.summary(dev.Network(ema, 640), args.data, args.workers),
                    "photos": seen,
                }
            )
            since, before, waited = time.time(), seen, 0.0
        ready = time.time()
    torch.save({"ema": ema.state_dict(), "photos": seen}, args.out / "final.pth")


if __name__ == "__main__":
    main()
