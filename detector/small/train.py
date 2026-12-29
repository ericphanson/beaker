"""Train the small detector on the photos and labels from label.py.

    python train.py --data DIR --dfine D-FINE --out DIR --photos 1500000

Progress goes to `log.jsonl` in the output directory. A checkpoint is saved to `last.pth` regularly. To resume an
interrupted run, start it again with the same arguments.

The averaged weights are saved as `ema-250k.pth` and so on. follow.py measures them on both validation sets in a process of
its own, because scoring takes a minute of Python, in which the GPU would have nothing to do.

With several GPUs, start it with `torchrun --nproc-per-node N train.py ...`. --batch and --workers are per GPU.

A run ends early if its loss is not a number any more, or if follow.py says so. The reason is in `stop.txt`.
"""

import argparse
import copy
import datetime
import faulthandler
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data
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
# Photos in which people looked for birds and found none, or named something else. Sources of hard photos end in -hard.
EMPTY = (
    "nonbirds",
    "coco-nobird",
    "coco-other",
    "openimages-nobird",
    "openimages-nobird-2",
    "openimages-other",
    "inat-other",
)
data.WEIGHTS.clear()
data.WEIGHTS.update(SHARES)


class Pack(data.Pack):
    """The packed photos with the columns of small.parquet. An object's `extra` numbers are its trust and its pose.

    Each column of arrays becomes one long array. Otherwise every worker would soon have a copy of all of them, because
    reading a Python object changes its count of references."""

    COLUMNS = (
        *("boxes", "classes", "orient", "ignore", "ignore_classes"),
        *("trust", "pose", "habitat"),
    )

    def __init__(self, path: Path, split: str | None = None, without: tuple = ()):
        super().__init__(path, split)
        self.table = self.table[~self.table.id.isin(without)].reset_index(drop=True)
        self.flat, self.ends = {}, {}
        for name in self.COLUMNS:
            column = self.table[name]
            self.flat[name] = np.concatenate([np.asarray(v) for v in column])
            self.ends[name] = np.r_[0, np.cumsum([len(v) for v in column])]
        self.birds = np.array([(np.asarray(c) == 0).any() for c in self.table.classes])
        source = self.table.source.str.removesuffix("-hard")
        # The animals in photos from camera traps have names. Those without a labeled bird show something else.
        self.empty = (
            source.isin(EMPTY) | ((source == "camera-traps") & ~self.birds)
        ).to_numpy()
        columns = ("source", "offset", "size", "width", "height", "known")
        self.table = self.table[[*columns]]

    def of(self, name: str, i: int) -> np.ndarray:
        return self.flat[name][self.ends[name][i] : self.ends[name][i + 1]]

    def labels(self, i: int) -> data.Labels:
        labels = data.Labels(*(self.of(name, i) for name in self.COLUMNS[:5]))
        labels.extra = np.concatenate(
            [self.of("trust", i)[:, None], self.of("pose", i).reshape(-1, 6)], 1
        ).astype(np.float32)
        unknown = [c for c in range(4) if not self.table.known.iat[i] >> c & 1]
        height, width = self.shape(i)
        everywhere = [[0, 0, width, height]] * len(unknown)
        return labels + data.Labels(np.zeros((0, 4)), [], [], everywhere, unknown)


class TrainSet(data.TrainSet):
    def __init__(self, pack: Pack, mosaic: float, seed: int):
        self.pack, self.mosaic, self.seed = pack, mosaic, seed
        self.with_birds = np.flatnonzero(pack.birds)

    def __getitem__(self, item):
        i, _, draw = item
        # The same first number as in the parent class, which decides about a mosaic. A mosaic has no habitat.
        mosaic = np.random.default_rng((self.seed, i, draw)).random() < self.mosaic
        habitat = np.asarray(self.pack.of("habitat", i), np.float32)
        empty = not mosaic and bool(self.pack.empty[i])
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


class Part:
    """One GPU's part of every batch."""

    def __init__(self, batches: data.BalancedBatches, rank: int, world: int):
        self.batches, self.rank, self.world = batches, rank, world

    def __iter__(self):
        return (batch[self.rank :: self.world] for batch in self.batches)


def shares(text: str) -> dict:
    """`cub=0.05,nonbirds=0.2` replaces the shares of these sources. A file has the shares of all sources."""
    if text.endswith(".json"):
        return dict.fromkeys(SHARES, 0.0) | json.loads(Path(text).read_text())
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


def widen_attention(model: torch.nn.Module) -> None:
    """Computes the decoder's self-attention in 32 bits. In 16 bits, its scores can overflow, because the published weights of
    the last layer have a bias of 159. This ended the first long training after 7.1 million samples."""
    for part in model.modules():
        if isinstance(part, torch.nn.MultiheadAttention):

            def wide(query, key, value, forward=part.forward, **more):
                with torch.autocast("cuda", enabled=False):
                    return forward(query.float(), key.float(), value.float(), **more)

            part.forward = wide


def average(parameters: list[torch.Tensor], world: int) -> None:
    """Replaces the gradients of each GPU by their mean."""
    for p in parameters:
        if p.grad is None:  # nothing in this GPU's photos needed it
            p.grad = torch.zeros_like(p)
    grads = [p.grad for p in parameters]
    flat = torch.cat([g.flatten() for g in grads]) / world
    torch.distributed.all_reduce(flat)
    parts = flat.split([g.numel() for g in grads])
    torch._foreach_copy_(grads, [f.view_as(g) for f, g in zip(parts, grads)])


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
    parser.add_argument(
        "--shares", type=shares, default={}, help="SOURCE=SHARE,... or shares.json"
    )
    parser.add_argument(
        "--without", type=Path, help="file with the ids of photos to leave out"
    )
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
    rank, world = (
        int(os.environ.get(k, d)) for k, d in (("RANK", 0), ("WORLD_SIZE", 1))
    )
    if world > 1:
        torch.cuda.set_device(rank)
        torch.distributed.init_process_group(
            "nccl", timeout=datetime.timedelta(minutes=30)
        )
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
    widen_attention(model)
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

    torch.manual_seed(args.seed + 1000 * rank + step)
    without = args.without.read_text().split() if args.without else ()
    pack = Pack(args.data / args.labels, "train", without)
    sources = pack.table
    if args.few:
        some = sources[~pack.empty].sample(args.few, random_state=1).index
        sources = sources.assign(source=sources.source.where(sources.index.isin(some)))
    batches = data.BalancedBatches(
        sources,
        args.batch * world,
        args.sizes,
        args.photos,
        start=seen,
        seed=args.seed,
    )
    batches.counts = {side: n // world * world for side, n in batches.counts.items()}
    loader = DataLoader(
        TrainSet(pack, args.mosaic, args.seed),
        batch_sampler=Part(batches, rank, world),
        collate_fn=collate,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=6,
    )
    log = (args.out / "log.jsonl").open("a")

    def write(entry: dict) -> None:
        if rank:
            return
        log.write(json.dumps(entry) + "\n")
        log.flush()
        print(entry, flush=True)

    def stop(why: str) -> None:
        write({"stop": why, "photos": seen})
        if not rank:
            (args.out / "stop.txt").write_text(why + "\n")
        sys.exit(3)

    def keep() -> None:
        """The averaged weights, for follow.py."""
        path = args.out / f"ema-{seen // 1000}k.pth"
        torch.save({"ema": ema.state_dict(), "photos": seen}, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").rename(path)

    write(
        {
            "args": {k: str(v) for k, v in vars(args).items()},
            "photos": len(pack),
            "gpus": world,
        }
    )
    if not (seen or rank or args.few):
        keep()
    trained = [p for p in model.parameters() if p.requires_grad]
    if teacher:
        trained += list(teacher.parameters())
    for part in () if args.plain else (model.net.backbone, model.net.encoder):
        part.compile(dynamic=False)  # once for each size
    totals, count, waited, since, before = {}, 0, 0.0, time.time(), seen
    lost = torch.zeros((), dtype=torch.int64, device="cuda")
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
        if world > 1:
            average(trained, world)
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
        scaler.step(optimizer)
        scaler.update()
        step += 1
        together = len(photos) * world
        seen += together
        with torch.no_grad():
            torch._foreach_lerp_(
                averages, lives, 1 - args.smoothing * (1 - math.exp(-step / 1000))
            )
            for a, b in others:
                a.copy_(b)
        # Single steps can overflow in half precision. The scaler skips these.
        finite = loss.detach().isfinite()
        for name, value in ({"loss": loss.detach()} | parts).items():
            totals[name] = totals.get(name, 0) + torch.where(finite, value, 0)
        lost = lost + ~finite
        count += 1
        ends = seen >= args.photos
        crossed = lambda every: ends or seen // every > (seen - together) // every  # noqa: E731
        if step % 200 == 0 or ends:
            entry = {
                name: round(float(total) / count, 3) for name, total in totals.items()
            }
            seconds = time.time() - since
            entry |= {
                "steps_without_loss": int(lost),
                "step": step,
                "photos": seen,
                "photos_per_s": round((seen - before) / seconds, 1),
            }
            entry |= {
                "waiting_for_data": round(waited / seconds, 3),
                "gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
                "scale": scaler.get_scale(),
            }
            write(entry)
            totals, count, waited, since, before = {}, 0, 0.0, time.time(), seen
            if (args.out / "stop.txt").exists():
                sys.exit(3)
            broken = not all(v.isfinite().all() for v in averages)
            if broken or int(lost) > 50:
                stop("the loss is not a number")
            # Every step with an overflow halves the scale. If it sinks this far, the gradients become 0 in 16 bits, and the
            # weights drift.
            if scaler.get_scale() < 1:
                stop("too many steps overflow")
            lost = torch.zeros((), dtype=torch.int64, device="cuda")
        if crossed(args.save_every) and not rank:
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
        if crossed(args.dev_every) and not (rank or args.few):
            keep()
        ready = time.time()
    if not rank:
        torch.save({"ema": ema.state_dict(), "photos": seen}, args.out / "final.pth")


if __name__ == "__main__":
    main()
