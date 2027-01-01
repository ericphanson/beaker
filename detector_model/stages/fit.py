"""Train the head for the surfaces on the stored cells, and measure it on photos of COCO val2017.

    python fit.py CELLS --out RUN [--photos 12000] [--views 2] [--seed 0] [--grass CELLS HEAD.pt]

With --grass, photos of high grass with the labels of `weak_kinds` are added. Writes RUN/log.jsonl with the losses and the results on val2017 after every epoch, and RUN/head.pt.
"""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from bands import GROUND, KINDS, REST
from head import Head, loss


class Cells:
    """The stored views of photos. They stay in their files, so that several runs share the memory for them."""

    def __init__(self, folder: Path, split: str, kinds: Path | None = None):
        kinds = kinds or folder / f"{split}-kinds.npy"
        paths = folder / f"{split}-fine.npy", folder / f"{split}-coarse.npy", kinds
        self.fine, self.coarse, self.kinds = (np.load(path, "r") for path in paths)

    def batch(self, index: np.ndarray) -> tuple[torch.Tensor, ...]:
        fine, coarse, kinds = (
            torch.from_numpy(part[index]).float()
            for part in (self.fine, self.coarse, self.kinds)
        )
        return fine / 32, coarse / 32, kinds / 255


class Both:
    """Training photos with pixel labels, followed by those with weak labels."""

    def __init__(self, labeled: Cells, count: int, weak: Cells, weight: float):
        self.labeled, self.count, self.weak = labeled, count, weak
        self.weight = weight
        self.fine, self.coarse = labeled.fine, labeled.coarse

    def batch(self, index: np.ndarray) -> tuple[torch.Tensor, ...]:
        first = self.labeled.batch(index[index < self.count])
        *second, kinds = self.weak.batch(index[index >= self.count] - self.count)
        second = *second, kinds * self.weight
        return tuple(torch.cat(pair) for pair in zip(first, second))


def weak_kinds(logits: torch.Tensor) -> np.ndarray:
    """Labels for photos of high grass from the map of a first head: what it takes for ground is something else. Cells of which it
    isn't certain stay unknown."""
    chance = logits.softmax(1)
    chance[:, REST] += chance[:, GROUND]
    chance[:, GROUND] = 0
    return (chance * 255 * (chance > 0.8)).round().numpy().astype("u1")


def load(path: Path, cells: Cells) -> Head:
    saved = torch.load(path)
    known, sizes = saved["args"], (cells.fine.shape[1], cells.coarse.shape[1])
    head = Head(*sizes, known["width"], known["dilations"])
    head.load_state_dict(saved["head"])
    return head.eval()


@torch.inference_mode()
def logits_of(head: Head, cells: Cells) -> torch.Tensor:
    head.eval()
    parts = np.array_split(np.arange(len(cells.fine)), max(1, len(cells.fine) // 64))
    return torch.cat([head(*cells.batch(part)[:2]) for part in parts])


def results(logits: torch.Tensor, shares: torch.Tensor) -> dict:
    """The loss, how many cells are right, and for each kind the intersection over the union with the labels."""
    said, true = logits.argmax(1), shares.argmax(1)
    known = shares.sum(1) > 0.5
    found = {
        "val": round(float(loss(logits, shares)), 4),
        "right": round(100 * float((said == true)[known].float().mean()), 2),
    }
    for k, name in enumerate(KINDS):
        a, b = (said == k) & known, (true == k) & known
        found[name] = round(100 * float((a & b).sum() / (a | b).sum()), 1)
    return found


def fit(train: Cells, photos: int, args, look=None, log=None) -> Head:
    """`look` returns numbers for the log from a head."""
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    sizes = train.fine.shape[1], train.coarse.shape[1]
    shape = torch.channels_last  # faster on a CPU
    head = Head(*sizes, args.width, args.dilations, args.dropout).to(
        memory_format=shape
    )
    best = torch.optim.AdamW(head.parameters(), args.rate, weight_decay=args.decay)
    parts = photos // args.batch
    steps, step, start = args.epochs * parts, 0, time.time()
    mean = copy.deepcopy(head)
    for epoch in range(1, args.epochs + 1):
        # Each photo once in every epoch, in one of its views.
        order = rng.permutation(photos) * args.stored
        order += rng.integers(0, args.views, photos)
        totals = []
        for index in np.array_split(order, parts):
            warm = min(1, (step + 1) / 100)
            for group in best.param_groups:
                group["lr"] = args.rate * warm * (1 + np.cos(np.pi * step / steps)) / 2
            head.train()
            # In the order of the file, which reads faster.
            fine, coarse, kinds = train.batch(np.sort(index))
            fine, coarse = (v.to(memory_format=shape) for v in (fine, coarse))
            if rng.random() < 0.5:
                fine, coarse, kinds = (v.flip(3) for v in (fine, coarse, kinds))
            total = loss(head(fine, coarse), kinds)
            best.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            best.step()
            totals.append(float(total.detach()))
            keep = min(args.keep, (step + 1) / (step + 10))
            with torch.no_grad():
                for a, b in zip(mean.state_dict().values(), head.state_dict().values()):
                    a.copy_(a * keep + b * (1 - keep) if a.is_floating_point() else b)
            step += 1
        if log:
            line = {"epoch": epoch, "step": step, "loss": round(np.mean(totals), 4)}
            line["seconds"] = round(time.time() - start, 1)
            print(json.dumps(line | (look(mean) if look else {})), file=log, flush=True)
    return mean.eval()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("cells", type=Path)
    parser.add_argument("--photos", type=int, help="all if not given")
    parser.add_argument("--views", type=int, default=2, help="1 is the whole photo")
    parser.add_argument("--stored", type=int, default=2, help="views in the files")
    parser.add_argument("--grass", type=Path, nargs=2)
    parser.add_argument("--grass-weight", type=float, default=0.25)
    parser.add_argument("--grass-photos", type=int, default=600)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--dilations", type=int, nargs="+", default=[1, 2, 4, 8, 1])
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--rate", type=float, default=3e-3)
    parser.add_argument("--decay", type=float, default=0.05)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--keep", type=float, default=0.998, help="of the mean head")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    train, val = Cells(args.cells, "train"), Cells(args.cells, "val")
    shares = torch.from_numpy(np.array(val.kinds)).float() / 255
    photos = args.photos or len(train.fine) // args.stored
    kept = {k: v for k, v in vars(args).items() if not isinstance(v, (Path, list))}
    kept |= {"dilations": args.dilations, "photos": photos, "grass": bool(args.grass)}
    args.out.mkdir(parents=True, exist_ok=True)
    if args.grass:
        grass = Cells(args.grass[0], "train")
        stored = args.out / "grass-kinds.npy"
        np.save(stored, weak_kinds(logits_of(load(args.grass[1], grass), grass)))
        grass = Cells(args.grass[0], "train", stored)
        train = Both(train, photos * args.stored, grass, args.grass_weight)
        photos += args.grass_photos
    with (args.out / "log.jsonl").open("w") as log:
        print(json.dumps(kept), file=log, flush=True)
        head = fit(
            train, photos, args, lambda head: results(logits_of(head, val), shares), log
        )
    torch.save({"head": head.state_dict(), "args": kept}, args.out / "head.pt")
    weights = sum(value.numel() for value in head.parameters())
    print(weights, "weights", results(logits_of(head, val), shares))


if __name__ == "__main__":
    main()
