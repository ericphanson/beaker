"""Train the head for the joints on the stored features, and measure it on dev.

    python fit.py DIR --features FEATURES --labels LABELS.jsonl... --out head.pt [--birds 600] [--log log.jsonl]

It prints the errors on dev for the whole photo and for a close-up.
"""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from head import Head, centers, decoded, loss
from labels import errors, in_photo, read, table

SIDE = 640


class Views:
    """The stored views of some birds, with the joints as fractions of the box that the detector found."""

    def __init__(self, features: Path, split: str, birds: pd.DataFrame, truth: dict):
        rows = [json.loads(line) for line in (features / f"{split}.jsonl").open()]
        by_name = {bird.name: bird for bird in birds.itertuples()}
        self.rows = [r for r in rows if r["found"] and r["bird"] in by_name]
        at = [r["at"] for r in self.rows]
        self.cells = torch.from_numpy(np.load(features / f"{split}-cells.npy", "r")[at])
        queries = np.load(features / f"{split}-queries.npy")[at]
        self.queries = torch.from_numpy(queries.astype("f4"))
        self.boxes = torch.tensor([r["box"] for r in self.rows], dtype=torch.float32)
        points = []
        for r in self.rows:
            bird = by_name[r["bird"]]
            goal = truth.get(r["bird"], np.full((16, 2), np.nan))
            points.append(to_box(in_photo(goal, bird), r))
        self.points = torch.tensor(np.stack(points), dtype=torch.float32)
        self.visible = self.points[..., 0].isfinite()
        self.birds = by_name

    def batch(self, index):
        return self.cells[index].float() / 32, self.queries[index], self.boxes[index]


def to_box(points: np.ndarray, row: dict) -> np.ndarray:
    matrix, box = np.reshape(row["matrix"], (2, 3)), np.array(row["box"])
    seen = (points @ matrix[:, :2].T + matrix[:, 2]) / SIDE
    return (seen - box[:2]) / box[2:] + 0.5


def to_rulers(points: np.ndarray, row: dict, bird) -> np.ndarray:
    """From fractions of the box to the rulers of the picture that the labelers saw."""
    matrix, box = np.reshape(row["matrix"], (2, 3)), np.array(row["box"])
    seen = ((points - 0.5) * box[2:] + box[:2]) * SIDE
    photo = (seen - matrix[:, 2]) @ np.linalg.inv(matrix[:, :2]).T
    x0, y0, x1, y1 = bird.area
    return (photo - [x0, y0]) / [x1 - x0, y1 - y0] * 100


@torch.inference_mode()
def said(head: Head, views: Views, at: torch.Tensor, limit: float = 0.0) -> dict:
    """The joints by view and bird, on the rulers. Those that the head takes for hidden are NaN."""
    head.eval()
    found: dict = {}
    for index in torch.arange(len(views.rows)).split(128):
        place, seen = head(*views.batch(index))
        points = decoded(place, at).numpy().astype(float)
        points[seen.numpy() < limit] = np.nan
        for k, each in zip(index.tolist(), points):
            row = views.rows[k]
            points_there = to_rulers(each, row, views.birds[row["bird"]])
            found.setdefault(row["view"], {})[row["bird"]] = points_there
    return found


def fit(views: Views, args, dev=None, log=None) -> Head:
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    head = Head(views.cells.shape[1], args.width, dropout=args.dropout)
    best = torch.optim.AdamW(head.parameters(), args.rate, weight_decay=args.decay)
    at = centers(views.cells.shape[-1], args.room)
    names = np.array([r["bird"] for r in views.rows])
    groups = [np.flatnonzero(names == name) for name in np.unique(names)]
    steps = args.steps
    mean = copy.deepcopy(head)
    totals, start, step = [], time.time(), 0
    while step < steps:
        # Each bird once in every round, in one of its views.
        order = rng.permutation(len(groups))
        for part in np.array_split(order, max(1, len(order) // args.batch)):
            if step >= steps:
                break
            index = torch.tensor([rng.choice(groups[g]) for g in part])
            for group in best.param_groups:
                warm = min(1, (step + 1) / 50)
                group["lr"] = args.rate * warm * (1 + np.cos(np.pi * step / steps)) / 2
            head.train()
            place, seen = head(*views.batch(index))
            total = loss(place, seen, views.points[index], views.visible[index], at)
            best.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            best.step()
            totals.append(float(total))
            keep = min(0.99, (step + 1) / (step + 10))
            with torch.no_grad():
                for a, b in zip(mean.state_dict().values(), head.state_dict().values()):
                    a.copy_(a * keep + b * (1 - keep) if a.is_floating_point() else b)
            step += 1
            if log and (step % 100 == 0 or step == steps):
                line = {"step": step, "loss": round(float(np.mean(totals[-100:])), 4)}
                line["seconds"] = round(time.time() - start)
                if dev:
                    mean.eval()
                    with torch.inference_mode():
                        place, seen = mean(*dev.batch(torch.arange(len(dev.rows))))
                        gap = loss(place, seen, dev.points, dev.visible, at)
                    line["dev"] = round(float(gap), 4)
                print(json.dumps(line), file=log, flush=True)
    return mean.eval()


def options() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dir", type=Path)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--labels", type=Path, nargs="+", required=True)
    parser.add_argument("--birds", type=int, default=600)
    parser.add_argument("--views", nargs="+", help="only these for training")
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--rate", type=float, default=3e-3)
    parser.add_argument("--decay", type=float, default=0.05)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--room", type=float, default=1.15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--out", type=Path)
    return parser


def main() -> None:
    args = options().parse_args()
    torch.set_num_threads(args.threads)
    birds = pd.read_parquet(args.dir / "birds.parquet")
    truth = read(args.labels)
    labeled = birds[birds.name.isin(truth)]
    train = Views(
        args.features,
        "train",
        labeled[labeled.split == "train"].head(args.birds),
        truth,
    )
    dev_birds = labeled[labeled.split == "dev"]
    dev = Views(args.features, "dev", dev_birds, truth)
    log = args.log.open("w") if args.log else None
    head = fit(train, args, dev, log)
    if args.out:
        torch.save({"head": head.state_dict(), "args": vars(args)}, args.out)
    at = centers(train.cells.shape[-1], args.room)
    for view, found in said(head, dev, at).items():
        rows = errors(found, truth, dev_birds)
        print(f"\n{view}: {len(found)} of {len(dev_birds)} birds")
        print(table(rows).to_string())
        for kind, group in rows.groupby("kind"):
            print(f"{kind:10}", table(group).loc["all"].to_dict())


if __name__ == "__main__":
    main()
