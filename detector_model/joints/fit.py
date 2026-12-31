"""Train the head for the joints on the stored features, and measure it on dev.

    python fit.py DIR --features FEATURES --labels LABELS.jsonl... --out RUN [--birds 600] [--seed 0]

It writes RUN/log.jsonl with the losses and the errors on dev after every few epochs, RUN/head.pt, the joints that it finds on dev
as RUN/dev-whole.jsonl and RUN/dev-close.jsonl, in the form of the labels, and the errors by joint and by kind of bird as
RUN/dev.json.
"""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from head import Head, centers, decoded, loss, ordered
from labels import NAMES, errors, in_photo, read, table

SIDE = 640


class Views:
    """The stored views of some birds, with the joints as fractions of the box that the detector found."""

    def __init__(self, features: Path, split: str, birds: pd.DataFrame, truth: dict):
        rows = [json.loads(line) for line in (features / f"{split}.jsonl").open()]
        by_name = {bird.name: bird for bird in birds.itertuples()}
        self.rows = [r for r in rows if r["found"] and r["bird"] in by_name]
        at = [r["at"] for r in self.rows]
        # The cells stay in the file, so that several runs share the memory for them.
        self.at = np.array(at)
        self.cells = np.load(features / f"{split}-cells.npy", "r")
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

    def only(self, names: list[str] | None, random: int) -> "Views":
        """Only the views whose first word is one of the names, and at most so many random ones for each bird."""

        def is_wanted(view: str) -> bool:
            kind, *rest = view.split()
            if kind == "random" and int(rest[0]) >= random:
                return False
            return names is None or kind in names

        few = copy.copy(self)
        keep = np.array([is_wanted(row["view"]) for row in self.rows])
        few.rows = [row for row, k in zip(self.rows, keep) if k]
        for name in ("at", "queries", "boxes", "points", "visible"):
            setattr(few, name, getattr(self, name)[keep])
        return few

    def on(self, device: str) -> "Views":
        """With all numbers in the memory of a GPU. On the CPU, the cells stay in their file."""
        if device == "cpu":
            return self
        moved = copy.copy(self)
        for name in ("queries", "boxes", "points", "visible"):
            setattr(moved, name, getattr(self, name).to(device))
        shape = (len(self.at), *self.cells.shape[1:])
        moved.cells = torch.empty(shape, dtype=torch.int8, device=device)
        for k in range(0, len(self.at), 512):
            part = torch.from_numpy(self.cells[self.at[k : k + 512]])
            moved.cells[k : k + 512] = part.to(device)
        moved.at = np.arange(len(self.at))
        return moved

    def batch(self, index):
        at = self.at[index.numpy()]
        cells = self.cells[at]
        if isinstance(cells, np.ndarray):
            cells = torch.from_numpy(cells)
        return cells.float() / 32, self.queries[index], self.boxes[index]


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
def outputs(head: Head, views: Views) -> tuple[torch.Tensor, torch.Tensor]:
    head.eval()
    parts = torch.arange(len(views.rows)).split(64)
    found = [head(*views.batch(index)) for index in parts]
    return torch.cat([place for place, _ in found]), torch.cat([s for _, s in found])


def said(place, seen, views: Views, at: torch.Tensor, limit: float = 0.0) -> dict:
    """The joints by view and bird, on the rulers. Those that the head takes for hidden are NaN."""
    found: dict = {}
    points = decoded(place, at).cpu().numpy().astype(float)
    points[seen.cpu().numpy() < limit] = np.nan
    for row, each in zip(views.rows, points):
        joints = to_rulers(each, row, views.birds[row["bird"]])
        found.setdefault(row["view"], {})[row["bird"]] = joints
    return found


def write(path: Path, found: dict) -> None:
    """Writes joints in the form of the labels."""
    with path.open("w") as file:
        for name, points in found.items():
            each = [
                None if np.isnan(x) else [x, y] for x, y in points.round(1).tolist()
            ]
            file.write(json.dumps({"photo": name, **dict(zip(NAMES, each))}) + "\n")


def summary(found_by_view: dict, truth: dict, birds: pd.DataFrame) -> dict:
    """A few numbers on dev, for the log."""
    found = {}
    for view, joints in found_by_view.items():
        rows = errors(joints, truth, birds)
        there = rows[rows.visible & rows.said].gap
        found[view] = {
            "median": round(float(there.median()), 2),
            "<10%": round(100 * float((there < 10).mean()), 1),
            "right": round(100 * float((rows.said == rows.visible).mean()), 1),
        }
    return found


def fit(views: Views, args, look=None, log=None) -> Head:
    """`look` returns numbers for the log from a head."""
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    head = Head(
        views.cells.shape[1],
        args.width,
        args.dilations,
        args.dropout,
        args.heat,
        args.judge,
    ).to(args.device)
    best = torch.optim.AdamW(head.parameters(), args.rate, weight_decay=args.decay)
    at = centers(views.cells.shape[-1], args.room).to(args.device)
    names = np.array([r["bird"] for r in views.rows])
    groups = [np.flatnonzero(names == name) for name in np.unique(names)]
    parts = max(1, round(len(groups) / args.batch))
    steps, mean, start, step = args.epochs * parts, copy.deepcopy(head), time.time(), 0
    for epoch in range(1, args.epochs + 1):
        # Each bird once in every epoch, in one of its views.
        totals = []
        for part in np.array_split(rng.permutation(len(groups)), parts):
            index = torch.tensor([rng.choice(groups[g]) for g in part])
            for group in best.param_groups:
                warm = min(1, (step + 1) / 50)
                group["lr"] = args.rate * warm * (1 + np.cos(np.pi * step / steps)) / 2
            head.train()
            place, seen = head(*views.batch(index))
            points, visible = views.points[index], views.visible[index]
            total = loss(
                place,
                seen,
                points,
                visible,
                at,
                args.spread,
                weight=args.weight,
                fixed=args.fixed,
            )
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
        if log and (epoch % args.every == 0 or epoch in (1, args.epochs)):
            line = {"epoch": epoch, "step": step, "loss": round(np.mean(totals), 4)}
            line["seconds"] = round(time.time() - start, 1)
            print(json.dumps(line | (look(mean) if look else {})), file=log, flush=True)
    return mean.eval()


def options() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dir", type=Path)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--labels", type=Path, nargs="+", required=True)
    parser.add_argument("--birds", type=int, default=600)
    parser.add_argument("--views", nargs="+", help="whole, close or random")
    parser.add_argument("--random", type=int, default=1000, help="random views")
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--dilations", type=int, nargs="+", default=[1, 2, 4, 1])
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=125)
    parser.add_argument("--every", type=int, default=4, help="epochs between results")
    parser.add_argument("--rate", type=float, default=3e-3)
    parser.add_argument("--decay", type=float, default=0.05)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--room", type=float, default=1.15)
    parser.add_argument("--heat", type=float, default=1.0)
    parser.add_argument("--spread", type=float, default=0.035)
    parser.add_argument("--weight", type=float, default=0.5, help="of the visibility")
    parser.add_argument("--fixed", action="store_true", help="a fixed order of sides")
    parser.add_argument("--judge", action="store_true", help="see head.py")
    parser.add_argument("--keep", type=float, default=0.99, help="of the mean head")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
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
    train = train.only(args.views, args.random)
    at = centers(train.cells.shape[-1], args.room).to(args.device)
    train, dev = train.on(args.device), dev.on(args.device)
    if args.fixed:
        train.points = ordered(train.points)
        train.visible = train.points[..., 0].isfinite()

    def look(head: Head) -> dict:
        found = outputs(head, dev)
        gap = loss(*found, dev.points, dev.visible, at, args.spread)
        joints = said(*found, dev, at)
        return {"dev": round(float(gap), 4), **summary(joints, truth, dev_birds)}

    args.out.mkdir(parents=True, exist_ok=True)
    kept = {k: v for k, v in vars(args).items() if not isinstance(v, (Path, list))}
    kept |= {"dilations": args.dilations, "views": args.views}
    print(len({r["bird"] for r in train.rows}), "birds,", len(train.rows), "views")
    with (args.out / "log.jsonl").open("w") as log:
        print(json.dumps(kept), file=log)
        head = fit(train, args, look, log)
    weights = {key: value.cpu() for key, value in head.state_dict().items()}
    torch.save({"head": weights, "args": kept}, args.out / "head.pt")
    results = {}
    for view, found in said(*outputs(head, dev), dev, at).items():
        rows = errors(found, truth, dev_birds)
        write(args.out / f"dev-{view}.jsonl", found)
        print(f"\n{view}: {len(found)} of {len(dev_birds)} birds")
        print(table(rows).to_string())
        results[view] = {"all": table(rows).to_dict("index")}
        for kind, group in rows.groupby("kind"):
            print(f"{kind:10}", table(group).loc["all"].to_dict())
            results[view][kind] = table(group).to_dict("index")
    (args.out / "dev.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
