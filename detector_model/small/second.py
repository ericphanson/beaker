"""A second look: a tiny network that sees the close-up of each uncertain bird and corrects its score.

    python second.py candidates --data DIR --dfine D-FINE --checkpoint final.pth     the detector's birds on training photos
    python second.py train --data DIR --dfine D-FINE --out DIR                       HGNetV2-B0 on their close-ups
    python second.py dev --data DIR --dfine D-FINE --out DIR NAME                    new scores for dev-NAME.parquet

The network's answer is added to the log odds of the detector, so it only learns what the detector does not see.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(HERE.parent),
    str(HERE.parents[1] / "evaluation" / "detector" / "small"),
]
import dev  # noqa: E402
import teachers  # noqa: E402
from data import BIRD, Pack, decode, photometric  # noqa: E402
from label import EMPTY  # noqa: E402
from teachers import area, distinct, iou, shared  # noqa: E402

LEAST, MOST = 0.1, 0.97  # scores that get a second look
SIDE, WIDE = 224, 1.4  # pixels of a close-up, and how much larger than the box it is
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class Whole(Dataset):
    def __init__(self, pack: Pack, rows, side: int):
        self.pack, self.rows, self.side = pack, rows, side

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, k: int):
        cv2.setNumThreads(1)
        i = int(self.rows[k])
        photo = decode(self.pack.jpeg(i), self.side, self.pack.shape(i))
        how = cv2.INTER_AREA if max(photo.shape) > self.side else cv2.INTER_LINEAR
        return i, cv2.resize(photo, (self.side, self.side), interpolation=how)


def second_boxes(boxes: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Which boxes lie half on, or almost inside, a box with a higher score: a close-up can't tell that they are doubles."""
    higher = scores[None] > scores[:, None]
    inside = shared(boxes, boxes) / area(boxes).clip(1e-9)[:, None]
    return (higher & ((iou(boxes, boxes) >= 0.5) | (inside > 0.8))).any(1)


def candidates(args) -> None:
    pack = Pack(args.data / args.labels, "train")
    rng = np.random.default_rng(0)
    rows = np.sort(rng.permutation(len(pack))[: args.photos])
    ask = dev.opened(f"{args.checkpoint}@{args.side}", args.dfine)
    found, since = [], time.time()
    loader = DataLoader(
        Whole(pack, rows, args.side), 32, num_workers=args.workers, collate_fn=list
    )
    for n, some in enumerate(loader):
        boxes, scores, *_ = ask(np.stack([p for _, p in some]))
        for (i, _), b, s in zip(some, boxes, scores, strict=True):
            b = np.concatenate([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1)
            good = np.flatnonzero(s[:, BIRD] >= LEAST)
            good = good[distinct(b[good], s[good, BIRD], 0.7)]
            if not len(good):
                continue
            b, s = b[good].clip(0, 1), s[good, BIRD]
            r = pack.table.iloc[i]
            size = np.array([r.width, r.height] * 2, float)
            truth = np.reshape(r.boxes, (-1, 4)) / size
            truth = truth[np.asarray(r.classes) == BIRD]
            skip = np.reshape(r.ignore, (-1, 4)) / size
            skip = skip[np.isin(np.asarray(r.ignore_classes), (BIRD, -1))]
            fit = iou(b, truth).max(1, initial=0)
            hidden = (shared(b, skip) / area(b).clip(1e-9)[:, None]).max(1, initial=0)
            # 1: a bird, 0: none, -1: nobody knows, only loosely around a bird, or a second box of one
            kind = np.where(
                fit >= 0.5, 1, np.where((hidden > 0.5) | (fit > 0.3), -1, 0)
            )
            kind[second_boxes(b, s)] = -1
            found += [(i, *box, x, k) for box, x, k in zip(b, s, kind, strict=True)]
        if n % 500 == 499:
            print(32 * (n + 1), "photos", round(time.time() - since), "s", flush=True)
    names = ["row", "x0", "y0", "x1", "y1", "score", "bird"]
    table = pd.DataFrame(found, columns=names)
    table["source"] = pack.table.source.to_numpy()[table.row]
    table.to_parquet(args.data / "candidates.parquet")
    middling = table[table.score.between(LEAST, MOST)]
    print(middling.groupby(["source", "bird"]).size().unstack())


def close_up(photo: np.ndarray, box: np.ndarray, side: int) -> np.ndarray:
    """A square around the box, given in shares of the photo. What lies outside the photo is gray."""
    height, width = photo.shape[:2]
    x0, y0, x1, y1 = box * [width, height, width, height]
    half = max(x1 - x0, y1 - y0, 4) * WIDE / 2
    x, y, scale = (x0 + x1) / 2, (y0 + y1) / 2, side / (2 * half)
    if scale < 0.6:  # shrink first, against moiré
        left, top = max(int(x - half) - 2, 0), max(int(y - half) - 2, 0)
        piece = photo[top : int(y + half) + 3, left : int(x + half) + 3]
        size = [max(1, round(n * scale)) for n in (piece.shape[1], piece.shape[0])]
        ratio = np.array(size) / [piece.shape[1], piece.shape[0]]
        photo = cv2.resize(piece, size, interpolation=cv2.INTER_AREA)
        x, y = (x - left) * ratio[0], (y - top) * ratio[1]
        half, scale = half * ratio[0], 1.0
    turn = np.array(
        [[scale, 0, side / 2 - x * scale], [0, scale, side / 2 - y * scale]]
    )
    return cv2.warpAffine(
        photo,
        turn,
        (side, side),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(114, 114, 114),
    )


def facts(box: np.ndarray, score: float, shape) -> np.ndarray:
    """What the network is told besides the pixels: the detector's log odds, and the shape and size of the box."""
    w, h = max(box[2] - box[0], 1e-4), max(box[3] - box[1], 1e-4)
    odds = np.log(np.clip(score, 1e-4, 1 - 1e-4) / (1 - np.clip(score, 1e-4, 1 - 1e-4)))
    long = np.log(max(w * shape[1], h * shape[0]) / 100)
    return np.float32(
        [odds, np.log(w * h) / 4, long, np.log(w * shape[1] / (h * shape[0]))]
    )


class CloseUps(Dataset):
    def __init__(self, pack: Pack, table: pd.DataFrame, side: int):
        self.pack, self.side = pack, side
        self.boxes = table[["x0", "y0", "x1", "y1"]].to_numpy(float)
        self.rows, self.score = table.row.to_numpy(), table.score.to_numpy()
        self.bird = table.bird.to_numpy()

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, item):
        cv2.setNumThreads(1)
        k, seed = item
        rng, i, box = np.random.default_rng(seed), int(self.rows[k]), self.boxes[k]
        long = max((box[2:] - box[:2]).max(), 0.02) * WIDE
        shape = self.pack.shape(i)
        photo = decode(self.pack.jpeg(i), int(self.side / long), shape)
        told = facts(box, self.score[k], shape)
        size = box[2:] - box[:2]
        box = box + np.tile(size, 2) * rng.uniform(-0.08, 0.08, 4)
        view = close_up(photo, box, self.side)
        if rng.random() < 0.5:
            view = view[:, ::-1]
        return photometric(np.ascontiguousarray(view), rng), told, self.bird[k]


class Second(nn.Module):
    def __init__(self, dfine: Path):
        super().__init__()
        sys.path.insert(0, str(dfine))
        from src.nn.backbone.hgnetv2 import HGNetv2

        self.eyes = HGNetv2(
            "B0", return_idx=[2, 3], pretrained=False, freeze_at=-1, freeze_norm=False
        )
        wide = sum(self.eyes._out_channels[2:])
        self.told = nn.Sequential(nn.Linear(3, 32), nn.ReLU())
        self.last = nn.Sequential(nn.Dropout(0.2), nn.Linear(wide + 32, 1))
        self.trust = nn.Parameter(torch.tensor(1.0))
        nn.init.zeros_(self.last[1].weight), nn.init.zeros_(self.last[1].bias)

    def forward(self, views: torch.Tensor, told: torch.Tensor) -> torch.Tensor:
        maps = self.eyes(views)
        seen = torch.cat([m.mean((2, 3)) for m in maps] + [self.told(told[:, 1:])], 1)
        return self.trust * told[:, 0] + self.last(seen)[:, 0].float()


def shown(views: torch.Tensor) -> torch.Tensor:
    mean, std = (
        torch.tensor(v, device="cuda").view(1, 3, 1, 1) * 255 for v in (MEAN, STD)
    )
    views = views.cuda(non_blocking=True).permute(0, 3, 1, 2).float()
    return ((views - mean) / std).to(memory_format=torch.channels_last)


def train(args) -> None:
    pack = Pack(args.data / args.labels, "train")
    table = pd.read_parquet(args.data / "candidates.parquet")
    table = table[table.score.between(LEAST, MOST) & (table.bird >= 0)]
    # Naturalists' photos and flocks have most candidates: no source gives more than a quarter of the samples.
    empty = table.source.isin(EMPTY)
    group = np.where(empty, "none", table.source)
    share = pd.Series(group).value_counts(normalize=True)
    aim = (share.clip(upper=0.25) / share.clip(upper=0.25).sum()).to_dict()
    weight = pd.Series(group).map(lambda g: aim[g] / share[g]).to_numpy()
    # A photo with fifty candidates counts like one with five.
    many = table.groupby("row").row.transform("size").to_numpy()
    weight = weight * np.minimum(1, 5 / many)
    rng = np.random.default_rng(0)
    order = rng.choice(len(table), args.photos, p=weight / weight.sum())
    data = CloseUps(pack, table, args.side)
    model = Second(args.dfine)
    first = torch.hub.load_state_dict_from_url(
        "https://github.com/Peterande/storage/releases/download/dfinev1.0/PPHGNetV2_B0_stage1.pth",
        map_location="cpu",
    )
    model.eyes.load_state_dict(first, strict=False)
    model.cuda().train().to(memory_format=torch.channels_last)
    ema = torch.optim.swa_utils.AveragedModel(
        model,
        multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999),
        use_buffers=True,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    steps = args.photos // args.batch
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, args.lr, total_steps=steps + 1, pct_start=0.05
    )
    batches = [
        [(int(k), int(s)) for k, s in zip(b, rng.integers(0, 2**31, len(b)))]
        for b in np.array_split(order[: steps * args.batch], steps)
    ]
    loader = DataLoader(
        data, batch_sampler=batches, num_workers=args.workers, pin_memory=True
    )
    since, total, plain = time.time(), 0.0, 0.0
    for n, (views, told, bird) in enumerate(loader, 1):
        told, bird = told.cuda(), bird.cuda().float()
        with torch.autocast("cuda", torch.bfloat16):
            said = model(shown(views), told)
        loss = F.binary_cross_entropy_with_logits(said.float(), bird)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        ema.update_parameters(model)
        total += loss.detach()
        plain += F.binary_cross_entropy_with_logits(told[:, 0], bird)
        if n % 200 == 0:
            speed = round(n * args.batch / (time.time() - since))
            print(n, "loss", round(float(total) / 200, 4), "detector alone",
                  round(float(plain) / 200, 4), speed, "a second", flush=True)  # fmt: skip
            total = plain = 0.0
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"model": ema.module.state_dict()}, args.out / "second.pth")


def rescore(args) -> None:
    """New scores for the candidates on the development photos."""
    found = pd.read_parquet(args.data / f"dev-{args.name}.parquet")
    model = Second(args.dfine)
    model.load_state_dict(torch.load(args.out / "second.pth")["model"])
    model.cuda().eval()
    birds = found[found.kind == BIRD]
    corners = ["x0", "y0", "x1", "y1"]
    doubles = np.concatenate(
        [
            some.index[
                second_boxes(some[corners].to_numpy(float), some.score.to_numpy())
            ]
            for _, some in birds.groupby("id")
        ]
    )
    chosen = birds[birds.score.between(LEAST, MOST) & ~birds.index.isin(doubles)]
    new, groups = found.score.astype(float), list(chosen.groupby("id"))

    class Views(Dataset):
        def __len__(self):
            return len(groups)

        def __getitem__(self, k):
            cv2.setNumThreads(1)
            key, some = groups[k]
            photo = cv2.imread(
                str(args.data / "photos" / f"{key}.jpg"),
                cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
            )[..., ::-1]
            boxes = some[["x0", "y0", "x1", "y1"]].to_numpy(float)
            views = [close_up(photo, b, args.side) for b in boxes]
            told = [facts(b, s, photo.shape) for b, s in zip(boxes, some.score)]
            return some.index.to_numpy(), np.stack(views), np.stack(told)

    for index, views, told in DataLoader(
        Views(), batch_size=None, num_workers=args.workers
    ):
        with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
            said = [
                model(shown(v), t.cuda()).float()
                for v, t in zip(views.split(128), told.split(128), strict=True)
            ]
        new[index.numpy()] = torch.cat(said).sigmoid().cpu().numpy()
    found["score"] = new
    found.to_parquet(args.data / f"dev-{args.name}-second.parquet")
    photos = teachers.photos(args.data)
    for name in (args.name, f"{args.name}-second"):
        table = pd.read_parquet(args.data / f"dev-{name}.parquet")
        print(name, json.dumps(dev.birds(table, photos, args.false)[0]))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    all_ = {"candidates": candidates, "train": train, "dev": rescore}
    made = {name: commands.add_parser(name) for name in all_}
    for one in made.values():
        one.add_argument("--data", type=Path, required=True)
        one.add_argument("--dfine", type=Path, required=True)
        one.add_argument("--labels", default="small.parquet")
        one.add_argument("--workers", type=int, default=12)
    made["candidates"].add_argument("--checkpoint", type=Path, required=True)
    made["candidates"].add_argument("--photos", type=int, default=100_000)
    made["candidates"].add_argument("--side", type=int, default=672)
    for name in ("train", "dev"):
        made[name].add_argument("--out", type=Path, required=True)
        made[name].add_argument("--side", type=int, default=SIDE)
    made["train"].add_argument("--photos", type=int, default=800_000)
    made["train"].add_argument("--batch", type=int, default=256)
    made["train"].add_argument("--lr", type=float, default=1e-3)
    made["dev"].add_argument("name")
    made["dev"].add_argument("--false", type=float, default=dev.FALSE)
    args = parser.parse_args()
    args.data, args.dfine = args.data.resolve(), args.dfine.resolve()
    all_[args.command](args)


if __name__ == "__main__":
    main()
