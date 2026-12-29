"""Label many photos quickly with the teachers of the small detector, on one GPU.

    python teach.py see --data DIR --list new.parquet --checkpoint final.pth --small v1.pth --dfine D-FINE --heads heads.npz
    python teach.py label --data DIR --list new.parquet --checkpoint final.pth --out labels.parquet

`see` runs every detector once on each photo and keeps all boxes from a score of 0.05: the present detector on the whole
photo (with poses and habitat) and on its quarters, D-FINE-X with all classes, and the first small detector, which tells
hard photos from easy ones. It does what `poses`, `birds` and `others` of label.py do, about ten times as fast: threads
decode, the GPU resizes, and every network sees batches in half precision. `label` follows
the rules of label.py, by calling its functions `parts` and `join`, and adds a column `soft` with all boxes of the teachers.
"""

import argparse
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(HERE.parent),
    str(HERE.parents[1] / "evaluation" / "detector" / "small"),
]
from data import BIRD, Pack, decode  # noqa: E402
from teachers import LEAST, QUARTERS, WHOLE  # noqa: E402

NOW, LARGE, SMALL = 576, 640, 672
OTHER = 0.15  # the least score of other classes than birds
COCO_BIRD = 14
CORNERS = ["x0", "y0", "x1", "y1"]
# The quarters show small birds. Where people say that there are no birds, they could only add mistakes, and they are not
# worth their time if all birds in the whole photo are longer than CLOSE_ENOUGH of its side.
CLOSE_ENOUGH = 0.25
NO_QUARTERS = ("inat-other", "coco-other", "nonbirds", "coco-nobird")
SURELY = ("openimages-2", "openimages-said", "inat-birds", "coco-bird-2")  # have birds
# Where people say that there is a bird, the best box of the teachers is a label from this score on, not only from 0.7 on.
# In Open Images it is not: a third of such boxes there are on drawings and sculptures of birds.
BEST = 0.5
BATCH = 32


class Present:
    """The present detector, with the poses and habitats of heads.npz (see ../heads.py)."""

    def __init__(self, checkpoint: Path, heads: Path | None = None):
        from model import load

        self.net = load(checkpoint).cuda().eval()
        self.mean, self.std = (
            torch.tensor(v, device="cuda").view(1, 3, 1, 1)
            for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        )
        self.heads = None
        if heads:
            stored = np.load(heads)
            assert str(stored["pose_inputs"]) == "box+below:b9+b12"
            assert str(stored["habitat_inputs"]) == "all:b9+b12"
            self.heads = {
                k: torch.tensor(v, device="cuda", dtype=torch.float32)
                for k, v in stored.items()
                if k.endswith(("mean", "scale", "weight0", "weight1", "bias0", "bias1"))
            }
            self.maps = []
            encoder = self.net.backbone[0].encoder
            encoder.register_forward_hook(lambda m, i, out: self.maps.append(out))
        backbone = self.net.backbone[0]
        backbone.encoder.encoder = torch.compile(backbone.encoder.encoder)
        backbone.projector = torch.compile(backbone.projector)

    def __call__(self, photos: torch.Tensor, places: bool = False) -> dict:
        if self.heads:
            self.maps.clear()
        with torch.autocast("cuda", torch.float16):
            out = self.net((photos - self.mean) / self.std)
        found = {
            "score": out["pred_logits"].float().sigmoid(),
            "boxes": out["pred_boxes"].float(),
            "turned": out["pred_orient"].float(),
        }
        if places:
            tokens = torch.cat([m.float() for m in self.maps[0][2:4]], 1)
            tokens = tokens.flatten(2).transpose(1, 2)  # photos, patches, b9 and b12
            found["habitat"] = self.head("habitat", tokens.mean(1))
            low = (found["boxes"][..., :2] - found["boxes"][..., 2:] / 2).clamp(0, 1)
            high = (found["boxes"][..., :2] + found["boxes"][..., 2:] / 2).clamp(0, 1)
            border = 0.25 * (high - low).max(-1, keepdim=True).values
            box = covered(low, high)
            wide_low, wide_high = low - border, high + border
            below = covered(
                torch.stack([wide_low[..., 0], high[..., 1]], -1), wide_high
            )
            some = [average(w, tokens) for w in (box, below + 1e-3 * box)]
            found["pose"] = self.head("pose", torch.cat(some, -1))
        return found

    def head(self, task: str, x: torch.Tensor) -> torch.Tensor:
        h = self.heads
        x = (x - h[f"{task}_mean"]) / h[f"{task}_scale"]
        x = x @ h[f"{task}_weight0"] + h[f"{task}_bias0"]
        if f"{task}_weight1" in h:
            x = F.gelu(x) @ h[f"{task}_weight1"] + h[f"{task}_bias1"]
        return x.softmax(-1)


def covered(low: torch.Tensor, high: torch.Tensor, grid: int = 36) -> torch.Tensor:
    """The share of each patch that a box covers: photos, boxes, patches."""
    edges = torch.arange(grid + 1, device=low.device) / grid
    share = torch.minimum(high[..., None], edges[1:])
    share = ((share - torch.maximum(low[..., None], edges[:-1])) * grid).clamp(0, 1)
    return (share[:, :, 1, :, None] * share[:, :, 0, None, :]).flatten(2)


def average(weights: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    weights = weights + 1e-6
    return weights @ tokens / weights.sum(-1, keepdim=True)


def large(dfine: Path):
    """D-FINE-X: scores of the 80 classes of COCO, and boxes."""
    import os

    sys.path.insert(0, str(dfine))
    os.chdir(dfine)
    from src.core import YAMLConfig

    config = YAMLConfig(
        "configs/dfine/objects365/dfine_hgnetv2_x_obj2coco.yml",
        eval_spatial_size=[LARGE, LARGE],
    )
    config.yaml_cfg["HGNetv2"]["pretrained"] = False
    state = torch.load("dfine_x_obj2coco.pth", map_location="cpu", weights_only=False)
    state = state["ema"]["module"] if "ema" in state else state["model"]
    own = config.model.state_dict()  # anchors depend on the input size
    config.model.load_state_dict(
        {k: v for k, v in state.items() if v.shape == own[k].shape}, strict=False
    )
    model = config.model.deploy().cuda().to(memory_format=torch.channels_last)
    model.backbone = torch.compile(model.backbone)
    model.encoder = torch.compile(model.encoder)

    def ask(photos: torch.Tensor):
        with torch.autocast("cuda", torch.float16):
            out = model(photos.to(memory_format=torch.channels_last))
        return out["pred_logits"].float().sigmoid(), out["pred_boxes"].float()

    return ask


def first(checkpoint: Path, dfine: Path):
    """The first small detector."""
    from network import build, load

    model = build(dfine)
    load(model, torch.load(checkpoint, map_location="cpu", weights_only=False)["ema"])
    model = model.cuda().eval().to(memory_format=torch.channels_last)
    model.net.backbone = torch.compile(model.net.backbone)
    model.net.encoder = torch.compile(model.net.encoder)

    def ask(photos: torch.Tensor):
        with torch.autocast("cuda", torch.float16):
            out = model(photos.to(memory_format=torch.channels_last))
        return out["pred_logits"].float().sigmoid(), out["pred_boxes"].float()

    return ask


def resized(photo: torch.Tensor, region, side: int) -> torch.Tensor:
    """A part of a photo (a tensor of bytes, rows first) as a square."""
    height, width = photo.shape[:2]
    x0, y0, x1, y1 = region
    part = photo[
        int(y0 * height) : round(y1 * height), int(x0 * width) : round(x1 * width)
    ]
    part = part.permute(2, 0, 1)[None].float()
    shrinks = max(part.shape[2:]) > side
    part = F.interpolate(part, (side, side), mode="bilinear", antialias=shrinks)
    return part.round().clamp(0, 255).byte()  # a quarter of the memory while it waits


def reader(pack: Pack, rows, make, threads: int, ahead: int = 128):
    """What `make` returns for each row, in any order, from threads that decode and copy to the GPU."""
    todo, done = iter(rows), queue.Queue(ahead)
    lock = threading.Lock()

    def run() -> None:
        while True:
            with lock:
                i = next(todo, None)
            if i is None:
                done.put(None)
                return
            try:
                done.put((i, make(pack, i)))
            except cv2.error:
                print("cannot decode row", i, flush=True)

    for _ in range(threads):
        threading.Thread(target=run, daemon=True).start()
    for _ in range(threads):
        while (item := done.get()) is not None:
            yield item


def on_gpu(pack: Pack, i: int, longest: int | None = 1000) -> torch.Tensor:
    return torch.from_numpy(decode(pack.jpeg(i), longest, pack.shape(i))).cuda(
        non_blocking=True
    )


def corners(boxes: torch.Tensor) -> torch.Tensor:
    middle, half = boxes[..., :2], boxes[..., 2:] / 2
    return torch.cat([middle - half, middle + half], -1).clamp(0, 1)


def report(done: int, total: int, since: float) -> None:
    speed = done / (time.time() - since)
    left = (total - done) / speed / 60
    print(
        f"{done} of {total}, {speed:.0f} photos/s, {left:.0f} minutes left", flush=True
    )


def see(args) -> None:
    pack = Pack(args.data / args.list)
    now = Present(args.checkpoint, args.heads)
    small, big = first(args.small, args.dfine), large(args.dfine)
    source = pack.table.source.to_numpy()
    rows = np.arange(len(pack.table))
    if args.part:
        k, n = map(int, args.part.split("/"))
        rows = rows[k::n]
    rows = rows[: args.first]
    found = {
        name: [] for name in ("now", "quarters", "x", "others", "small", "habitat")
    }

    def views(pack, i):
        photo = on_gpu(pack, i)
        four = () if source[i] in NO_QUARTERS else QUARTERS
        return [
            resized(photo, WHOLE[0], NOW),
            resized(photo, WHOLE[0], LARGE),
            resized(photo, WHOLE[0], SMALL),
            torch.cat([resized(photo, q, NOW) for q in four]) if four else None,
        ]

    def keep(name: str, ids: torch.Tensor, mask: torch.Tensor, *values) -> None:
        photo, query = mask.nonzero(as_tuple=True)
        columns = [ids[photo][:, None], *(v[photo, query] for v in values)]
        columns = [c if c.ndim == 2 else c[:, None] for c in columns]
        found[name].append(torch.cat([c.float() for c in columns], 1).cpu().numpy())

    quarters, of = [], []
    inner = torch.tensor(
        [[x0 > 0, y0 > 0, x1 < 1, y1 < 1] for x0, y0, x1, y1 in QUARTERS], device="cuda"
    )
    corner = torch.tensor([[q[0], q[1]] * 2 for q in QUARTERS], device="cuda")

    def look_closer(least: int) -> None:
        nonlocal quarters, of
        while len(quarters) >= max(least, 1):
            some, ids = torch.cat(quarters[: BATCH // 2]) / 255, of[: BATCH // 2]
            quarters, of = quarters[BATCH // 2 :], of[BATCH // 2 :]
            out = now(some)
            boxes, score = corners(out["boxes"]), out["score"][..., BIRD]
            part = torch.arange(len(some), device="cuda") % 4
            # A box that the inner edge of a quarter cuts does not count.
            cut = torch.cat([boxes[..., :2] < 0.01, boxes[..., 2:] > 0.99], -1)
            cut = (cut & inner[part][:, None]).any(-1)
            boxes = boxes * 0.6 + corner[part][:, None]
            ids = torch.tensor(ids, device="cuda").repeat_interleave(4)
            keep("quarters", ids, (score >= LEAST) & ~cut, boxes, score)

    waiting, since, count = [], time.time(), 0

    def look() -> None:
        ids = torch.tensor([i for i, _ in waiting], device="cuda")
        whole, middle, wide = (
            torch.cat([v[k] for _, v in waiting]) / 255 for k in range(3)
        )
        out = now(whole, places=True)
        score = out["score"][..., BIRD]
        keep("now", ids, score >= LEAST, corners(out["boxes"]), score, out["pose"])
        found["habitat"].append(
            torch.cat([ids[:, None].float(), out["habitat"]], 1).cpu().numpy()
        )
        scores, large_boxes = big(middle)
        boxes, birds = corners(large_boxes), scores[..., COCO_BIRD]
        keep("x", ids, birds >= LEAST, boxes, birds)
        best, kind = scores.max(-1)
        keep("others", ids, best >= OTHER, boxes, best, kind)
        scores, boxes = small(wide)
        bird, other = scores[..., BIRD], scores[..., 4:].amax(-1)
        keep("small", ids, bird >= LEAST, corners(boxes), bird, other)
        area = [
            ((b := corners(o))[..., 2:] - b[..., :2]).prod(-1).sqrt()
            for o in (out["boxes"], large_boxes)
        ]
        tiny = ((score >= LEAST) & (area[0] < CLOSE_ENOUGH)).any(1)
        tiny |= ((birds >= LEAST) & (area[1] < CLOSE_ENOUGH)).any(1)
        nothing = ~(score >= LEAST).any(1) & torch.tensor(
            [source[i] in SURELY for i, _ in waiting], device="cuda"
        )
        for (i, v), closer in zip(waiting, (tiny | nothing).tolist(), strict=True):
            if v[3] is not None and closer:
                quarters.append(v[3])
                of.append(i)

    with torch.inference_mode():
        for i, some in reader(pack, rows, views, args.workers):
            waiting.append((int(i), some))
            if len(waiting) == BATCH:
                look()
                waiting = []
                look_closer(BATCH // 2)
                count += BATCH
                if count % (100 * BATCH) == 0:
                    report(count, len(rows), since)
        if waiting:
            look()
        look_closer(1)
    print(f"{len(rows)} photos in {time.time() - since:.0f} s")
    more = {
        "now": [f"p{k}" for k in range(6)],
        "others": ["class"],
        "small": ["other"],
    }
    tail = f"-{args.part.replace('/', '-of-')}" if args.part else ""
    for name, parts in found.items():
        columns = ["row", *CORNERS, "score", *more.get(name, [])]
        if name == "habitat":
            columns = ["row", *(f"h{k}" for k in range(10))]
        table = np.concatenate(parts) if parts else np.zeros((0, len(columns)))
        table = pd.DataFrame(table, columns=columns)
        # The number of a photo in the list changes, its name does not.
        table.insert(0, "id", pack.table.id.to_numpy()[table.pop("row").to_numpy(int)])
        table.to_parquet(args.data / f"see-{name}{tail}.parquet")


# --- the labels ---------------------------------------------------------------------------------------------------------

# Which source of label.py has the same rules. In "inat-flocks-2", birds that both teachers are sure about get a label, and
# less certain ones are ignored. In "coco-bird", people labeled all birds, and other boxes of the teachers are ignored.
LIKE = {
    "openimages-2": "openimages",
    "openimages-said": "inat-flocks-2",
    "inat-birds": "inat-flocks-2",
    "coco-bird-2": "coco-bird",
    "openimages-other": "coco-bird",
    "openimages-nobird-2": "openimages-nobird",
    "inat-other": "nonbirds",
    "coco-other": "coco-nobird",
}


COULD_BE_BIRDS = [
    "Bird",
    "Blue jay",
    "Canary",
    "Chicken",
    "Duck",
    "Eagle",
    "Falcon",
    "Goose",
    "Magpie",
    "Ostrich",
    "Owl",
    "Parrot",
    "Penguin",
    "Raven",
    "Sparrow",
    "Swan",
    "Turkey",
    "Woodpecker",
    "Animal",
    "Toy",
    "Doll",
    "Sculpture",
    "Bronze sculpture",
]


def rules(table: pd.DataFrame) -> pd.Series:
    like = table.source.map(LIKE).fillna(table.source)
    traps = table.source == "camera-traps"
    birds = table.what.fillna("").str.startswith("bird")
    like = like.mask(traps & birds, "inat-flocks-2")
    return like.mask(traps & ~birds, "openimages-nobird")


def not_explained(found: pd.DataFrame, data: Path) -> pd.DataFrame:
    """Leave out what a teacher took for a bird where people drew a box and said it is a fish, a plane or something else."""
    path = data / "people-boxes.parquet"  # id, class name and corners as shares
    if not path.exists():
        return found
    people = pd.read_parquet(path)
    people = people[~people.name.isin(COULD_BE_BIRDS)]
    both = found.reset_index()[["index", "id", *CORNERS]].merge(people, on="id")
    a, b = (both[[f"{c}_{k}" for c in CORNERS]].to_numpy(float) for k in "xy")
    low, high = np.maximum(a[:, :2], b[:, :2]), np.minimum(a[:, 2:], b[:, 2:])
    common = (high - low).clip(0).prod(1)
    areas = [(c[:, 2:] - c[:, :2]).prod(1) for c in (a, b)]
    same = common / (sum(areas) - common).clip(1e-9) >= 0.5
    return found.drop(index=both["index"][same].unique())


def seen(data: Path, name: str) -> pd.DataFrame:
    parts = [pd.read_parquet(p) for p in sorted(data.glob(f"see-{name}*.parquet"))]
    return pd.concat(parts, ignore_index=True)


def label_all(args) -> None:
    """Write the files that `parts` and `join` of label.py read, and call them."""
    import label

    table = pd.read_parquet(args.data / args.list)
    names = table.source.copy()
    work = args.data / f"label-{args.out.removesuffix('.parquet')}"
    work.mkdir(exist_ok=True)
    labeled = "trust" in table  # photos of the first attempt keep their labels
    like = table.assign(split="train")
    if not labeled:
        like["source"], like["known"] = rules(table), 1
        like["classes"] = [np.zeros(len(b) // 4, np.int8) for b in table.boxes]
        like["orient"] = [np.full(len(b) // 4, np.nan, np.float32) for b in table.boxes]
        like["ignore"] = table["skip"]
        like["ignore_classes"] = [
            np.full(len(b) // 4, -1, np.int8) for b in table["skip"]
        ]
    like.to_parquet(work / "train-all.parquet")
    photos = work / "train.bin"
    if not photos.exists():
        name = args.list.partition(".")[0].partition("-")[0]
        photos.symlink_to(args.data / f"{name}.bin")
    row = pd.Series(np.arange(len(table)), index=table.id)
    files = {
        "now": "now-whole",
        "quarters": "now-quarters",
        "x": "dfine-x",
        "others": "others",
        "habitat": "habitat",
    }
    for name, file in files.items():
        one = seen(args.data, name)
        one = one[one.id.isin(row.index)]
        if name in ("now", "quarters", "x"):
            before, one = len(one), not_explained(one, args.data)
            print(name, before - len(one), "of", before, "boxes are other things")
        one.insert(0, "row", row[one.pop("id")].to_numpy())
        one.to_parquet(work / f"{file}.parquet")

    def loader(pack, rows, make, workers, batch=16):
        some = []
        for i, made in reader(pack, rows, make, workers, 128):
            some.append((i, *made))
            if len(some) == batch:
                yield some
                some = []
        if some:
            yield some

    if labeled:
        table["soft"] = soft(work, table)
        table["missed"], table["wrong"] = mistakes(table, seen(args.data, "small"))
        table.to_parquet(args.data / args.out)
        return
    every = label.teacher_birds
    drawn = names == "openimages-said"
    said = np.flatnonzero((like.source == "inat-flocks-2") & ~drawn)

    def with_the_best(data: Path) -> dict[int, np.ndarray]:
        found = every(data)
        for i in said:
            if i in found and len(found[i]):
                best = found[i][:, 4].argmax()
                if found[i][best, 4] >= BEST:
                    found[i][best, 4] = max(found[i][best, 4], label.SURE)
        return found

    label.loader, label.teacher_birds = loader, with_the_best
    folder, args.data = args.data, work
    out = folder / args.out
    args.out = "small.parquet"
    if not (work / "close-ups.parquet").exists():
        label.parts(args)
    label.join(args)
    done = pd.read_parquet(work / "small.parquet")
    done["source"] = names.to_numpy()
    done["split"] = table.split.to_numpy()
    label.teacher_birds = every
    done["soft"] = soft(work, table)
    done["missed"], done["wrong"] = mistakes(done, seen(folder, "small"))
    done.to_parquet(out)
    print(done.groupby(["split", "source"]).size().to_string())


def soft(work: Path, table: pd.DataFrame) -> list[np.ndarray]:
    """All boxes of the teachers in pixels with their mean score, five numbers for each."""
    import label

    said, none = label.teacher_birds(work), np.zeros(0, np.float32)
    sizes = table[["width", "height"]].to_numpy(float)
    return [
        (said[i] * [w, h, w, h, 1]).astype(np.float32).ravel() if i in said else none
        for i, (w, h) in enumerate(sizes)
    ]


def mistakes(table: pd.DataFrame, found: pd.DataFrame):
    """How many labeled birds the first small detector has not found with a score of 0.5, and how many boxes with 0.2 or
    more it has on no bird. These are stricter than the thresholds in use, so that near mistakes count too."""
    from teachers import iou, shared

    found = found[found.score >= 0.2].drop_duplicates(["id", *CORNERS])
    found = {k: g[[*CORNERS, "score"]].to_numpy(float) for k, g in found.groupby("id")}
    none, missed, wrong = np.zeros((0, 5)), [], []
    for r in table.itertuples():
        size = np.array([r.width, r.height] * 2, float)
        boxes = np.reshape(r.boxes, (-1, 4)).astype(float)
        birds = boxes[(np.asarray(r.classes) == BIRD) & (np.asarray(r.trust) >= 0.5)]
        free = np.isin(r.ignore_classes, (BIRD, -1))
        free = np.reshape(r.ignore, (-1, 4)).astype(float)[free]
        mine = found.get(r.id, none)
        sure, mine = mine[:, 4] >= 0.5, mine[:, :4] * size
        fit = iou(birds, mine) >= 0.5
        area = (mine[:, 2:] - mine[:, :2]).prod(1).clip(1)
        excused = (shared(mine, free) >= 0.5 * area[:, None]).any(1)
        missed.append(int((~fit[:, sure].any(1)).sum()))
        wrong.append(int((~fit.any(0) & ~excused).sum()))
    return missed, wrong


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    steps = {"see": see, "label": label_all}
    parser.add_argument("what", choices=steps)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--list", required=True, help="written by gather.py, in --data")
    parser.add_argument("--checkpoint", type=Path, help="of the present detector")
    parser.add_argument("--heads", type=Path, help="heads.npz of the present detector")
    parser.add_argument("--small", type=Path, help="checkpoint of the small detector")
    parser.add_argument("--dfine", type=Path, help="clone with dfine_x_obj2coco.pth")
    parser.add_argument("--out", default="labels.parquet")
    parser.add_argument("--part", help="such as 0/2: the first of two machines")
    parser.add_argument("--first", type=int, help="only so many photos")
    parser.add_argument("--batch", type=int, default=64, help="close-ups")
    parser.add_argument("--workers", type=int, default=16, help="threads that decode")
    args = parser.parse_args()
    for name in ("data", "checkpoint", "heads", "small", "dfine"):
        if getattr(args, name):  # D-FINE changes the working directory
            setattr(args, name, getattr(args, name).resolve())
    steps[args.what](args)


if __name__ == "__main__":
    main()
