"""Pack the photos for the small detector and label them with its teachers, on a GPU.

    python label.py pack --data DIR --flocks DIR --left-out left-out.json      adds the new flock photos to train.bin
    python label.py poses --data DIR --now NOW.onnx        birds, poses and habitats in the whole photo, by the present detector
    python label.py birds --data DIR --checkpoint final.pth --dfine D-FINE      birds by D-FINE-X, and in quarters of flock photos
    python label.py parts --data DIR --checkpoint final.pth                     heads, eyes, beaks and directions in close-ups
    python label.py nobird --data DIR --open-images DIR --left-out left-out.json      adds photos that people checked for birds
    python label.py others --data DIR --dfine D-FINE      other animals, people and things, by D-FINE-X
    python label.py join --data DIR [--out small.parquet]

DIR has `train.bin` and `train-parts.parquet` of the present detector (see ../README.md). `poses` and `birds` can run at the
same time. `nobird` needs bird.csv, the lines about birds (/m/015p6) of Open Images' human image labels for training, and
photos.csv, the lines of its image_ids_and_rotation.csv about these photos. The new columns of small.parquet are, for each object, `trust` (the score of the teacher, or 1 for labels by
people) and `pose` (six probabilities or NaN), and for each photo `habitat` (ten probabilities or NaN).
"""

import argparse
import json
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(HERE.parent),
    str(HERE.parents[1] / "evaluation" / "detector" / "small"),
]
from data import ANY, BIRD, HEAD, Pack, decode  # noqa: E402
from kinds import ANIMAL, PERSON, THING  # noqa: E402
from teachers import LEAST, QUARTERS, WHOLE, distinct, iou, shared  # noqa: E402

# Everything about birds comes from photos with birds, and CUB has only one per photo.
EMPTY = ("nonbirds", "coco-nobird", "openimages-nobird")
FLOCKS = ("inat-flocks", "inat-flocks-2", "openimages")
# The teachers' mean score of a box that counts as a bird, and of one that is ignored: in flocks and Open Images, where many
# birds have no label, and in the sources where people were asked to label all of them.
SURE, MAYBE, UNLIKELY = 0.7, 0.2, 0.35
CLOSE, MARGIN, MOST, SMALLEST = 448, 1.25, 12, 24
# The least score of a head, an eye and a beak in a close-up. A weaker one, down to PART_MAYBE, is ignored.
PARTS, PART_MAYBE = (0.5, 0.42, 0.36, 0.25), 0.1
# The least score of D-FINE-X for something else than a bird, and of the one animal in a photo of another animal.
OTHER, ALONE = 0.3, 0.15
MOST_OTHERS = 30
COCO_PERSON, COCO_BIRD, COCO_ANIMALS = 0, 14, range(15, 24)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CORNERS = ["x0", "y0", "x1", "y1"]


# --- packing ------------------------------------------------------------------------------------------------------------


def pack_shard(job: tuple[Path, Path, set[str]]) -> pd.DataFrame:
    """The photos of one tar file at up to 1,600 pixels, with their boxes in pixels."""
    from pack import BIRD_KNOWN, row, shrink

    cv2.setNumThreads(1)
    shard, out, left_out = job
    table = pd.read_parquet(shard.parent / "train_rows.parquet")
    table = table[(table.part_id == shard.stem) & ~table.item_id.isin(left_out)]
    rows, offset = [], 0
    with shard.open("rb") as tar, out.open("wb") as f:
        for r in table.itertuples():
            tar.seek(r.image_byte_offset)
            size = np.array([r.width, r.height] * 2, float)
            birds, skip = (
                np.array([*boxes], float).reshape(-1, 4) * size
                for boxes in (r.bird_boxes, r.ignore_boxes)
            )
            one = row(
                r.item_id,
                "inat-flocks-2",
                "train",
                BIRD_KNOWN,
                birds,
                [BIRD] * len(birds),
                (),
                skip,
                [-1] * len(skip),
            )
            if done := shrink(one, tar.read(r.image_byte_length), 1600):
                rows.append(done[0] | {"offset": offset, "size": len(done[1])})
                offset += f.write(done[1])
    return pd.DataFrame(rows)


def pack(args) -> None:
    left_out = set(json.loads(args.left_out.read_text()))
    old = pd.read_parquet(args.data / "train-parts.parquet")
    old = old[~old.id.isin(left_out)]
    shards = sorted(args.flocks.glob("*.tar"))
    parts = [args.data / f"{s.stem}.part" for s in shards]
    with ProcessPoolExecutor(args.workers) as pool:
        tables = list(
            pool.map(
                pack_shard,
                [(s, p, left_out) for s, p in zip(shards, parts, strict=True)],
            )
        )
    with (args.data / "train.bin").open("ab") as out:
        for part, table in zip(parts, tables, strict=True):
            table.offset += out.tell()
            with part.open("rb") as f:
                while block := f.read(1 << 24):
                    out.write(block)
            part.unlink()
    table = pd.concat([old, *tables], ignore_index=True)
    table.to_parquet(args.data / "train-all.parquet")
    print(table.groupby(["source", "split"]).size())


def verified(folder: Path, left_out: set[str], each: int = 2) -> pd.DataFrame:
    """The photos of Open Images in which people looked for birds and found none, at most two per photographer."""
    said = pd.read_csv(folder / "bird.csv", names=["photo", "source", "label", "yes"])
    birds = set(said.photo[said.yes > 0])
    empty = set(said.photo[(said.yes == 0) & (said.source == "verification")]) - birds
    photos = pd.read_csv(folder / "photos.csv")
    photos = photos[photos.ImageID.isin(empty) & photos.Thumbnail300KURL.notna()]
    photos = photos[
        photos.AuthorProfileURL.notna() & ~photos.AuthorProfileURL.isin(left_out)
    ]
    return photos.sample(frac=1, random_state=0).groupby("AuthorProfileURL").head(each)


def fetched(url: str) -> bytes | None:
    for wait in (1, 5, 0):
        try:
            with urllib.request.urlopen(url, timeout=20) as answer:
                jpeg = answer.read()
                return jpeg if jpeg[:2] == b"\xff\xd8" else None
        except urllib.error.HTTPError as problem:
            if problem.code in (404, 410):
                return None
        except OSError:
            pass
        time.sleep(wait)
    return None


def nobird(args) -> None:
    from pack import row, shrink

    table = pd.read_parquet(args.data / "train-all.parquet")
    chosen = verified(args.open_images, set(json.loads(args.left_out.read_text())))
    rows, since = [], time.time()
    with (
        (args.data / "train.bin").open("ab") as out,
        ThreadPoolExecutor(args.batch) as pool,
    ):
        for n, (key, jpeg) in enumerate(
            zip(chosen.ImageID, pool.map(fetched, chosen.Thumbnail300KURL), strict=True)
        ):
            one = row(f"oi-{key}", "openimages-nobird", "train", 0b1111)
            if jpeg and (done := shrink(one, jpeg, 1600)):
                rows.append(done[0] | {"offset": out.tell(), "size": len(done[1])})
                out.write(done[1])
            if n % 2000 == 1999:
                report(n + 1, len(chosen), since)
    print(len(rows), "of", len(chosen), "photos")
    table = pd.concat([table, pd.DataFrame(rows)], ignore_index=True)
    table.to_parquet(args.data / "train-all.parquet")


# --- the teachers -------------------------------------------------------------------------------------------------------


def view(photo: np.ndarray, region, side: int) -> np.ndarray:
    x0, y0, x1, y1 = (int(round(v)) for v in region)
    part = photo[y0 : max(y1, y0 + 2), x0 : max(x1, x0 + 2)]
    method = cv2.INTER_AREA if max(part.shape[:2]) > side else cv2.INTER_LINEAR
    return cv2.resize(part, (side, side), interpolation=method)


class Views:
    """The views of a photo that a teacher looks at, as a dataset for a DataLoader."""

    def __init__(self, pack: Pack, rows, make):
        self.pack, self.rows, self.make = pack, rows, make

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, k: int):
        cv2.setNumThreads(1)
        return self.rows[k], *self.make(self.pack, self.rows[k])


def loader(pack, rows, make, workers: int, batch: int = 16):
    from torch.utils.data import DataLoader

    return DataLoader(
        Views(pack, rows, make),
        batch,
        num_workers=workers,
        collate_fn=list,
        prefetch_factor=6,
    )


def report(done: int, total: int, since: float) -> None:
    speed = done / (time.time() - since)
    print(
        f"{done} of {total}, {speed:.0f} photos/s, {(total - done) / speed / 60:.0f} minutes left",
        flush=True,
    )


def with_birds(table: pd.DataFrame) -> np.ndarray:
    return np.flatnonzero(~table.source.isin(EMPTY) & (table.split == "train"))


def poses(args) -> None:
    from concurrent.futures import ThreadPoolExecutor

    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    session = onnxruntime.InferenceSession(
        args.now, options, providers=["CUDAExecutionProvider"]
    )
    names = [o.name for o in session.get_outputs()]
    mean, std = np.float32(MEAN) * 255, np.float32(STD) * 255
    pack = Pack(args.data / "train-all.parquet")
    rows = with_birds(pack.table)

    def whole(pack, i):
        small = decode(pack.jpeg(i), 576, pack.shape(i))
        small = view(small, (0, 0, small.shape[1], small.shape[0]), 576)
        return (((small - mean) / std).transpose(2, 0, 1)[None].astype(np.float32),)

    def ask(item):
        i, photo = item
        out = dict(
            zip(
                names,
                session.run(None, {session.get_inputs()[0].name: photo}),
                strict=True,
            )
        )
        score = 1 / (1 + np.exp(-out["logits"][0, :, BIRD]))
        keep = np.flatnonzero(score >= LEAST)
        middle, half = out["boxes"][0, keep, :2], out["boxes"][0, keep, 2:] / 2
        boxes = np.concatenate([middle - half, middle + half], 1).clip(0, 1)
        keep_too = distinct(boxes, score[keep], 0.7)
        return (
            i,
            boxes[keep_too],
            score[keep][keep_too],
            out["pose"][0, keep][keep_too],
            out["habitat"][0],
        )

    birds, places, since = [], [], time.time()
    with ThreadPoolExecutor(2) as pool:
        for n, batch in enumerate(loader(pack, rows, whole, args.workers)):
            for i, boxes, scores, pose, habitat in pool.map(ask, batch):
                places.append((i, *habitat))
                birds += [
                    (i, *b, s, *p) for b, s, p in zip(boxes, scores, pose, strict=True)
                ]
            if n % 500 == 499:
                report(16 * (n + 1), len(rows), since)
    pd.DataFrame(
        birds, columns=["row", *CORNERS, "score", *(f"p{k}" for k in range(6))]
    ).to_parquet(args.data / "now-whole.parquet")
    pd.DataFrame(places, columns=["row", *(f"h{k}" for k in range(10))]).to_parquet(
        args.data / "habitat.parquet"
    )


def birds(args) -> None:
    import torch
    from teachers import network

    pack = Pack(args.data / "train-all.parquet")
    args.tuned = None
    asks = {"x": network("dfine-x@640", args)[0], "now": network("now@576", args)[0]}
    flocks = set(np.flatnonzero(pack.table.source.isin(FLOCKS)))
    rows = with_birds(pack.table)
    rows = rows[(pack.table.source.to_numpy()[rows] != "cub")]

    def looks(pack, i):
        whole = decode(pack.jpeg(i), 1000 if i in flocks else 640, pack.shape(i))
        height, width = whole.shape[:2]
        quarters = QUARTERS if i in flocks else []
        size = np.array([width, height] * 2)
        return view(whole, (0, 0, width, height), 640), [
            view(whole, np.array(q) * size, 576) for q in quarters
        ]

    waiting = {"x": [], "now": []}
    found = {"x": [], "now": []}

    def flush(name: str, least: int) -> None:
        while len(waiting[name]) >= max(least, 1):
            some, waiting[name] = (
                waiting[name][: args.batch],
                waiting[name][args.batch :],
            )
            batch = (
                torch.from_numpy(np.stack([v for _, _, v in some]))
                .cuda()
                .permute(0, 3, 1, 2)
                .float()
                / 255
            )
            scores, boxes = (v.cpu().numpy() for v in asks[name](batch))
            boxes = np.concatenate(
                [
                    boxes[..., :2] - boxes[..., 2:] / 2,
                    boxes[..., :2] + boxes[..., 2:] / 2,
                ],
                -1,
            ).clip(0, 1)
            for (i, part, _), s, b in zip(some, scores, boxes, strict=True):
                keep = s >= LEAST
                x0, y0, x1, y1 = part
                if (
                    part != WHOLE[0]
                ):  # a box that the inner edge of a quarter cuts does not count
                    inner = np.array([x0 > 0, y0 > 0, x1 < 1, y1 < 1])
                    keep &= ~(
                        np.concatenate([b[:, :2] < 0.01, b[:, 2:] > 0.99], 1) & inner
                    ).any(1)
                b = b[keep] * np.array([x1 - x0, y1 - y0] * 2) + np.array([x0, y0] * 2)
                found[name] += [
                    (i, *box, score) for box, score in zip(b, s[keep], strict=True)
                ]

    since = time.time()
    for n, batch in enumerate(loader(pack, rows, looks, args.workers)):
        for i, whole, quarters in batch:
            waiting["x"].append((i, WHOLE[0], whole))
            waiting["now"] += [(i, q, v) for q, v in zip(QUARTERS, quarters)]
        for name in waiting:
            flush(name, args.batch)
        if n % 500 == 499:
            report(16 * (n + 1), len(rows), since)
    for name in waiting:
        flush(name, 1)
        file = {"x": "dfine-x", "now": "now-quarters"}[name]
        pd.DataFrame(found[name], columns=["row", *CORNERS, "score"]).to_parquet(
            args.data / f"{file}.parquet"
        )


def others(args) -> None:
    """Everything that D-FINE-X sees, with the class of COCO."""
    import torch
    from teachers import network

    pack = Pack(args.data / "train-all.parquet")
    ask = network("dfine-x@640", args, every=True)[0]
    found, since = [], time.time()

    def whole(pack, i):
        photo = decode(pack.jpeg(i), 640, pack.shape(i))
        height, width = photo.shape[:2]
        return (view(photo, (0, 0, width, height), 640),)

    rows = np.arange(len(pack.table))
    for n, batch in enumerate(loader(pack, rows, whole, args.workers, args.batch)):
        photos = torch.from_numpy(np.stack([v for _, v in batch])).cuda()
        scores, boxes = ask(photos.permute(0, 3, 1, 2).float() / 255)
        scores, classes = (v.cpu().numpy() for v in scores.max(-1))
        boxes = boxes.cpu().numpy()
        boxes = np.concatenate(
            [boxes[..., :2] - boxes[..., 2:] / 2, boxes[..., :2] + boxes[..., 2:] / 2],
            -1,
        ).clip(0, 1)
        for (i, _), s, c, b in zip(batch, scores, classes, boxes, strict=True):
            for k in np.flatnonzero(s >= ALONE):
                found.append((i, *b[k], s[k], c[k]))
        if n % 200 == 199:
            report(args.batch * (n + 1), len(rows), since)
    pd.DataFrame(found, columns=["row", *CORNERS, "score", "class"]).to_parquet(
        args.data / "others.parquet"
    )


# --- joining ------------------------------------------------------------------------------------------------------------


def grouped(path: Path, more=()) -> dict[int, np.ndarray]:
    table = pd.read_parquet(path).sort_values("row", kind="stable")
    rows, values = (
        table.row.to_numpy(),
        table[[*CORNERS, "score", *more]].to_numpy(np.float64),
    )
    starts = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]]) if len(rows) else []
    return dict(zip(rows[starts], np.split(values, starts[1:]), strict=True))


def fuse(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Boxes of two detectors at IoU 0.5 or more become one, with the mean of their scores as log odds."""
    if not len(first) or not len(second):
        some = first if len(first) else second
        both = np.stack([some[:, 4], np.full(len(some), LEAST)], 1)
        boxes = some[:, :4]
    else:
        fit, free = iou(second[:, :4], first[:, :4]), np.ones(len(first), bool)
        other, alone = np.full(len(first), LEAST), []
        for j in np.argsort(-second[:, 4]):
            fits = np.where(free, fit[j], 0)
            k = int(fits.argmax())
            if fits[k] >= 0.5:
                other[k], free[k] = second[j, 4], False
            else:
                alone.append(j)
        both = np.stack([first[:, 4], other], 1)
        both = np.concatenate(
            [both, np.stack([np.full(len(alone), LEAST), second[alone, 4]], 1)]
        )
        boxes = np.concatenate([first[:, :4], second[alone, :4]])
    odds = np.log(both.clip(LEAST, 0.999) / (1 - both.clip(LEAST, 0.999))).mean(1)
    return np.concatenate([boxes, 1 / (1 + np.exp(-odds))[:, None]], 1)


def teacher_birds(data: Path) -> dict[int, np.ndarray]:
    """Boxes in shares of the photo and the score of both teachers together, by row of train-all.parquet."""
    whole, quarters = (
        grouped(data / "now-whole.parquet"),
        grouped(data / "now-quarters.parquet"),
    )
    other, none = grouped(data / "dfine-x.parquet"), np.zeros((0, 5))
    found = {}
    for i in {*whole, *other}:
        mine = np.concatenate([whole.get(i, none), quarters.get(i, none)])
        mine = mine[distinct(mine[:, :4], mine[:, 4], 0.5)] if i in quarters else mine
        theirs = other.get(i, none)
        theirs = theirs[distinct(theirs[:, :4], theirs[:, 4], 0.7)]
        found[i] = fuse(mine, theirs)
    return found


def bird_labels(table: pd.DataFrame, data: Path) -> dict[int, tuple[np.ndarray, ...]]:
    """For each photo with birds: the boxes in pixels, the trust in each one, and regions to ignore.

    Labels of the packed set stay. A box of the teachers without a label is a new bird in flocks and Open Images if they
    are sure. Otherwise, and in the other sources, where people labeled every bird, it is ignored."""
    said, counts, labels = teacher_birds(data), {}, {}
    for i in with_birds(table):
        r = table.iloc[i]
        size = np.array([r.width, r.height] * 2, float)
        boxes = np.reshape(r.boxes, (-1, 4)).astype(float)
        birds = boxes[np.asarray(r.classes) == BIRD]
        everything = np.reshape(r.ignore, (-1, 4)).astype(float)[
            np.isin(np.asarray(r.ignore_classes), (BIRD, -1))
        ]
        mine = said.get(i, np.zeros((0, 5)))
        boxes, score = mine[:, :4] * size, mine[:, 4]
        new = np.ones(len(boxes), bool)
        if len(birds):
            fit = iou(boxes, birds)
            # Two teachers' boxes on one labeled bird, or a part of it, are neither new birds nor worth ignoring.
            new &= fit.max(1, initial=0) < 0.5
        skipped = np.zeros(len(boxes), bool)
        if len(everything) and len(boxes):
            area = (boxes[:, 2:] - boxes[:, :2]).prod(1).clip(1e-9)
            skipped = (shared(boxes, everything) / area[:, None]).max(1) > 0.5
        adds = r.source in FLOCKS
        # A sure box also replaces a region that was ignored because one detector alone was not sure about it, but not the
        # region of a whole group.
        single = (
            iou(boxes, everything).max(1, initial=0) >= 0.5
            if len(everything) and len(boxes)
            else skipped
        )
        sure = new & adds & (score >= SURE) & (~skipped | single)
        maybe = new & ~sure & ~skipped & (score >= (MAYBE if adds else UNLIKELY))
        labels[i] = (
            np.concatenate([birds, boxes[sure]]),
            np.concatenate([np.ones(len(birds)), score[sure]]),
            np.concatenate([everything, boxes[maybe]]),
        )
        tally = counts.setdefault(r.source, np.zeros(4, int))
        tally += [len(birds), sure.sum(), len(everything), maybe.sum()]
    print(
        pd.DataFrame(
            counts, index=["labeled birds", "added", "ignored before", "newly ignored"]
        ).T
    )
    return labels


def closer(table: pd.DataFrame, labels: dict) -> dict[int, np.ndarray]:
    """The birds that get a close-up: at least SMALLEST pixels long, and at most MOST in a photo, chosen at random."""
    chosen = {}
    for i, (boxes, _, _) in labels.items():
        if table.source.iat[i] != "cub":
            long = (boxes[:, 2:] - boxes[:, :2]).max(1, initial=0)
            some = np.flatnonzero(long >= SMALLEST)
            chosen[i] = np.sort(np.random.default_rng(i).permutation(some)[:MOST])
    return {i: c for i, c in chosen.items() if len(c)}


def parts(args) -> None:
    import torch
    from model import load, normalise

    pack = Pack(args.data / "train-all.parquet")
    labels = bird_labels(pack.table, args.data)
    chosen = closer(pack.table, labels)
    print(
        sum(map(len, chosen.values())),
        "close-ups in",
        len(chosen),
        "photos",
        flush=True,
    )
    model = load(args.checkpoint).cuda().eval()

    def crops(pack, i):
        height, width = pack.shape(i)
        photo = decode(pack.jpeg(i))
        views, regions = [], []
        for box in labels[i][0][chosen[i]]:
            middle, half = (
                (box[:2] + box[2:]) / 2,
                MARGIN * (box[2:] - box[:2]).max() / 2,
            )
            region = (
                np.concatenate([middle - half, middle + half])
                .clip(0, [width, height] * 2)
                .round()
            )
            views.append(view(photo, region, CLOSE))
            regions.append(region)
        return np.stack(views), np.stack(regions)

    rows, waiting, since = [], [], time.time()

    def flush(least: int) -> None:
        nonlocal waiting
        while len(waiting) >= max(1, least):
            some, waiting = waiting[: args.batch], waiting[args.batch :]
            batch = (
                torch.from_numpy(np.stack([s[2] for s in some]))
                .cuda()
                .permute(0, 3, 1, 2)
            )
            with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
                out = model(normalise(batch))
            scores, boxes, turned = (
                out[k].float() for k in ("pred_logits", "pred_boxes", "pred_orient")
            )
            scores, boxes, turned = (
                scores.sigmoid().cpu().numpy(),
                boxes.cpu().numpy(),
                turned.cpu().numpy(),
            )
            for (i, k, _, region), s, b, o in zip(
                some, scores, boxes, turned, strict=True
            ):
                rows.extend(read_close_up(i, k, labels[i][0][k], region, s, b, o))

    order = np.array(sorted(chosen))
    for n, batch in enumerate(loader(pack, order, crops, args.workers)):
        for i, views, regions in batch:
            waiting += list(
                zip([i] * len(views), chosen[i], views, regions, strict=True)
            )
        flush(args.batch)
        if n % 500 == 499:
            report(16 * (n + 1), len(order), since)
    flush(1)
    columns = ["row", "bird", "kind", *CORNERS, "score", "angle", "sure"]
    pd.DataFrame(rows, columns=columns).to_parquet(args.data / "close-ups.parquet")


def read_close_up(i, k, bird, region, scores, boxes, turned) -> list[tuple]:
    """The parts of the bird in the middle: at most one head, two eyes and a beak, and the directions of body and head."""
    size = np.tile(region[2:] - region[:2], 2)
    middle, half = boxes[:, :2], boxes[:, 2:] / 2
    places = np.concatenate([middle - half, middle + half], 1) * size + np.tile(
        region[:2], 2
    )
    centers = (places[:, :2] + places[:, 2:]) / 2
    inside = ((centers >= bird[:2]) & (centers <= bird[2:])).all(1)
    angles = np.arctan2(turned[:, 1] * size[1], turned[:, 0] * size[0])
    rows = []
    fits = iou(places, bird[None])[:, 0]
    body = int(np.where(fits >= 0.5, scores[:, BIRD], 0).argmax())
    if fits[body] >= 0.5 and scores[body, BIRD] >= PARTS[BIRD]:
        rows.append((i, k, BIRD, *bird, scores[body, BIRD], angles[body], True))
    head = None
    for kind, most in ((HEAD, 1), (2, 2), (3, 1)):
        good = np.flatnonzero(inside & (scores[:, kind] >= PART_MAYBE))
        good = good[np.argsort(-scores[good, kind])]
        if (
            kind > HEAD and head is not None
        ):  # eyes and beaks of a neighbor whose head is also in the box
            wide = (head[2:] - head[:2]) * 0.6
            good = good[
                (
                    (centers[good] >= head[:2] - wide)
                    & (centers[good] <= head[2:] + wide)
                ).all(1)
            ]
        good = good[distinct(places[good], scores[good, kind], 0.4)]
        for rank, q in enumerate(good[:6]):
            sure = rank < most and scores[q, kind] >= PARTS[kind]
            rows.append(
                (
                    i,
                    k,
                    kind,
                    *places[q],
                    scores[q, kind],
                    angles[q] if kind == HEAD else np.nan,
                    sure,
                )
            )
            if sure and kind == HEAD:
                head = places[q]
    return rows


def not_birds(source: str, seen: np.ndarray, birds: np.ndarray) -> tuple:
    """What a photo shows besides `birds` (boxes and ignored regions): boxes, kinds, trust; and regions to ignore.

    The other animals that D-FINE-X takes for birds in photos of other animals are animals. In other photos without birds
    these are often decoys and drawings, which teach little, so they are ignored."""
    order = np.argsort(-seen[:, 4])
    seen = seen[order[distinct(seen[order, :4], seen[order, 4], 0.7)]]
    score, coco = seen[:, 4], seen[:, 5]
    kind = np.full(len(seen), THING)
    kind[np.isin(coco, COCO_ANIMALS)] = ANIMAL
    kind[coco == COCO_PERSON] = PERSON
    bird = coco == COCO_BIRD
    good, ignored = score >= OTHER, np.zeros(len(seen), bool)
    if source == "nonbirds":
        kind[bird] = ANIMAL
        good |= score == score.max(initial=0)
    else:
        good &= ~bird
        ignored = bird & (score >= 0.5) & (source in EMPTY)
    if len(birds) and len(seen):
        good &= iou(seen[:, :4], birds).max(1) < 0.5
    good = np.flatnonzero(good)
    good = good[np.argsort(-score[good])][:MOST_OTHERS]
    return seen[good, :4], kind[good], score[good], seen[ignored, :4]


def join(args) -> None:
    table = pd.read_parquet(args.data / "train-all.parquet")
    labels = bird_labels(table, args.data)
    chosen = closer(table, labels)
    close = pd.read_parquet(args.data / "close-ups.parquet")
    close = {i: g for i, g in close.groupby("row")}
    whole = grouped(args.data / "now-whole.parquet", [f"p{k}" for k in range(6)])
    habitat = pd.read_parquet(args.data / "habitat.parquet").set_index("row")
    places = dict(zip(habitat.index, habitat.to_numpy(np.float32), strict=True))
    seen = args.data / "others.parquet"
    seen = grouped(seen, ["class"]) if seen.exists() else {}
    new, counts = [], {}
    for i, r in enumerate(table.itertuples()):
        size = np.array([r.width, r.height] * 2, float)
        columns = {
            name: np.asarray(getattr(r, name))
            for name in ("boxes", "classes", "orient", "ignore", "ignore_classes")
        }
        trust = np.ones(len(columns["classes"]))
        if r.source not in (*EMPTY, "cub") and i in labels:
            boxes, trust, ignore = labels[i]
            kinds, angles = [BIRD] * len(boxes), np.full(len(boxes), np.nan)
            skipped = [np.concatenate([ignore, np.full((len(ignore), 1), -1)], 1)]
            blind = np.setdiff1d(
                np.arange(len(boxes)), chosen.get(i, [])
            )  # no close-up: nothing known about parts
            skipped += [
                np.concatenate([boxes[blind], np.full((len(blind), 1), kind)], 1)
                for kind in (1, 2, 3)
            ]
            if i in close:
                g = close[i]
                body = g[g.kind == BIRD]
                angles[body.bird] = body.angle
                some = g[(g.kind > 0) & g.sure]
                # A head can be in the close-ups of two birds.
                once = [
                    np.flatnonzero(some.kind == kind)[
                        distinct(p[CORNERS].to_numpy(float), p.score.to_numpy(), 0.5)
                    ]
                    for kind, p in some.groupby("kind")
                ]
                some = some.iloc[np.sort(np.concatenate(once))] if once else some
                rest = g[(g.kind > 0) & ~g.sure]
                boxes = np.concatenate([boxes, some[CORNERS].to_numpy(float)])
                kinds = [*kinds, *some.kind]
                angles = np.concatenate(
                    [angles, np.where(some.score >= 0.5, some.angle, np.nan)]
                )
                trust = np.concatenate([trust, some.score])
                skipped.append(rest[[*CORNERS, "kind"]].to_numpy(float))
            skipped = np.concatenate(skipped)
            boxes, regions = boxes.clip(0, size), skipped[:, :4].clip(0, size)
            good = (boxes[:, 2:] - boxes[:, :2]).min(1, initial=9) >= 1
            columns = {
                "boxes": boxes[good],
                "classes": np.array(kinds, int)[good],
                "orient": angles[good],
                "ignore": regions,
                "ignore_classes": skipped[:, 4],
            }
            trust = trust[good]
        if i in seen:
            boxes = np.reshape(columns["boxes"], (-1, 4)).astype(float)
            regions = np.reshape(columns["ignore"], (-1, 4)).astype(float)
            birds = np.concatenate(
                [
                    boxes[np.asarray(columns["classes"]) == BIRD],
                    regions[np.isin(columns["ignore_classes"], (BIRD, -1))],
                ]
            )
            more, kinds, score, ignore = not_birds(r.source, seen[i], birds / size)
            columns = {
                "boxes": np.concatenate([boxes, more * size]),
                "classes": np.concatenate([columns["classes"], kinds]),
                "orient": np.concatenate(
                    [columns["orient"], np.full(len(more), np.nan)]
                ),
                "ignore": np.concatenate([regions, ignore * size]),
                "ignore_classes": np.concatenate(
                    [columns["ignore_classes"], np.full(len(ignore), ANY)]
                ),
            }
            trust = np.concatenate([trust, score])
        pose = np.full((len(trust), 6), np.nan, np.float32)
        is_bird = np.flatnonzero(np.asarray(columns["classes"]) == BIRD)
        if i in whole and len(is_bird):
            mine = whole[i]
            fit = iou(
                np.reshape(columns["boxes"], (-1, 4))[is_bird] / size, mine[:, :4]
            ) * (mine[:, 4] >= 0.3)
            best = fit.argmax(1)
            good = fit[np.arange(len(best)), best] >= 0.5
            pose[is_bird[good]] = mine[best[good], 5:]
        tally = counts.setdefault(r.source, np.zeros(10, int))
        kinds = np.asarray(columns["classes"])
        turned = np.isfinite(np.asarray(columns["orient"], float))
        tally += [
            *(int((kinds == k).sum()) for k in range(4)),
            int((turned & (kinds == 0)).sum()),
            int((turned & (kinds == 1)).sum()),
            int(np.isfinite(pose[:, 0]).sum()),
            *(int((kinds == k).sum()) for k in (PERSON, ANIMAL, THING)),
        ]
        new.append(
            {
                name: np.asarray(
                    v, np.float32 if "classes" not in name else np.int8
                ).ravel()
                for name, v in columns.items()
            }
            | {
                "trust": trust.astype(np.float32),
                "pose": pose.ravel(),
                "habitat": places.get(i, np.full(10, np.nan, np.float32)),
                "known": 0b1111,
            }
        )
    new = pd.DataFrame(new)
    table = table.drop(columns=new.columns.intersection(table.columns)).join(new)
    table.to_parquet(args.data / args.out)
    photos = (args.data / args.out).with_suffix(".bin")
    if not photos.exists():  # the photos stay in train.bin
        photos.symlink_to("train.bin")
    print(
        pd.DataFrame(
            counts,
            index=[
                "birds",
                "heads",
                "eyes",
                "beaks",
                "bodies turned",
                "heads turned",
                "poses",
                "people",
                "animals",
                "things",
            ],
        ).T
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    steps = {f.__name__: f for f in (pack, poses, birds, parts, nobird, others, join)}
    parser.add_argument("what", choices=steps)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--flocks",
        type=Path,
        help="tar files of new flock photos, with train_rows.parquet",
    )
    parser.add_argument(
        "--left-out",
        type=Path,
        help="JSON list of photos by photographers of a validation or test photo, or of these photographers for nobird",
    )
    parser.add_argument(
        "--now", help="ONNX file of the present detector, version 2.1.0"
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="PyTorch weights of the present detector"
    )
    parser.add_argument(
        "--dfine", type=Path, help="clone of D-FINE, with dfine_x_obj2coco.pth in it"
    )
    parser.add_argument("--open-images", type=Path, help="with bird.csv and photos.csv")
    parser.add_argument("--out", default="small.parquet")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    for name in (
        "data",
        "flocks",
        "checkpoint",
        "dfine",
        "left_out",
        "open_images",
    ):  # D-FINE changes the working directory
        if getattr(args, name):
            setattr(args, name, getattr(args, name).resolve())
    steps[args.what](args)


if __name__ == "__main__":
    main()
