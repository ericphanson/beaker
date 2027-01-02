# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "opencv-python-headless", "pandas", "pyarrow", "scipy"]
# ///
"""Sheets of pictures on which judges answer what no list of labels tells, and what they answered.

    uv run models/detector/evaluation/sheets.py make --data DIR --part dev
    uv run models/detector/evaluation/sheets.py collect --data DIR --part dev FIRST.csv SECOND.csv [THIRD.csv]

`make` needs the runs that variants.txt marks "sealed". The sheets go to DIR/labels/sheets/ under a name
that says nothing, the key to DIR/keys, which judges do not get. INSTRUCTIONS.md is for the judges. The
questions are:

owner   which bird has this head, eye or beak, of those whose boxes hold at least half of it?
pair    are these two overlapping boxes one bird twice, a bird and a piece of it, or two birds?
photo   is this a living bird, a likeness or neither, and how many other birds are there?
whole   which of the numbered boxes are on no bird, or superfluous, and how many birds have none?

Mixed in are controls whose answer follows from people's labels, and a tenth of the items twice.
`collect` compares the judges with the controls, with themselves and with each other, writes what they
said to judged.csv, and names the items that need a third judge.
"""

import argparse
import hashlib
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from score import (
    HERE,
    KINDS,
    area,
    boxes_of,
    iou,
    listed,
    path_of,
    photos_of,
    share_inside,
    shared,
)

# Sheets of each question in a part, 130 at most, and items on a sheet.
SHEETS = {"owner": 40, "pair": 24, "photo": 28, "whole": 38}
ITEMS = {"owner": 4, "pair": 4, "photo": 6, "whole": 1}
TWICE = 0.1

# Least confidence of a box that judges see: half of the model's threshold for birds, and the
# thresholds for the parts.
BIRD = 0.23
SURE_BIRD = 0.46
PART = {"head": 0.42, "eye": 0.36, "beak": 0.42}
MOST_BOXES = 30  # on a whole photo: more cannot be read

SIDE, HEADER, STRIP, GAP = 1200, 26, 184, 6
TALL = (SIDE - HEADER - GAP) // 2  # an item, in two rows
COLOURS = [  # blue, green, red
    (255, 230, 0),
    (255, 0, 255),
    (0, 255, 255),
    (0, 150, 255),
    (80, 255, 80),
]
TITLES = {
    "owner": "Question 1: whose is the part in the white frame?",
    "pair": "Question 2: what do the two outlines show?",
    "photo": "Question 3: what is outlined, and how many other living birds are there?",
    "whole": "Question 4: which outlines are wrong, and how many birds have none?",
}


@dataclass
class Item:
    question: str
    id: str
    source: str
    boxes: list  # in pixels of the photo; for `owner` the part comes first
    kind: str = ""
    truth: dict = field(default_factory=dict)  # of a control
    tag: str = ""  # which control, or why it was asked
    copy: int = 0
    sheet: str = ""
    item: int = 0


# What the network and the variants saw -------------------------------------------------------------------


def corners(found: dict) -> list[float]:
    return [round(found["bbox"][k], 1) for k in ("x1", "y1", "x2", "y2")]


def distinct(boxes: list, most: float) -> list:
    """The boxes, surest first, without those that overlap a surer one by more than `most`."""
    kept = []
    for box in boxes:
        if not kept or iou(boxes_of(box), boxes_of(kept)).max() <= most:
            kept.append(box)
    return kept


def is_cut(box: list, region: dict, width: int, height: int) -> bool:
    """Whether the edge of a look inside the photo cuts the box, as beaker reckons."""
    x, y, w, h = (region[k] for k in ("x", "y", "width", "height"))
    dx, dy = 0.01 * w, 0.01 * h
    return (
        (x > 0 and box[0] < x + dx)
        or (y > 0 and box[1] < y + dy)
        or (x + w < width and box[2] > x + w - dx)
        or (y + h < height and box[3] > y + h - dy)
    )


def reports(path: Path) -> dict[str, dict]:
    lines = map(json.loads, path.read_text().splitlines())
    return {Path(line["photo"]).stem: line for line in lines}


def candidates(data: Path, part: str) -> dict[str, dict]:
    """For each photo what the network saw, whatever beaker makes of it, and all boxes of birds that some
    variant reports, with the pairs that one variant reports together."""
    runs = data / "runs"
    seen = {}
    for key, line in reports(runs / "looks" / part / "both.jsonl").items():
        found = defaultdict(list)
        for look in line["looks"]:
            for kind, one in look["boxes"]:
                box = corners(one)
                least = PART.get(kind, BIRD)
                size = line["width"], line["height"]
                if one["confidence"] >= least and not is_cut(
                    box, look["region"], *size
                ):
                    found[kind].append((one["confidence"], box))
        seen[key] = {
            kind: sorted(found[kind], key=lambda f: (-f[0], f[1])) for kind in KINDS
        } | {"reported": [], "base": [], "pairs": [], "cut pairs": []}
    for name, _, looks in listed("test1"):
        for look in looks:
            if name == "looks":
                continue
            for key, line in reports(runs / name / part / f"{look}.jsonl").items():
                birds = [corners(bird) for bird in line["birds"]]
                sure = [bird["confidence"] for bird in line["birds"]]
                seen[key]["reported"] += zip(sure, birds, strict=True)
                if name == "base":
                    seen[key]["base"] += zip(sure, birds, strict=True)
                boxes = boxes_of(birds)
                overlap, inside = iou(boxes, boxes), share_inside(boxes, boxes)
                for i in range(len(birds)):
                    for j in range(i):
                        inner = max(inside[i, j], inside[j, i])
                        if overlap[i, j] > 0.3 or inner >= 0.5:
                            # Without the rule for cut boxes there are ten times as many.
                            kind = "cut pairs" if name == "cut-as-whole" else "pairs"
                            seen[key][kind].append([birds[j], birds[i]])
    for one in seen.values():
        one["pairs"] = different(one["pairs"])
        both = different(one["pairs"] + one["cut pairs"], keep=len(one["pairs"]))
        one["cut pairs"] = both[len(one["pairs"]) :]
    return seen


def different(pairs: list, keep: int = 0) -> list:
    """The pairs without copies: where both boxes nearly are those of another pair. The first `keep` stay."""
    kept = pairs[:keep]
    for a, b in sorted(pairs[keep:]):
        for c, d in kept:
            same = iou(boxes_of([a, b]), boxes_of([c, d]))
            if min(same[0, 0], same[1, 1]) > 0.9 or min(same[0, 1], same[1, 0]) > 0.9:
                break
        else:
            kept.append([a, b])
    return kept


# Choosing what to ask -------------------------------------------------------------------------------------


def shuffled(items: list, seed: str) -> list:
    items = list(items)
    random.Random(seed).shuffle(items)
    return items


def owners(files: pd.DataFrame, seen: dict) -> list[Item]:
    """Heads, eyes and beaks that at least half lie in the boxes of two birds that beaker could report."""
    items = []
    for p in files.itertuples():
        # PASCAL-Part tells the owners itself: it gives the controls.
        if p.source in ("oi-no-bird", "voc12"):
            continue
        found = seen[p.id]
        sure = distinct([b for c, b in found["bird"] if c >= SURE_BIRD], 0.7)
        faint = distinct(sure + [b for _, b in found["bird"]], 0.7)
        for kind, apart in (("head", 0.5), ("eye", 0.1), ("beak", 0.1)):
            for part in distinct([b for _, b in found[kind]], apart):
                if not len(sure):
                    continue
                inside = share_inside(boxes_of(part), boxes_of(sure))[0] >= 0.5
                if inside.sum() < 2:
                    continue
                inside = share_inside(boxes_of(part), boxes_of(faint))[0] >= 0.5
                birds = [b for b, yes in zip(faint, inside, strict=True) if yes][:5]
                items.append(Item("owner", p.id, p.source, [part, *birds], kind))
    # Two heads for each eye or beak, and at most three of a photo.
    count, few = Counter(), {True: [], False: []}
    for item in shuffled(items, "owner"):
        head = item.kind == "head"
        count[item.id, head] += 1
        if count[item.id, head] <= 3:
            few[head].append(item)
    return mixed(few[True], few[False])


def mixed(first: list, second: list, many: int = 2) -> list:
    """So many of the first for each of the second, as long as there are some."""
    first, second, both = list(first), list(second), []
    while first or second:
        both += first[:many] + second[:1]
        first, second = first[many:], second[1:]
    return both


def pairs(files: pd.DataFrame, seen: dict) -> list[Item]:
    """Pairs of overlapping boxes, at most three of a photo. Those of IoU above 0.3 come first, then a box
    inside another, and here and there one that only the variant without the rule for cut boxes reports."""
    strata = defaultdict(list)
    for p in files.itertuples():
        for pair in shuffled(seen[p.id]["pairs"], p.id)[:3]:
            close = iou(boxes_of(pair[0]), boxes_of(pair[1]))[0, 0] > 0.3
            name = "overlap" if close else "inside"
            strata[name].append(Item("pair", p.id, p.source, pair, tag=name))
        for pair in shuffled(seen[p.id]["cut pairs"], p.id)[:1]:
            strata["cut"].append(Item("pair", p.id, p.source, pair, tag="cut"))
    overlap, inside, cut = (
        shuffled(strata[k], k) for k in ("overlap", "inside", "cut")
    )
    return mixed(mixed(overlap, inside), cut, 6)


def single_photos(files: pd.DataFrame, labels: pd.DataFrame, seen: dict) -> list[Item]:
    """Photos without a bird, and Open Images' with one: those where a variant sees another, and others."""
    birds = labels[labels.kind == 0].groupby("id")
    boxes = {key: g[["x0", "y0", "x1", "y1"]].to_numpy(float) for key, g in birds}
    told, others = [], []
    for p in files[files.source.isin(["oi-no-bird", "openimages"])].itertuples():
        reported = [b for _, b in sorted(seen[p.id]["reported"], key=lambda f: -f[0])]
        if p.source == "oi-no-bird":
            item = Item("photo", p.id, p.source, reported[:1])
            extra = bool(reported)
        else:
            item = Item("photo", p.id, p.source, [boxes[p.id][0].round(1).tolist()])
            extra = any(
                iou(boxes_of(b), boxes_of(boxes[p.id])).max() < 0.5 for b in reported
            )
        item.tag = "extra" if extra else "drawn"
        (told if extra else others).append(item)
    # Most show what somebody must explain, the others are a sample of the rest.
    return mixed(shuffled(told, "told"), shuffled(others, "others"), 4)


def whole_photos(files: pd.DataFrame, seen: dict) -> list[Item]:
    items = []
    for p in files[files.source == "commons"].itertuples():
        found = seen[p.id]["bird"] + seen[p.id]["base"]
        boxes = distinct([b for _, b in sorted(found, key=lambda f: -f[0])], 0.7)
        if len(boxes) <= MOST_BOXES:
            items.append(Item("whole", p.id, p.source, boxes))
    return shuffled(items, "whole")


# Controls: what people's labels tell ----------------------------------------------------------------------


def controls(files: pd.DataFrame, labels: pd.DataFrame) -> dict[str, list[Item]]:
    chance = random.Random("controls")
    made = defaultdict(list)
    photos = files.set_index("id")
    grouped = {k: g for k, g in labels.groupby("id") if not g.skip.any()}
    pascal = [k for k in grouped if photos.source[k] in ("voc07", "voc12")]
    for key in shuffled(pascal, "pascal"):
        p, g = photos.loc[key], grouped[key]
        birds = g[g.kind == 0][["x0", "y0", "x1", "y1"]].to_numpy(float)
        numbers = g[g.kind == 0].bird.tolist()
        shares = np.sqrt(area(birds) / (p.width * p.height))
        if len(birds) == 1 and 0.25 < shares[0] < 0.7:
            alone(made, key, p, birds[0], chance)
        if len(birds) > 1 and p.parts_complete:
            overlap = iou(birds, birds) - np.eye(len(birds))
            i, j = np.unravel_index(overlap.argmax(), overlap.shape)
            if overlap[i, j] > 0.15:
                item = Item("pair", key, p.source, birds[[i, j]].tolist())
                made["two"].append(with_truth(item, "two", {"a": "two"}))
            heads = {r.bird for r in g[g.kind == 1].itertuples()}
            for r in shuffled(g[g.kind > 0].itertuples(), key):
                box = [r.x0, r.y0, r.x1, r.y1]
                inside = share_inside(boxes_of(box), birds)[0]
                own = numbers.index(r.bird)
                # Its own bird, and those whose boxes hold it or are the nearest.
                away = np.abs(birds - boxes_of(box)).sum(1) / (p.width + p.height)
                near = np.argsort(away - 10 * inside)
                chosen = [own, *(int(n) for n in near if n != own)][:3]
                item = Item(
                    *("owner", key, p.source),
                    [box, *birds[chosen].tolist()],
                    KINDS[r.kind],
                )
                contested = (inside >= 0.5).sum() > 1
                if r.bird in heads and min(box[2] - box[0], box[3] - box[1]) >= 4:
                    name = "contested part" if contested else "part"
                    made[name].append(with_truth(item, name, {"a": 0}))
        if 3 <= len(birds) <= 9 and shares.min() > 0.06:
            several(made, key, p, birds, chance)
    for key in shuffled(files[files.source == "birdsnap"].id, "birdsnap"):
        birds = grouped[key][grouped[key].kind == 0][["x0", "y0", "x1", "y1"]]
        item = Item("photo", key, "birdsnap", birds.to_numpy(float).tolist())
        made["bird"].append(with_truth(item, "bird", {"a": "living"}))
    wanted = {
        "owner": [("contested part", 15), ("part", 8), ("no part", 3)],
        "pair": [("two", 4), ("same", 4), ("piece", 4)],
        "photo": [("bird", 7), ("no bird", 7)],
        "whole": [("several", 4)],
    }
    # A photo is used once, or for two parts of its birds.
    chosen, used = defaultdict(list), {}
    for question, kinds in wanted.items():
        for name, most in kinds:
            few = 0
            for item in made[name]:
                times = used.setdefault(item.id, [])
                again = question == "owner" and name != "no part"
                if few < most and (not times or again and times == ["owner"]):
                    times.append(question)
                    chosen[question].append(item)
                    few += 1
    # Contested parts are few in PASCAL-Part; others take the places that they leave.
    for item in made["part"]:
        if len(chosen["owner"]) < 26 and item.id not in used:
            used[item.id] = ["owner"]
            chosen["owner"].append(item)
    return chosen


def with_truth(item: Item, tag: str, truth: dict) -> Item:
    item.tag, item.truth = tag, truth
    return item


def empty_place(p, birds: np.ndarray, size: np.ndarray, chance) -> list | None:
    """A box of about this size that touches no bird."""
    for shrink in (1, 0.8, 0.6, 0.4):
        for _ in range(30):
            w, h = size * shrink
            if w >= p.width or h >= p.height:
                continue
            x, y = chance.uniform(0, p.width - w), chance.uniform(0, p.height - h)
            box = [round(v, 1) for v in (x, y, x + w, y + h)]
            grown = [
                box[0] - 0.1 * w,
                box[1] - 0.1 * h,
                box[2] + 0.1 * w,
                box[3] + 0.1 * h,
            ]
            if iou(boxes_of(grown), birds).max() == 0:
                return box
    return None


def alone(made: dict, key: str, p, bird: np.ndarray, chance) -> None:
    """Controls from a photo with one bird."""
    w, h = bird[2:] - bird[:2]
    dx, dy = chance.choice([-0.12, 0.12]) * w, chance.choice([-0.12, 0.12]) * h
    limits = [p.width, p.height] * 2
    moved = np.clip(bird + [dx, dy, dx / 2, dy / 2], 0, limits)
    item = Item("pair", key, p.source, [bird.tolist(), moved.round(1).tolist()])
    made["same"].append(with_truth(item, "same", {"a": "same"}))
    half = bird.copy()
    if w > h:
        half[chance.choice([0, 2])] = bird[0] + w * 0.5
    else:
        half[chance.choice([1, 3])] = bird[1] + h * 0.5
    item = Item("pair", key, p.source, [bird.tolist(), half.round(1).tolist()])
    made["piece"].append(with_truth(item, "piece", {"a": "piece"}))
    place = empty_place(p, boxes_of(bird), np.array([w, h]), chance)
    if place:
        item = Item("photo", key, p.source, [place])
        made["no bird"].append(with_truth(item, "no bird", {"a": "neither", "b": "1"}))
        # Its bird, and a frame of a head's size on nothing.
        w, h = np.array([w, h]) * 0.3
        spot = [place[0], place[1], place[0] + w, place[1] + h]
        if max(place[2] - place[0], place[3] - place[1]) > max(w, h):
            item = Item(
                "owner",
                key,
                p.source,
                [[round(v, 1) for v in spot], bird.tolist()],
                "head",
            )
            made["no part"].append(with_truth(item, "no part", {"a": "not"}))


def several(made: dict, key: str, p, birds: np.ndarray, chance) -> None:
    """A photo with one bird unmarked, and one outline round nothing."""
    keep = shuffled(range(len(birds)), key)[1:]
    boxes = birds[keep].tolist()
    place = empty_place(p, birds, (birds[:, 2:] - birds[:, :2]).mean(0), chance)
    if place:
        boxes.append(place)
        item = Item("whole", key, p.source, boxes)
        truth = {"wrong": [len(boxes)], "extra": [], "missing": 1}
        made["several"].append(with_truth(item, "several", truth))


# Drawing --------------------------------------------------------------------------------------------------


def frame(canvas: np.ndarray, box, colour, width: int = 2) -> None:
    x0, y0, x1, y1 = (round(float(v)) for v in box)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (0, 0, 0), width + 2, cv2.LINE_AA)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), colour, width, cv2.LINE_AA)


def tag(
    canvas: np.ndarray, text: str, places, colour, scale: float, taken: list
) -> None:
    """Letters on a dark ground, at the first of the places where no others are."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (w, h), low = cv2.getTextSize(text, font, scale, 2)
    w, h = w + 4, h + low + 2
    spots = []
    for x, y in places(w, h):
        x = int(np.clip(x, 0, canvas.shape[1] - w))
        y = int(np.clip(y, 0, canvas.shape[0] - h))
        spots.append([x, y, x + w, y + h])
    free = [
        s for s in spots if not taken or not shared(boxes_of(s), boxes_of(taken)).any()
    ]
    x, y, *_ = (free or spots)[0]
    taken.append([x, y, x + w, y + h])
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 0, 0), -1)
    at = (x + 2, y + h - low - 1)
    cv2.putText(canvas, text, at, font, scale, colour, 2, cv2.LINE_AA)


def outlines(
    canvas: np.ndarray,
    boxes: list,
    names: list[str],
    width: int,
    scale: float,
    white=(),
) -> None:
    """Coloured frames with names, and a white one. A line that would hide another moves inwards."""
    drawn_, taken = [], [list(box) for box in white]
    for i, box in enumerate(boxes):
        box = np.array(box, float)
        for side, step in ((0, 1), (1, 1), (2, -1), (3, -1)):
            while any(abs(box[side] - other[side]) < 2 * width + 1 for other in drawn_):
                box[side] += step * (width + 1)
        drawn_.append(box)
        frame(canvas, box, COLOURS[i % len(COLOURS)], width)
    for box in white:
        frame(canvas, box, (255, 255, 255), width)
    for i, (x0, y0, x1, y1) in enumerate(drawn_):

        def places(w, h, x0=x0, y0=y0, x1=x1, y1=y1):
            across = [x0, x1 - w, (x0 + x1 - w) / 2, x0 + w, x1 - 2 * w]
            yield from ((x, y0 - h) for x in across)
            yield from ((x, y1) for x in across)
            yield from ((x0 - w, y) for y in (y0, y1 - h, (y0 + y1 - h) / 2))
            yield from ((x1, y) for y in (y0, y1 - h, (y0 + y1 - h) / 2))

        if names:
            tag(canvas, names[i], places, COLOURS[i % len(COLOURS)], scale, taken)


def crop_round(boxes: np.ndarray, margin: float, shape, aspect: float) -> list[int]:
    """The region round the boxes with this aspect, as far as the photo reaches."""
    low, high = boxes[:, :2].min(0), boxes[:, 2:].max(0)
    size = (high - low) * (1 + 2 * margin)
    w, h = max(size[0], size[1] * aspect), max(size[1], size[0] / aspect)
    x, y = (low + high) / 2 - np.array([w, h]) / 2
    height, width = shape[:2]
    x, y = np.clip(x, 0, max(width - w, 0)), np.clip(y, 0, max(height - h, 0))
    return [int(v) for v in (x, y, min(x + w, width), min(y + h, height))]


def view(photo: np.ndarray, region: list[int], width: int, height: int):
    """The region scaled into width × height, and where a point of the photo then lies."""
    x0, y0, x1, y1 = region
    piece = photo[y0:y1, x0:x1]
    scale = min(width / piece.shape[1], height / piece.shape[0])
    size = [max(round(n * scale), 1) for n in (piece.shape[1], piece.shape[0])]
    how = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    small = cv2.resize(piece, size, interpolation=how)
    return small, lambda box: (np.array(box, float) - [x0, y0, x0, y0]) * scale


def paste(canvas: np.ndarray, picture: np.ndarray, x: int, y: int) -> None:
    canvas[y : y + picture.shape[0], x : x + picture.shape[1]] = picture


def drawn(photo: np.ndarray, item: Item, wide: int) -> np.ndarray:
    """A picture with lines above, views without or with few lines below."""
    canvas = np.full((TALL, wide, 3), 40, np.uint8)
    boxes = boxes_of(item.boxes)
    top = TALL - STRIP - GAP if len(boxes) else TALL
    height, width = photo.shape[:2]
    if item.question == "photo":
        region = [0, 0, width, height]
    else:
        region = crop_round(boxes, 0.12, photo.shape, wide / top)
    big, place = view(photo, region, wide, top)
    big = big.copy()
    outlined = boxes[1:] if item.question == "owner" else boxes
    names = [] if item.question == "photo" else list("ABCDE")
    white = []
    if item.question == "owner":
        spot = place(boxes[0])
        middle, half = (spot[:2] + spot[2:]) / 2, (spot[2:] - spot[:2]) / 2
        half = np.maximum(half * 1.15 + 2, 7)
        white = [[*(middle - half), *(middle + half)]]
    outlines(big, [place(box) for box in outlined], names, 2, 0.6, white)
    # The views below get all the height that the picture leaves.
    rest = TALL - big.shape[0] - GAP
    views = []
    if item.question == "owner":
        close = crop_round(boxes[:1], 1.2 if item.kind == "head" else 3, photo.shape, 1)
        side = min(rest, STRIP)
        for lines in (True, False):
            small, place = view(photo, close, side, side)
            small = small.copy()
            if lines:
                frame(small, place(boxes[0]), (255, 255, 255), 1)
            views.append(small)
        views.append(view(photo, region, wide - 2 * (side + GAP), rest)[0])
    elif item.question == "pair":
        views.append(view(photo, region, (wide - 2 * GAP) // 3, rest)[0])
        for box in boxes:
            close = crop_round(boxes_of(box), 0, photo.shape, box_aspect(box))
            views.append(view(photo, close, (wide - 2 * GAP) // 3, rest)[0])
    elif len(boxes):
        close = crop_round(boxes, 0.15, photo.shape, wide / rest)
        views.append(view(photo, close, wide, rest)[0])
    paste(canvas, big, (wide - big.shape[1]) // 2, 0)
    x = 0
    for small in views:
        paste(canvas, small, x, big.shape[0] + GAP)
        x += small.shape[1] + GAP
    return canvas


def box_aspect(box: np.ndarray) -> float:
    return max(box[2] - box[0], 1) / max(box[3] - box[1], 1)


def whole(photo: np.ndarray, item: Item) -> np.ndarray:
    height, width = photo.shape[:2]
    big, place = view(photo, [0, 0, width, height], SIDE, SIDE - HEADER)
    big = big.copy()
    names = [str(n + 1) for n in range(len(item.boxes))]
    outlines(big, [place(box) for box in item.boxes], names, 1, 0.45)
    # Where there is room, the surroundings of the outlines once more without lines.
    high, wide = big.shape[:2]
    below, beside = SIDE - HEADER - high - GAP, SIDE - wide - GAP
    if not item.boxes or max(below, beside) < 150:
        return big
    room = (SIDE, below) if below > beside else (beside, high)
    close = crop_round(boxes_of(item.boxes), 0.1, photo.shape, room[0] / room[1])
    small, _ = view(photo, close, *room)
    if below > beside:
        canvas = np.full((high + GAP + small.shape[0], SIDE, 3), 40, np.uint8)
        paste(canvas, small, 0, high + GAP)
    else:
        canvas = np.full((high, wide + GAP + small.shape[1], 3), 40, np.uint8)
        paste(canvas, small, wide + GAP, 0)
    paste(canvas, big, 0, 0)
    return canvas


def draw_sheet(data: Path, name: str, items: list[Item]) -> np.ndarray:
    question = items[0].question
    columns = -(-ITEMS[question] // 2)
    wide = (SIDE - (columns - 1) * GAP) // columns
    pictures = []
    for n, item in enumerate(items):
        photo = cv2.imread(str(path_of(data, item.source, item.id)))
        if question == "whole":
            picture = whole(photo, item)
            at = (SIDE - picture.shape[1]) // 2, 0
        else:
            picture = drawn(photo, item, wide)
            white = (255, 255, 255)
            tag(picture, str(n + 1), lambda *_: [(0, 0)], white, 0.9, [])
            at = (n % columns) * (wide + GAP), (n // columns) * (TALL + GAP)
        pictures.append((picture, *at))
    height = pictures[0][0].shape[0] if question == "whole" else 2 * TALL + GAP
    canvas = np.zeros((HEADER + height, SIDE, 3), np.uint8)
    title = f"Sheet {name}   {TITLES[question]}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, title, (6, 18), font, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    for picture, x, y in pictures:
        paste(canvas, picture, x, HEADER + y)
    return canvas


# Making ---------------------------------------------------------------------------------------------------


def letters_drawn(item: Item, chance: random.Random) -> Item:
    """The same item with its outlines in another order, and the truth in the new letters."""
    fixed = 1 if item.question == "owner" else 0
    order = list(range(fixed, len(item.boxes)))
    chance.shuffle(order)
    truth = dict(item.truth)
    if item.question == "owner" and truth.get("a") == 0:
        truth["a"] = "ABCDE"[order.index(1)]
    if item.question == "whole" and truth:
        truth = {
            k: [order.index(n - 1) + 1 for n in v] if isinstance(v, list) else v
            for k, v in truth.items()
        }
    boxes = item.boxes[:fixed] + [item.boxes[i] for i in order]
    return Item(**asdict(item) | {"boxes": boxes, "truth": truth})


def choose(files: pd.DataFrame, labels: pd.DataFrame, seen: dict) -> list[list[Item]]:
    """The items of each sheet."""
    known = controls(files, labels)
    asked = {
        "owner": owners(files, seen),
        "pair": pairs(files, seen),
        "photo": single_photos(files, labels, seen),
        "whole": whole_photos(files, seen),
    }
    sheets = []
    for question, items in asked.items():
        chance = random.Random(f"order {question}")
        places = SHEETS[question] * ITEMS[question]
        new = round((places - len(known[question])) / (1 + TWICE))
        items = known[question] + items[:new]
        again = chance.sample(
            items, min(round(TWICE * len(items)), places - len(items))
        )
        items = [letters_drawn(item, chance) for item in items]
        again = [letters_drawn(item, chance) for item in again]
        for item in again:
            item.copy = 1
        # Copies of an item, and items of a photo, go to different sheets.
        per = ITEMS[question]
        rows = [[] for _ in range(-(-(len(items) + len(again)) // per))]
        for item in shuffled(items + again, f"places {question}"):
            free = [r for r in rows if len(r) < per]
            apart = [r for r in free if all(o.id != item.id for o in r)]
            min(apart or free, key=len).append(item)
        sheets += [chance.sample(row, len(row)) for row in rows]
    return shuffled(sheets, "sheets")


def make(args: argparse.Namespace) -> None:
    files = photos_of(args.part)
    labels = pd.read_parquet(HERE / "labels.parquet")
    labels = labels[labels.id.isin(files.id)]
    sheets = choose(files, labels, candidates(args.data, args.part))
    # A name that says nothing about the part.
    name = hashlib.sha256(f"sheets {args.part}".encode()).hexdigest()[:6]
    folder = args.data / "labels" / "sheets" / name
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(HERE / "INSTRUCTIONS.md", args.data / "labels")
    for old in folder.glob("*.png"):
        old.unlink()
    key = []
    for number, items in enumerate(sheets, 1):
        sheet = f"{number:03d}"
        cv2.imwrite(str(folder / f"{sheet}.png"), draw_sheet(args.data, sheet, items))
        for n, item in enumerate(items, 1):
            item.sheet, item.item = sheet, n
            key.append(asdict(item))
    keys = args.data / "keys"
    keys.mkdir(exist_ok=True)
    (keys / f"{args.part}.json").write_text(json.dumps(key, indent=0))
    count = Counter(
        (k["question"], "control" if k["truth"] else "again" if k["copy"] else "new")
        for k in key
    )
    print(f"{folder}: {len(sheets)} sheets, {len(key)} items")
    for (question, what), n in sorted(count.items()):
        print(f"  {question:6s} {what:8s} {n}")


# Collecting -----------------------------------------------------------------------------------------------

CHOICES = {
    "pair": {"same", "piece", "two", "group", "nobird", "unsure"},
    "photo": {"living", "likeness", "neither", "unsure", "-"},
}
COLUMNS = ["sheet", "item", "a", "b", "c"]


def read_answers(
    path: Path, key: list[dict], some: bool = False
) -> dict[tuple[str, int], tuple]:
    """The answers by sheet and item. A third judge is asked only `some` items."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False).map(str.strip)
    if list(table.columns) != COLUMNS:
        sys.exit(f"{path} has the columns {list(table.columns)}, not {COLUMNS}")
    given = {(f"{int(r.sheet):03d}", int(r.item)): r for r in table.itertuples()}
    found, wrong = {}, []
    for k in key:
        place = k["sheet"], k["item"]
        if some and place not in given:
            continue
        try:
            found[place] = parsed(k, given[place])
        except (KeyError, ValueError):
            wrong.append("{}/{}".format(*place))
    if wrong:
        sys.exit(f"{path}: no valid answer for {' '.join(wrong)}")
    return found


def numbers(text: str, most: int) -> list[int]:
    found = sorted({int(n) for n in text.replace("-", " ").split()})
    if any(not 1 <= n <= most for n in found):
        raise ValueError(text)
    return found


def parsed(k: dict, row) -> tuple:
    """An answer that does not depend on the order of the outlines: `A` becomes the box."""
    if k["question"] == "whole":
        if "unsure" in (row.a, row.b):
            return ("unsure",) * len(k["boxes"]), None
        wrong, extra = (numbers(t, len(k["boxes"])) for t in (row.a, row.b))
        state = ["wrong" if n in wrong else "extra" if n in extra else "bird"
                 for n in range(1, len(k["boxes"]) + 1)]  # fmt: skip
        missing = None if row.c == "unsure" else int(row.c)
        by_box = sorted(zip(map(tuple, k["boxes"]), state, strict=True))
        return tuple(s for _, s in by_box), missing
    if k["question"] == "owner":
        if row.a in ("none", "not", "unsure"):
            return (row.a,)
        letters = "ABCDE"[: len(k["boxes"]) - 1]
        if not row.a or set(row.a) - set(letters):
            raise ValueError(row.a)
        return (tuple(sorted(tuple(k["boxes"][1 + letters.index(x)]) for x in row.a)),)
    if row.a not in CHOICES[k["question"]]:
        raise ValueError(row.a)
    if k["question"] == "photo":
        if row.b not in ("0", "1", "2", "3", "unsure"):
            raise ValueError(row.b)
        return row.a, row.b
    return (row.a,)


def right(k: dict, answer: tuple) -> bool:
    """Whether a control was answered as the labels say."""
    truth = k["truth"]
    if k["question"] == "whole":
        order = sorted(range(len(k["boxes"])), key=lambda i: tuple(k["boxes"][i]))
        state = [
            "wrong" if n + 1 in truth["wrong"] else "extra" if n + 1 in truth["extra"] else "bird"
            for n in order
        ]  # fmt: skip
        return answer == (tuple(state), truth["missing"])
    if k["question"] == "owner" and truth["a"] in "ABCDE":
        return answer == ((tuple(k["boxes"][1 + "ABCDE".index(truth["a"])]),),)
    return answer[0] == truth["a"] and truth.get("b", answer[-1]) == answer[-1]


def majority(answers: list[tuple]) -> tuple | None:
    """What most say, part by part; None where two judges differ and no third decides."""
    said = []
    for parts in zip(*answers, strict=True):
        if isinstance(parts[0], tuple) and parts[0] and isinstance(parts[0][0], str):
            inner = majority([tuple(p) for p in parts])  # box by box
            if inner is None:
                return None
            said.append(inner)
            continue
        (value, count), *_ = Counter(parts).most_common()
        if count * 2 <= len(parts):
            if len(parts) < 3:
                return None
            counts = all(isinstance(p, int) for p in parts)
            value = sorted(parts)[1] if counts else "unsure"
        said.append(value)
    return tuple(said)


def kappa(pairs_: list[tuple]) -> float:
    """Cohen's: agreement beyond what the judges' habits alone would give."""
    same = np.mean([a == b for a, b in pairs_])
    first, second = (Counter(p[i] for p in pairs_) for i in (0, 1))
    chance = sum(first[v] * second[v] for v in first) / len(pairs_) ** 2
    return float((same - chance) / (1 - chance)) if chance < 1 else 1.0


def plain(answer: tuple) -> str:
    """For kappa: owners differ from item to item, so only whether one was named counts."""
    return "named" if isinstance(answer[0], tuple) else str(answer[0])


def collect(args: argparse.Namespace) -> None:
    key = json.loads((args.data / "keys" / f"{args.part}.json").read_text())
    judges = [read_answers(path, key) for path in args.answers[:2]]
    third = read_answers(args.answers[2], key, True) if len(args.answers) > 2 else {}
    for question in TITLES:
        items = [k for k in key if k["question"] == question]
        places = [(k["sheet"], k["item"]) for k in items]
        both = [(judges[0][p], judges[1][p]) for p in places]
        line = f"{question:6s} {len(items):4d} items, judges agree on {np.mean([a == b for a, b in both]):.0%}"
        if question != "whole":
            line += f", kappa {kappa([(plain(a), plain(b)) for a, b in both]):.2f}"
        print(line)
        for n, judge in enumerate(judges, 1):
            for name in sorted({k["tag"] for k in items if k["truth"]}):
                known = [k for k in items if k["truth"] and k["tag"] == name]
                good = sum(right(k, judge[k["sheet"], k["item"]]) for k in known)
                print(f"    judge {n}: {good} of {len(known)} controls right: {name}")
            twice = defaultdict(list)
            for k in items:
                what = (
                    question,
                    k["id"],
                    k["kind"],
                    tuple(sorted(map(tuple, k["boxes"]))),
                )
                twice[what].append(judge[k["sheet"], k["item"]])
            again = [a for a in twice.values() if len(a) == 2]
            same = sum(a[0] == a[1] for a in again)
            print(f"    judge {n}: {same} of {len(again)} items answered alike twice")

    rows, open_ = [], []
    for k in key:
        if k["truth"] or k["copy"]:
            continue
        place = k["sheet"], k["item"]
        given = [judge[place] for judge in judges]
        answer = majority(given) or (
            majority([*given, third[place]]) if place in third else None
        )
        if answer is None:
            open_.append(place)
            continue
        rows.append(judged_row(args.part, k, answer))
    if open_:
        path = args.data / "labels" / f"third-{args.part}.csv"
        pd.DataFrame(open_, columns=["sheet", "item"]).to_csv(path, index=False)
        print(f"{len(open_)} items need a third judge: {path}")
        return
    path = args.out
    table = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path, dtype=str, keep_default_na=False)
        table = pd.concat([old[old.part != args.part], table])
    table.sort_values(["part", "question", "id"], kind="stable").to_csv(
        path, index=False
    )
    print(f"{len(rows)} answers of {args.part} written to {path}")


def judged_row(part: str, k: dict, answer: tuple) -> dict:
    row = {
        "part": part,
        "id": k["id"],
        "question": k["question"],
        "kind": k["kind"],
        "boxes": json.dumps(k["boxes"]),
        "answer": answer[0],
        "more": "",
    }
    if k["question"] == "owner" and isinstance(answer[0], tuple):
        order = [tuple(box) for box in k["boxes"][1:]]
        row["answer"] = "".join(sorted("ABCDE"[order.index(box)] for box in answer[0]))
    if k["question"] == "photo":
        row["more"] = answer[1]
    if k["question"] == "whole":
        boxes = sorted(map(tuple, k["boxes"]))
        row["boxes"] = json.dumps(boxes)
        told = {
            name: [n for n, state in enumerate(answer[0], 1) if state == name]
            for name in ("wrong", "extra", "unsure")
        }
        missing = answer[1]
        row["answer"] = (
            "unsure" if missing is None else json.dumps(told | {"missing": missing})
        )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    draw = commands.add_parser("make")
    take = commands.add_parser("collect")
    take.add_argument("answers", nargs="+", type=Path)
    take.add_argument("--out", type=Path, default=HERE / "judged.csv")
    for command in (draw, take):
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--part", required=True)
    args = parser.parse_args()
    if args.command == "collect" and len(args.answers) not in (2, 3):
        parser.error("two judges, or three")
    {"make": make, "collect": collect}[args.command](args)


if __name__ == "__main__":
    main()
