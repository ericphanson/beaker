"""Birds that the photo cuts off: does the cutout reach the edge of the photo, or is a strip missing?

    uv run --with-requirements score.py python -I strips.py --data DATA PART [VALUE...]
    uv run --with-requirements score.py python -I strips.py --data DATA PART --beaker FILE [--only 40]

A detected box often ends a few pixels before the edge, and what lies outside it is cleared. The first form
works out from the masks of `after` and `after-unclipped` what values of `AT_EDGE` in cutout.rs do. The
second lets that program cut out some of the photos on which `AT_EDGE` makes a difference, into
runs/after-edge, and says whether it gives what was worked out.
"""

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score

AT_EDGE = 0.01  # as in cutout.rs
DEEP = 3  # pixels; a cutout that begins further in does not reach the edge
FEW = 0.02  # of the photo's longer side: shorter contacts with the edge do not count


def at_edge(box: list, shape: tuple[int, int], room: float) -> tuple[list, list]:
    """The box in whole pixels, and the same with the sides moved that end near the edge."""
    height, width = shape
    x1, y1, x2, y2 = box[:4]
    old = [max(int(x1), 0), max(int(y1), 0)]
    old += [min(math.ceil(x2), width), min(math.ceil(y2), height)]
    near = int(room * max(old[2] - old[0], old[3] - old[1]))
    new = [0 if side <= near else side for side in old[:2]]
    new += [
        last if side + near >= last else side
        for side, last in zip(old[2:], (width, height))
    ]
    return old, new


def filled(after, unclipped, boxes: list, room: float) -> np.ndarray:
    """What `after` would be, if boxes near the edge reached it."""
    mask = after.copy()
    for box in boxes:
        old, new = at_edge(box, mask.shape, room)
        if old != new:
            part = np.s_[new[1] : new[3], new[0] : new[2]]
            mask[part] = np.maximum(mask[part], unclipped[part])
    return mask


def strips(label, unclipped, mask) -> tuple[bool, bool]:
    """Whether the photo cuts off a bird that the model sees up to the edge, and whether the mask lacks it
    there."""
    bird = (label > 0) & (label < score.BOX_ONLY)
    cut_off = lacks = False
    for turn in range(4):
        here, seen, shown = (np.rot90(m, turn) for m in (bird, unclipped, mask))
        contact = here[0] & (seen[:DEEP] >= 128).any(0)
        if contact.sum() < max(8, FEW * max(label.shape)):
            continue
        cut_off = True
        missing = contact & ~(shown[:DEEP] >= 128).any(0)
        lacks |= bool(missing.sum() >= contact.sum() / 2)
    return cut_off, lacks


def bad(facts: dict) -> bool:
    return bool(
        facts["lost"] > score.SPOILED
        or (facts["stray"] or 0) > score.SPOILED
        or facts["gone"]
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("part", choices=score.PARTS)
    parser.add_argument("values", type=float, nargs="*", default=[0.0, AT_EDGE])
    parser.add_argument("--beaker", type=Path)
    parser.add_argument("--only", type=int, default=40)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    opened = (score.HERE / "OPENED.md").read_text()
    if args.part != "dev" and f"\n| {args.part} |" not in opened:
        raise SystemExit(f"{args.part} is sealed")
    facts = score.with_birds(score.load(args.data, [args.part], "after", "facts"))
    rows = {row["id"]: row for row in facts.to_dicts()}
    listing = args.data / "runs" / "boxes" / f"{args.part}.jsonl"
    boxes = {row["id"]: row["boxes"] for row in map(json.loads, listing.open())}

    def mask(variant: str, name: str) -> np.ndarray:
        return score.mask_of(args.data / "runs" / variant / args.part, rows[name])

    def changes(name: str, room: float) -> bool:
        shape = rows[name]["height"], rows[name]["width"]
        ends = (at_edge(box, shape, room) for box in boxes[name])
        return any(old != new for old, new in ends)

    if args.beaker:
        args.beaker, args.env = args.beaker.resolve(), dict(os.environ)
        args.jobs, args.device = 1, "cpu"
        args.options, args.set, args.commit = [], "", None
        photos = score.photo_paths(args.data / args.part / "photos")
        names = [name for name in rows if changes(name, AT_EDGE)]
        names = random.Random(1).sample(names, min(args.only, len(names)))
        folder = args.data / "runs" / "after-edge" / args.part
        folder.mkdir(parents=True, exist_ok=True)
        score.note(folder, args)
        score.cut_out([photos[name] for name in names], folder, args, [])
        shares = []
        for name in names:
            new = mask("after-edge", name) >= 128
            both = mask("after", name), mask("after-unclipped", name)
            wanted = filled(*both, boxes[name], AT_EDGE) >= 128
            shares.append((new != wanted).sum() / max(wanted.sum(), 1))
        print(
            f"{len(names)} photos: the masks differ from what was worked out in {np.median(shares):.2%} of the "
            f"cutout in the median, and in {max(shares):.2%} at most"
        )
        return

    found = {value: [] for value in args.values}
    for name, row in rows.items():
        label = score.read(args.data / args.part / "labels" / f"{name}.png")
        after, unclipped = mask("after", name), mask("after-unclipped", name)
        before = score.compare(label, after, row["complete"])
        for value in args.values:
            changed = changes(name, value)
            new, now = after, before
            if changed:
                new = filled(after, unclipped, boxes[name], value)
                now = score.compare(label, new, row["complete"])
            cut_off, lacks = strips(label, unclipped, new)
            found[value].append(
                dict(
                    changed=changed,
                    cut_off=cut_off,
                    lacks=lacks,
                    worse=bad(now) and not bad(before),
                    better=bad(before) and not bad(now),
                    stray=(now["stray"] or 0) > (before["stray"] or 0) + 0.01,
                )
            )
    table = []
    for value, lines in found.items():
        n = {key: sum(line[key] for line in lines) for key in lines[0]}
        share = f"{n['lacks']} of {n['cut_off']}"
        row = [f"{value:.1%}", n["changed"], share, n["worse"], n["better"], n["stray"]]
        table.append(row)
    head = ["box moved within", "photos changed", "strip missing", "newly spoiled"]
    head += ["rescued", "over 1% more stray"]
    print(f"# {args.part}: birds that the photo cuts off, {len(rows)} photos\n")
    print(score.table(head, table))


if __name__ == "__main__":
    main()
