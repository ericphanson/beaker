"""The second validation set ("val2"): find the boxes on which people and detectors disagree, show them, and use the answers.

    python val2.py doubts --data DIR --list val2.parquet --out doubts.parquet
    python val2.py sheets --data DIR --list val2.parquet --doubts doubts.parquet --out sheets/
    python val2.py settle --data DIR --list val2.parquet --doubts doubts.parquet --answers answers.txt --out val2.parquet

    python val2.py export --data DIR --list small-val2.parquet --out val2/

`export` writes the photos as single files with their boxes for dev.py: `chosen = val2.photos(Path("val2"))` gives the same
kind of list as `teachers.photos`, and `dev.predict` reads the photos in val2/photos.

A box is in doubt if people and detectors disagree about it: a labeled bird that no detector finds, or a box of the present
detector, D-FINE-X or the small detector (score of 0.35 or more) without a label. In the photos from nature, which have no
boxes by people, a box is a label without a question if both teachers are sure about it. The sheets do not say whose box it is.

An answer is one letter for each box of a sheet, such as `003 bbxb?dbb...`:
b  bird, and the box fits         s  bird, but the box is much too large or too small, or has several birds
x  no bird                        p  a part of a bird, or a second box on one that has a box
d  a drawing, statue or toy       ?  cannot tell
m  the photo has many birds without a box and is left out
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(HERE.parent),
    str(HERE.parents[1] / "evaluation" / "detector" / "small"),
]
from data import Pack, decode  # noqa: E402
from teachers import iou, shared  # noqa: E402

LOW, SURE = 0.35, 0.6
CORNERS = ["x0", "y0", "x1", "y1"]
WIDE, HIGH, CELL = 8, 5, 196


def clusters(found: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """The boxes of all detectors, those on the same object as one: boxes, and the best score of each detector."""
    boxes = np.concatenate([f[:, :4] for f in found.values()])
    score = np.concatenate([f[:, 4] for f in found.values()])
    by = np.concatenate([np.full(len(f), k) for k, f in enumerate(found.values())])
    free, chosen, scores = np.ones(len(boxes), bool), [], []
    fit = iou(boxes, boxes)
    for k in np.argsort(-score):
        if free[k]:
            mine = free & (fit[k] >= 0.5)
            free &= ~mine
            chosen.append(boxes[k])
            scores.append(
                [score[mine & (by == j)].max(initial=0) for j in range(len(found))]
            )
    return np.reshape(chosen, (-1, 4)), np.reshape(scores, (-1, len(found)))


def doubts(args) -> None:
    table = pd.read_parquet(args.data / args.list)
    seen = {}
    for name in ("now", "quarters", "x", "small"):
        parts = args.data.glob(f"see-{name}*.parquet")
        one = pd.concat([pd.read_parquet(p) for p in parts])
        one = one[one.id.isin(table.id)].drop_duplicates(["id", *CORNERS])
        one = one[one.score >= 0.1]
        seen[name] = {
            k: g[[*CORNERS, "score"]].to_numpy(float) for k, g in one.groupby("id")
        }
    none, rows = np.zeros((0, 5)), []
    for r in table.itertuples():
        size = np.array([r.width, r.height] * 2, float)
        people = np.reshape(r.boxes, (-1, 4)) / size
        skip = np.reshape(r.skip, (-1, 4)) / size
        mine = {k: v.get(r.id, none) for k, v in seen.items()}
        mine["now"] = np.concatenate([mine["now"], mine.pop("quarters")])
        boxes, scores = clusters(mine)
        best = scores.max(1, initial=0)
        fit = iou(people, boxes)
        for k, box in enumerate(people):
            sure = (fit[k] >= 0.5) & (best >= LOW)
            rows.append((r.id, *box, "people", 1.0, not sure.any(), 0, 0, 0))
        for k in np.flatnonzero(best >= LOW):
            if len(people) and fit[:, k].max() >= 0.5:
                continue
            area = (boxes[k, 2:] - boxes[k, :2]).prod()
            if len(skip) and (shared(boxes[k][None], skip) / area).max() > 0.5:
                continue
            both = r.source == "inat-birds" and (scores[k, :2] >= SURE).all()
            rows.append((r.id, *boxes[k], "detectors", best[k], not both, *scores[k]))
    names = ["by", "best", "doubt", "s_now", "s_x", "s_small"]
    found = pd.DataFrame(rows, columns=["id", *CORNERS, *names])
    found["source"] = found.id.map(table.set_index("id").source)
    found = found.sample(frac=1, random_state=0)
    # The boxes of a photo are next to each other, but the photos and the boxes are in a random order.
    first = found[found.doubt].drop_duplicates("id").id
    place = pd.Series(np.arange(len(first)), index=first)
    found["place"] = found.id.map(place)
    found = found.sort_values(
        ["doubt", "place"], ascending=[False, True], kind="stable"
    )
    found.reset_index(drop=True).to_parquet(args.out)
    print(found.groupby(["source", "by", "doubt"]).size().unstack(fill_value=0))
    print("photos with doubts:", found[found.doubt].id.nunique(), "of", len(table))


def cell(
    photo: np.ndarray, box: np.ndarray, others: np.ndarray, name: str
) -> np.ndarray:
    """The surroundings of a box: at least 2.6 times its longer side. Other labels are thin."""
    height, width = photo.shape[:2]
    middle, long = (box[:2] + box[2:]) / 2, (box[2:] - box[:2]).max()
    side = min(max(2.6 * long, 0.2 * max(height, width)), max(height, width))
    low = np.clip(middle - side / 2, 0, np.maximum([width - side, height - side], 0))
    high = np.minimum(low + side, [width, height])
    x0, y0, x1, y1 = np.concatenate([low, high]).astype(int)
    part = photo[y0 : max(y1, y0 + 2), x0 : max(x1, x0 + 2)]
    scale = (CELL - 4) / max(part.shape[:2])
    way = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    part = cv2.resize(part, None, fx=scale, fy=scale, interpolation=way)
    out = np.full((CELL, CELL, 3), 40, np.uint8)

    def draw(b: np.ndarray, color, wide: int) -> None:
        a = ((b - [x0, y0, x0, y0]) * scale).round().astype(int)
        cv2.rectangle(part, tuple(a[:2].tolist()), tuple(a[2:].tolist()), color, wide)

    for b in others:
        draw(b, (120, 200, 255), 1)
    draw(box, (255, 40, 40), 2)
    out[2 : 2 + part.shape[0], 2 : 2 + part.shape[1]] = part[: CELL - 2, : CELL - 2]
    cv2.putText(out, name, (5, CELL - 8), 0, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(out, name, (5, CELL - 8), 0, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
    return out


def sheets(args) -> None:
    pack = Pack(args.data / args.list)
    where = pd.Series(np.arange(len(pack.table)), index=pack.table.id)
    found = pd.read_parquet(args.doubts)
    some = found[found.doubt & found.id.isin(where.index)]
    settled = {
        k: g[CORNERS].to_numpy(float) for k, g in found[~found.doubt].groupby("id")
    }
    args.out.mkdir(exist_ok=True)
    full = WIDE * HIGH
    for number, start in enumerate(range(0, len(found[found.doubt]), full)):
        page = np.full((HIGH * CELL, WIDE * CELL, 3), 40, np.uint8)
        mine = found[found.doubt].iloc[start : start + full]
        for k, r in enumerate(mine.itertuples()):
            if r.id not in where.index:  # it is on another machine
                continue
            i = where[r.id]
            photo = decode(pack.jpeg(i))
            size = np.array([photo.shape[1], photo.shape[0]] * 2)
            others = settled.get(r.id, np.zeros((0, 4))) * size
            box = np.array([r.x0, r.y0, r.x1, r.y1]) * size
            y, x = divmod(k, WIDE)
            page[y * CELL : (y + 1) * CELL, x * CELL : (x + 1) * CELL] = cell(
                photo, box, others, f"{k + 1}"
            )
        file = str(args.out / f"{number:03d}.jpg")
        cv2.imwrite(file, page[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])
    print(len(some), "boxes")


def settle(args) -> None:
    """b becomes a label; s, d and ? are ignored; x and p are no label, so a detector's box there is a mistake."""
    table = pd.read_parquet(args.data / args.list)
    found = pd.read_parquet(args.doubts)
    said = {}
    for line in args.answers.read_text().splitlines():
        number, _, letters = line.partition(" ")
        for k, letter in enumerate(letters.replace(" ", "")):
            said[int(number) * WIDE * HIGH + k] = letter
    found["answer"] = [
        said.get(i, "") if doubt else "b" for i, doubt in enumerate(found.doubt)
    ]
    table = table[~table.id.isin(found.id[found.answer == "m"])].copy()
    missing = found[found.answer == ""]
    print("without an answer:", len(missing))
    print(
        found[found.doubt]
        .groupby(["source", "by", "answer"])
        .size()
        .unstack(fill_value=0)
    )
    label, ignore = (
        {
            k: g[CORNERS].to_numpy(float)
            for k, g in found[found.answer.isin(list(letters))].groupby("id")
        }
        for letters in ("b", "sd?")
    )
    none = np.zeros((0, 4))
    boxes, skip = [], []
    for r in table.itertuples():
        size = np.array([r.width, r.height] * 2, float)
        boxes.append((label.get(r.id, none) * size).astype(np.float32).ravel())
        old = np.reshape(r.skip, (-1, 4)).astype(np.float32)
        new = (ignore.get(r.id, none) * size).astype(np.float32)
        skip.append(np.concatenate([old, new]).ravel())
    table["boxes"], table["skip"] = boxes, skip
    table["classes"] = [np.zeros(len(b) // 4, np.int8) for b in boxes]
    table.to_parquet(args.out)
    count = table.boxes.map(len) // 4
    print(
        table.assign(birds=count, empty=count == 0)
        .groupby("source")[["birds", "empty"]]
        .sum()
    )


GROUPS = {"inat-birds": "nature", "openimages-2": "everyday"}


def export(args) -> None:
    pack = Pack(args.data / args.list)
    (args.out / "photos").mkdir(parents=True, exist_ok=True)
    every = []
    for i, r in enumerate(pack.table.itertuples()):
        (args.out / "photos" / f"{r.id}.jpg").write_bytes(pack.jpeg(i))
        size = np.array([r.width, r.height] * 2, float)
        birds, skip = (np.reshape(b, (-1, 4)) / size for b in (r.boxes, r.ignore))
        group = GROUPS.get(r.source, "hard no birds")
        boxes = {"birds": birds.round(5).tolist(), "skip": skip.round(5).tolist()}
        every.append({"id": r.id, "set": f"val2 {group}", **boxes, "whole": True})
    (args.out / "val2.json").write_text(json.dumps(every))
    print(len(every), "photos")


def photos(folder: Path) -> list[dict]:
    """The photos that `export` wrote, like those of teachers.photos."""
    every = json.loads((folder / "val2.json").read_text())
    for photo in every:
        for name in ("birds", "skip"):
            photo[name] = np.reshape(photo[name], (-1, 4)).astype(float)
    return every


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    steps = {"doubts": doubts, "sheets": sheets, "settle": settle, "export": export}
    parser.add_argument("what", choices=steps)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--list", required=True)
    parser.add_argument("--doubts", type=Path)
    parser.add_argument("--answers", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    steps[args.what](args)


if __name__ == "__main__":
    main()
