# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "pandas", "pillow", "pyarrow"]
# ///
"""How often the direction of a head is right if the detector finds neither an eye nor a bill (see PLAN.md).

    uv run looks.py shrink JOINTS OUT      # each photo in four sizes, OUT/1.0 to OUT/0.15
    beaker detect --json --confidence 0.25 OUT/1.0 > OUT/1.0.jsonl      # the same for the other sizes
    uv run looks.py measure JOINTS OUT     # writes looks.csv
    uv run looks.py compare choose         # or confirm

JOINTS is the folder of the labels for the joints of birds: birds.parquet, photos and labels.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

SIZES = [1.0, 0.5, 0.25, 0.15]
TABLE = Path(__file__).with_name("looks.csv")
# As in beaker-collage/src/bird.rs.
SURE_EYE, CENTRAL_BILL = 0.35, 0.25


def wrap(angle):
    return (angle + 180) % 360 - 180


def shrink(job):
    from PIL import Image, ImageFilter

    source, name, out = job
    photo = Image.open(source).convert("RGB")
    width, height = photo.size
    behind = (
        photo.resize((32, 32))
        .resize(photo.size, Image.BICUBIC)
        .filter(ImageFilter.GaussianBlur(20))
    )
    for size in SIZES:
        page = photo
        if size < 1:
            small = photo.resize(
                (round(width * size), round(height * size)), Image.LANCZOS
            )
            page = behind.copy()
            page.paste(
                small, ((width - small.width) // 2, (height - small.height) // 2)
            )
        page.save(out / str(size) / f"{name}.png", compress_level=1)


def corners(box):
    return np.array([box["x1"], box["y1"], box["x2"], box["y2"]])


def in_photo(box, corner, size):
    """A box in the pixels of the photo before it was shrunk."""
    return (corners(box) - np.tile(corner, 2)) / size


def middle(box):
    return (box[:2] + box[2:]) / 2


def side(box):
    return float(np.sqrt(np.prod(box[2:] - box[:2])))


def overlap(a, b):
    size = np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])
    both = np.prod(size) if (size > 0).all() else 0.0
    return both / (np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - both)


def looks_at_us(head, eyes, bill):
    """The rule of the collage, with all boxes in pixels of the photo."""
    sure = [middle(box) for box, confidence in eyes if confidence >= SURE_EYE]
    if len(sure) > 1:
        line = sure[1] - sure[0]
        if (
            bill is None
            or 0.15 <= (middle(bill) - sure[0]) @ line / max(line @ line, 1e-6) <= 0.85
        ):
            return True
    return bill is not None and np.linalg.norm(
        middle(bill) - middle(head)
    ) < CENTRAL_BILL * side(head)


def measure(joints, out):
    birds = pd.read_parquet(joints / "birds.parquet").set_index("name")
    birds = birds[birds.split.isin(["dev", "train"])]
    labels = [
        json.loads(line)
        for split in ("dev", "train")
        for line in (joints / f"labels/{split}.jsonl").read_text().splitlines()
    ]
    labels = {label["photo"]: label for label in labels}
    is_first = {
        name: split == "dev" or int(name[-4:]) < 300
        for name, split in birds.split.items()
    }
    people = {birds.observer[name] for name, first in is_first.items() if first}
    rows, starts = [], {}
    for size in SIZES:
        for line in (out / f"{size}.jsonl").read_text().splitlines():
            record = json.loads(line)
            name = Path(record["photo"]).stem
            bird, label = birds.loc[name], labels[name]
            if "bad" in label or (not is_first[name] and bird.observer in people):
                continue
            shape = np.array([record["width"], record["height"]])
            corner = (shape - np.round(shape * size)) // 2
            whole = partial(in_photo, corner=corner, size=size)
            wanted = np.array(bird.box) * np.tile(shape, 2)
            found = max(
                record["birds"],
                key=lambda b: overlap(whole(b["bbox"]), wanted),
                default=None,
            )
            row = {
                "name": name,
                "photo": bird.photo,
                "part": "choose" if is_first[name] else "confirm",
                "size": size,
            }
            row["found"] = (
                found is not None and overlap(whole(found["bbox"]), wanted) > 0.5
            )
            rows.append(row)
            if not row["found"] or not found.get("head"):
                continue
            head = whole(found["head"]["bbox"])
            eyes = [
                (whole(eye["bbox"]), eye["confidence"])
                for eye in found.get("eyes") or []
            ]
            bill = whole(found["beak"]["bbox"]) if found.get("beak") else None
            shows = (
                "at us"
                if looks_at_us(head, eyes, bill)
                else "face"
                if eyes or bill is not None
                else "neither"
            )
            row |= {
                "shows": shows,
                "head_pixels": side(head) * size,
                "head_confidence": found["head"]["confidence"],
            }
            row |= {
                "head": found["head"].get("angle_degrees"),
                "body": found.get("angle_degrees"),
            }
            if size == 1:
                sure = max(eyes, key=lambda eye: eye[1], default=(head, 0.0))
                starts[name] = (
                    middle(sure[0] if sure[1] >= SURE_EYE else head),
                    side(head),
                )
            if label["bill"] and name in starts:
                left, top, right, bottom = bird.area
                bill = np.array([left, top]) + np.array(label["bill"]) / 100 * [
                    right - left,
                    bottom - top,
                ]
                start, reach = starts[name]
                x, y = bill - start
                row |= {
                    "far": np.hypot(x, y) / reach,
                    "right": np.degrees(np.arctan2(y, x)) % 360,
                }
    pd.DataFrame(rows).round(3).to_csv(TABLE, index=False)


def share(birds, is_right, among=None):
    """The share of the pictures with its 95% interval, from drawing the birds again, each with all of its sizes."""
    among = np.ones(len(birds)) if among is None else among.astype(float)
    names, bird = np.unique(birds.name, return_inverse=True)
    right = np.bincount(bird, among * is_right, len(names))
    all_ = np.bincount(bird, among, len(names))
    draws = np.random.default_rng(0).multinomial(
        len(names), np.full(len(names), 1 / len(names)), 10000
    )
    low, high = np.percentile((draws @ right) / (draws @ all_), [2.5, 97.5])
    return f"{right.sum() / all_.sum():.0%} [{low:.0%}, {high:.0%}]"


def compare(part):
    table = pd.read_csv(TABLE)
    table = table[table.part == part]
    print(f"{table.name.nunique()} birds, {len(table)} pictures")
    shows = table.shows.fillna("no head").where(table.found, "not found")
    print(pd.crosstab(table["size"], shows).to_string(), "\n")
    known = table[(table.far > 0.3) & table["head"].notna()].copy()
    known["off"] = abs(wrap(known["head"] - known.right))
    known["bent"] = abs(wrap(known["head"] - known.body))
    faces, birds = known[known.shows == "face"], known[known.shows == "neither"]
    print(
        f"With eye or bill: {len(faces)} pictures of {faces.name.nunique()} birds, median error {faces.off.median():.0f}°,"
    )
    print(
        f"within 45° {share(faces, faces.off <= 45)}, over 90° {share(faces, faces.off > 90)}"
    )
    print(
        f"With neither: {len(birds)} pictures of {birds.name.nunique()} birds, median error {birds.off.median():.0f}°\n"
    )
    print(
        "| Direction | Birds that get one | Within 45° | Over 90° off | Look past a point |"
    )
    print("|---|---|---|---|---|")
    print("| None (before) | 0% | | | 50% |")
    right, wrong = birds.off <= 45, birds.off > 90
    for name, most in (
        ("Of the head", 360),
        *((f"If within {most}° of the body", most) for most in (60, 90, 120)),
    ):
        gets = birds.bent <= most if most < 360 else birds.off >= 0
        past = (wrong & gets) + 0.5 * ~gets
        cells = [
            share(birds, gets),
            share(birds, right, gets),
            share(birds, wrong, gets),
            share(birds, past),
        ]
        print("|", name, "|", " | ".join(cells), "|")
    print()
    for size, group in birds.groupby("size"):
        print(
            f"size {size}: {len(group)}, within 45° {(group.off <= 45).mean():.0%}, over 90° {(group.off > 90).mean():.0%}"
        )


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["shrink", joints, out]:
            joints, out = Path(joints), Path(out)
            birds = pd.read_parquet(joints / "birds.parquet")
            birds = birds[birds.split.isin(["dev", "train"])]
            for size in SIZES:
                (out / str(size)).mkdir(parents=True, exist_ok=True)
            with ProcessPoolExecutor(4) as pool:
                jobs = (
                    (joints / f"photos/{photo}.jpg", name, out)
                    for name, photo in zip(birds.name, birds.photo)
                )
                list(pool.map(shrink, jobs, chunksize=8))
        case ["measure", joints, out]:
            measure(Path(joints), Path(out))
        case ["compare", ("choose" | "confirm") as part]:
            compare(part)
        case _:
            sys.exit(__doc__)
