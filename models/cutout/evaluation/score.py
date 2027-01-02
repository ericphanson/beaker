# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "onnx", "opencv-python-headless", "polars", "scipy"]
# ///
"""Run beaker on the photos, compare its cutouts with the outlines, and sum up.

    uv run --with-requirements score.py python -I score.py --data DATA COMMAND

    small PART                      make photos whose opacity and colours are known
    run VARIANT PART --beaker FILE [-- OPTIONS]
                                    cut out all photos of a part; continues where it stopped
    colours VARIANT PART --beaker FILE
                                    cut those out with their true opacity
    times VARIANT PART --beaker FILE
                                    seconds per photo, on --only photos of each kind
    measure VARIANT PART            compare with the outlines; writes a table with a row per photo
    report PART VARIANT [OTHER...]  sum up, OTHER against VARIANT; several parts: sealed-1+sealed-2

PART is dev or sealed-1 to sealed-4. Results are in DATA/runs/VARIANT/PART. `report` shows a
sealed part only with `--open "QUESTION"`, and then notes that in OPENED.md. What is measured, and
why, is in PLAN.md.
"""

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import polars as pl
from scipy.stats import beta

HERE = Path(__file__).resolve().parent
SEALED = ("sealed-1", "sealed-2", "sealed-3", "sealed-4")
PARTS = ("dev", *SEALED)
BOX_ONLY, OPEN = 254, 255

# The measures of PLAN.md.
BAND = 0.02  # of a bird's longer side, on both sides of its outline
LEAST_BAND = 2
TINY = 32  # pixels; a shorter bird is only found or missing
MATTERS = 1 / 3  # of the length of the largest bird
SPOILED = 0.10
HAZE = (0.02, 0.5)
HAZY = 0.01
CUT = 0.01
TOO_LONG = 0.2
TRIM_MARGIN = 0.05  # as in cutout.rs
MARGIN, MODEL = 0.25, 768  # what the model sees round a bird, and at how many pixels

SHRINK = 4
FINE = ("cod10k", "entityseg", "big")
FINE_LEAST = 200
SOFT = (4, 8, 16)  # pixels
SOFT_MOST = 1500  # pixels; larger photos are shrunk to less than this

DRAWS = 4000


# ---------------------------------------------------------------- the photos


def listed(part: str) -> pl.DataFrame:
    """The photos of a part that can be judged. Those from iNaturalist have no outlines."""
    files = pl.read_parquet(HERE / "files.parquet")
    return files.filter(
        (pl.col("split") == part) & ~pl.col("source").str.starts_with("inat-")
    ).sort("id")


def photo_paths(folder: Path) -> dict[str, Path]:
    return {path.stem: path for path in folder.iterdir()}


def read(path: Path, how: int = cv2.IMREAD_UNCHANGED) -> np.ndarray:
    picture = cv2.imread(str(path), how)
    if picture is None:
        raise OSError(f"cannot read {path}")
    return picture


# ---------------------------------------------------------------- photos whose opacity is known


def to_linear(srgb: np.ndarray) -> np.ndarray:
    x = srgb.astype(np.float32) / 255
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def to_srgb(linear: np.ndarray) -> np.ndarray:
    x = np.clip(linear, 0, 1)
    return 255 * np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def blocks(picture: np.ndarray) -> np.ndarray:
    """The mean of each square of SHRINK by SHRINK pixels."""
    h, w = (side // SHRINK for side in picture.shape[:2])
    cut = picture[: h * SHRINK, : w * SHRINK]
    return cut.reshape(h, SHRINK, w, SHRINK, *picture.shape[2:]).mean((1, 3))


def shrunk(photo: np.ndarray, label: np.ndarray) -> dict[str, np.ndarray]:
    """A small photo and the truth about it: the opacity of the birds, for the outline as drawn
    (index 0), one pixel further in (1) and one pixel further out (2); and their colour, from the
    pixels inside the second, which are bird even if the outline is a pixel off. The colour is -1
    where there are none."""
    light = to_linear(photo)
    drawn = ((label > 0) & (label < BOX_ONLY)).astype(np.uint8)
    square = np.ones((3, 3), np.uint8)
    shapes = (drawn, cv2.erode(drawn, square, borderValue=1), cv2.dilate(drawn, square))
    opacity = np.stack([blocks(shape.astype(np.float32)) for shape in shapes])
    share = opacity[1][..., None]
    colour = to_srgb(blocks(light * shapes[1][..., None]) / np.maximum(share, 1e-6))
    h, w = opacity[0].shape
    numbers = label[SHRINK // 2 :: SHRINK, SHRINK // 2 :: SHRINK][:h, :w]
    return dict(
        photo=np.round(to_srgb(blocks(light))).astype(np.uint8),
        opacity=opacity.astype(np.float32),
        colour=np.where(share > 0, colour, -1).astype(np.float32),
        label=numbers,
    )


def make_small(data: Path, part: str):
    files = listed(part).filter(
        pl.col("source").is_in(FINE) & (pl.col("largest") >= FINE_LEAST)
    )
    photos = photo_paths(data / part / "photos")
    empty = listed(part).filter(pl.col("birds") == 0)["id"].to_list()

    def keep(folder: Path, name: str, truth: dict[str, np.ndarray]):
        for kind in ("photos", "truth"):
            (folder / kind).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(folder / "photos" / f"{name}.png"), truth.pop("photo"))
        np.savez_compressed(folder / "truth" / f"{name}.npz", **truth)

    for name in files["id"]:
        photo = read(photos[name], cv2.IMREAD_COLOR)
        label = read(data / part / "labels" / f"{name}.png")
        behind = photos[random.Random(name).choice(empty)]
        keep(data / "small" / part, name, shrunk(photo, label))
        for width in SOFT:
            made = soft_edged(photo, label, read(behind, cv2.IMREAD_COLOR), width)
            keep(data / f"soft-{width}" / part, name, made)
    print(f"{len(files)} photos shrunk, and with soft edges")


def soft_edged(
    photo: np.ndarray, label: np.ndarray, behind: np.ndarray, width: int
) -> dict[str, np.ndarray]:
    """The birds of a photo before another photo, with an edge that is `width` pixels wide. The edge
    lies inside the outline, so that the photo itself is the true colour of all that is mixed."""
    drawn = ((label > 0) & (label < BOX_ONLY)).astype(np.uint8)
    left, top, right, bottom = box_of(drawn)
    room = max(right - left, bottom - top) // 8
    window = np.s_[
        max(top - room, 0) : bottom + room, max(left - room, 0) : right + room
    ]
    photo, drawn = photo[window], drawn[window]
    less = math.ceil(max(photo.shape) / SOFT_MOST)
    photo, drawn = (
        cv2.resize(p, None, fx=1 / less, fy=1 / less, interpolation=cv2.INTER_AREA)
        for p in (photo, drawn)
    )
    # The outline can be a pixel or two off.
    depth = cv2.distanceTransform(drawn, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) - 3
    x = np.clip(depth / width, 0, 1)
    opacity = np.round(x * x * (3 - 2 * x) * 255) / 255
    h, w = opacity.shape
    scale = max(h / behind.shape[0], w / behind.shape[1])
    size = [
        max(math.ceil(side * scale), least) for side, least in zip(behind.shape, (h, w))
    ]
    behind = cv2.resize(behind, size[::-1], interpolation=cv2.INTER_AREA)[:h, :w]
    share = opacity[..., None]
    light = to_linear(photo) * share + to_linear(behind) * (1 - share)
    return dict(
        photo=np.round(to_srgb(light)).astype(np.uint8),
        opacity=opacity[None].astype(np.float32),
        colour=np.where(share > 0, photo.astype(np.float32), -1),
    )


def opacity_model(opacity: np.ndarray, path: Path):
    """A model file that returns this opacity whatever it sees."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    h, w = opacity.shape
    wanted = opacity.astype(np.float32)[None, None]
    kind = TensorProto.FLOAT
    graph = helper.make_graph(
        [
            helper.make_node("ReduceMean", ["image"], ["mean"], keepdims=1),
            helper.make_node("Mul", ["mean", "zero"], ["nothing"]),
            helper.make_node("Add", ["nothing", "wanted"], ["opacity"]),
        ],
        "known opacity",
        [helper.make_tensor_value_info("image", kind, [1, 3, h, w])],
        [helper.make_tensor_value_info("opacity", kind, [1, 1, h, w])],
        [
            numpy_helper.from_array(np.zeros((1, 1, 1, 1), np.float32), "zero"),
            numpy_helper.from_array(wanted, "wanted"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.save(model, path)


# ---------------------------------------------------------------- running beaker


def results_of(command: list, env: dict[str, str]) -> Iterator[dict]:
    """The JSON objects that beaker prints, those of a beaker before docs/guide/json.md in the form of now."""
    count = 0
    with subprocess.Popen(
        list(map(str, command)), stdout=subprocess.PIPE, env=env, text=True
    ) as beaker:
        for line in beaker.stdout:
            count += 1
            found = json.loads(line)
            if "share" in found:
                found["birds"] = [{}] * found.get("birds", 0)
                if "cutout" in found:
                    place = Path(found["folder"])
                    found["cutout"] = dict(
                        file=place / found["cutout"], bounds=found["bounds"]
                    )
                    if "mask" in found:
                        found["cutout"]["mask"] = place / found["mask"]
            yield found
    if not count:
        raise SystemExit("beaker gave no result; see its message above")


def cut_out(
    photos: list[Path], folder: Path, args: argparse.Namespace, options: list
) -> None:
    """Runs `beaker cutout` on the photos that have no result yet, and keeps masks and findings."""
    masks, listing = folder / "masks", folder / "cutouts.jsonl"
    masks.mkdir(parents=True, exist_ok=True)
    done = {row["id"] for row in jsonl(listing)}
    todo = [photo for photo in photos if photo.stem not in done]
    # Sizes are mixed, so that all processes end at about the same time.
    random.Random(0).shuffle(todo)
    lock = threading.Lock()

    def work(turn: int):
        mine, made = todo[turn :: args.jobs], folder / f"made-{turn}"
        if not mine:
            return
        command = [args.beaker, "cutout", "--json", "--mask", "--background", "white"]
        command += ["--permissive", "--device", args.device, "--threads", args.threads]
        command += ["-o", made, *options, *mine]
        for found in results_of(command, args.env):
            name = Path(found["photo"]).stem
            row = dict(id=name) | {k: v for k, v in found.items() if k in KEPT}
            if "birds" in found:
                row["birds"] = len(found["birds"])
            if cutout := found.get("cutout"):
                row["bounds"] = cutout["bounds"]
                Path(cutout["mask"]).replace(masks / f"{name}.png")
                Path(cutout["file"]).unlink()
            with lock, listing.open("a") as file:
                print(json.dumps(row), file=file)
        shutil.rmtree(made, ignore_errors=True)

    threads = [threading.Thread(target=work, args=(k,)) for k in range(args.jobs)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    done = {row["id"]: "error" in row for row in jsonl(listing)}
    print(f"{folder}: {len(done)} photos cut out, {sum(done.values())} of them failed")
    if missing := [photo.stem for photo in photos if photo.stem not in done]:
        raise SystemExit(f"no result for {len(missing)} photos; run it again")


KEPT = ("error", "width", "height", "peak")


def jsonl(path: Path) -> list[dict]:
    return (
        [json.loads(line) for line in path.read_text().splitlines()]
        if path.exists()
        else []
    )


def find_boxes(photos: list[Path], listing: Path, args: argparse.Namespace):
    """The boxes that `beaker detect` gives. `beaker cutout` uses the same."""
    listing.parent.mkdir(parents=True, exist_ok=True)
    done = {row["id"] for row in jsonl(listing)}
    todo = [photo for photo in photos if photo.stem not in done]
    if not todo:
        return
    command = [args.beaker, "detect", "--json", "--permissive", "--device", args.device]
    command += ["--threads", args.threads, *todo]
    with listing.open("a") as file:
        for found in results_of(command, args.env):
            boxes = [
                [bird["bbox"][side] for side in ("x1", "y1", "x2", "y2")]
                + [bird["confidence"]]
                for bird in found.get("birds", [])
            ]
            row = dict(id=Path(found["photo"]).stem, boxes=boxes)
            print(json.dumps(row), file=file)


def run(data: Path, args: argparse.Namespace):
    folder = data / "runs" / args.variant / args.part
    names = listed(args.part)["id"].to_list()
    if args.only:
        names = random.Random(1).sample(names, args.only)
    photos = photo_paths(data / args.part / "photos")
    folder.mkdir(parents=True, exist_ok=True)
    note(folder, args)
    cut_out([photos[name] for name in names], folder, args, args.options)
    # Boxes do not depend on the rules that are tested here, but on those of the detector.
    shared = data / "runs" / "boxes" / f"{args.part}.jsonl"
    boxes = folder / "boxes.jsonl" if args.own_boxes else shared
    find_boxes([photos[name] for name in names], boxes, args)
    small = data / "small" / args.part / "photos"
    if small.exists() and not args.only:
        cut_out(sorted(small.iterdir()), folder / "small", args, args.options)


def note(folder: Path, args: argparse.Namespace):
    """How the results came about."""
    version = subprocess.run(
        [args.beaker, "--version"], capture_output=True, text=True, check=True
    )
    about = dict(
        time=datetime.now(UTC).isoformat(timespec="seconds"),
        beaker=version.stdout.strip(),
        sha256=hashlib.sha256(Path(args.beaker).read_bytes()).hexdigest(),
        commit=args.commit or commit(),
        set=args.set,
        options=args.options,
        device=args.device,
        jobs=args.jobs,
    )
    with (folder / "runs.jsonl").open("a") as file:
        print(json.dumps(about), file=file)


def commit() -> str:
    found = subprocess.run(
        ["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
    )
    return found.stdout.strip()


def colours(data: Path, args: argparse.Namespace):
    """Gives beaker the true opacity of each photo whose colours are known, and compares those that it
    finds."""
    folder = data / "runs" / args.variant / args.part
    made = folder / "made-colours"
    made.mkdir(parents=True, exist_ok=True)
    note(folder, args)
    rows = []
    for photo, width in (
        (photo, width)
        for width in (0, *SOFT)
        for photo in sorted(
            (
                data / (f"soft-{width}" if width else "small") / args.part / "photos"
            ).iterdir()
        )
    ):
        truth = np.load(photo.parents[1] / "truth" / f"{photo.stem}.npz")
        if truth["opacity"][0].max() < 0.5:
            continue  # A bird thinner than the soft edge: beaker rightly saves nothing.
        model = made / "opacity.onnx"
        opacity_model(truth["opacity"][0], model)
        command = [args.beaker, "cutout", "--json", "--any-subject", "--device", "cpu"]
        command += ["--model-path", model, "--threads", args.threads, "-o", made]
        command += [*args.options, photo]
        found = next(iter(results_of(command, args.env)))
        if "cutout" not in found:
            sys.exit(f"{photo.stem}: {found}")
        result = read(Path(found["cutout"]["file"]))
        rows.append(dict(id=photo.stem, width=width) | colour_error(result, truth))
        Path(found["cutout"]["file"]).unlink()
    shutil.rmtree(made)
    pl.DataFrame(rows).write_parquet(folder / "colours.parquet")
    print(f"{len(rows)} photos coloured with their true opacity")


def times(data: Path, args: argparse.Namespace):
    """Seconds per photo by the number of detected birds. Beaker reads and saves photos while the model
    runs, so the time between two results says nothing; that from the first to the last does."""
    folder = data / "runs" / args.variant / args.part
    made = folder / "made-times"
    folder.mkdir(parents=True, exist_ok=True)
    note(folder, args)
    photos = photo_paths(data / args.part / "photos")
    found = {
        row["id"]: len(row["boxes"])
        for row in jsonl(data / "runs" / "boxes" / f"{args.part}.jsonl")
    }
    rows = []
    for few, least, most in (("1", 1, 1), ("2 to 4", 2, 4), ("5 or more", 5, 999)):
        names = sorted(name for name, n in found.items() if least <= n <= most)
        names = random.Random(1).sample(names, min(args.only or 100, len(names)))
        command = [args.beaker, "cutout", "--json", "--device", args.device]
        command += ["--threads", args.threads, "-o", made, *args.options]
        command += [photos[name] for name in names]
        ends = [time.perf_counter() for _ in results_of(command, args.env)]
        rows.append((few, len(ends), (ends[-1] - ends[0]) / (len(ends) - 1)))
        shutil.rmtree(made, ignore_errors=True)
    (folder / "times.json").write_text(json.dumps(rows))
    print(f"{args.variant}: seconds per photo with {rows}")


# ---------------------------------------------------------------- comparing


def edge_error(alpha: np.ndarray, opacity: np.ndarray) -> float:
    """Mean difference in opacity along the outline, two pixels to either side. What lies between the
    truths for an outline one large pixel further in and further out is no error."""
    drawn, low, high = opacity
    mixed = ((drawn > 0) & (drawn < 1)).astype(np.uint8)
    along = cv2.dilate(mixed, np.ones((5, 5), np.uint8)) > 0
    if not along.any():
        return float("nan")
    value = alpha / 255.0
    return float(np.maximum(np.maximum(low - value, value - high), 0)[along].mean())


def colour_error(cutout: np.ndarray, truth) -> dict:
    """Mean difference in RGB times opacity where the bird is mixed with its background."""
    if cutout.shape[2] != 4:
        raise ValueError("a cutout without transparency")
    opacity, colour = truth["opacity"][0], truth["colour"]
    alpha = cutout[..., 3] / 255.0
    if abs(alpha - opacity).max() > 0.01:
        raise ValueError("beaker did not get the true opacity")
    mixed = (opacity > 0.02) & (opacity < 0.98) & (colour[..., 0] >= 0)
    error = np.abs(cutout[..., :3] - colour).mean(-1) * alpha
    return dict(colour=float(error[mixed].mean()), mixed=int(mixed.sum()))


def box_of(shape: np.ndarray) -> tuple[int, int, int, int]:
    """Left, top, right and bottom of what is not zero."""
    left, top, width, height = cv2.boundingRect(shape.astype(np.uint8))
    return left, top, left + width, top + height


def compare(
    label: np.ndarray, alpha: np.ndarray, complete: bool, boxes=(), bounds=None
) -> dict:
    """All that the measures need to know about one photo.

    `lost` and `stray` are shares of the birds' area, `haze` one of the background. `gone` counts the
    birds that matter and are mostly missing, `gone_unseen` those of them that the detector missed.
    """
    if alpha.shape != label.shape:
        raise ValueError(f"mask {alpha.shape}, label {label.shape}")
    seen = alpha >= 127.5
    free = label == 0
    in_boxes = np.zeros(label.shape, bool)
    for x1, y1, x2, y2, *_ in boxes:
        in_boxes[
            max(int(y1), 0) : int(np.ceil(y2)), max(int(x1), 0) : int(np.ceil(x2))
        ] = True

    birds = []
    area = judged = lost = 0
    for number in sorted(set(np.unique(label).tolist()) - {0, BOX_ONLY, OPEN}):
        box = box_of(label == number)
        length = max(box[2] - box[0], box[3] - box[1])
        tiny = length < TINY
        band = max(LEAST_BAND, round(BAND * length))
        room = length // 2 if tiny else band + 1
        window = np.s_[
            max(box[1] - room, 0) : box[3] + room, max(box[0] - room, 0) : box[2] + room
        ]
        shape = (label[window] == number).astype(np.uint8)
        core = shape > 0
        if tiny:
            free[window] = False
        else:
            distance = cv2.distanceTransform(shape, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            inner = distance > band
            beyond = cv2.distanceTransform(
                1 - shape, cv2.DIST_L2, cv2.DIST_MASK_PRECISE
            )
            free[window] &= beyond > band
            judged += int(shape.sum())
            lost += int((inner & ~seen[window]).sum())
            core = inner if inner.any() else core
        area += int(shape.sum())
        birds.append(
            dict(
                box=box,
                length=length,
                missing=float((~seen[window])[core].mean()),
                found=float(in_boxes[window][shape > 0].mean()) >= 0.5,
            )
        )
    largest = max(bird["length"] for bird in birds)
    gone = [b for b in birds if b["missing"] > 0.5 and b["length"] >= MATTERS * largest]
    soft = (alpha >= HAZE[0] * 255) & (alpha < HAZE[1] * 255)
    facts = dict(
        lost=lost / judged if judged else 0.0,
        stray=int((seen & free).sum()) / area if complete else None,
        haze=float(soft[free].mean()) if complete and free.any() else None,
        gone=len(gone),
        gone_unseen=sum(not bird["found"] for bird in gone),
        birds_seen=sum(bird["found"] for bird in birds),
    )
    facts |= trimmed(label, alpha, birds, bounds)
    facts["boxes"] = [
        dict(filled=share_of(seen, box), missing=missing_in(box, birds))
        for box in boxes
    ]
    return facts


def softness(alpha: np.ndarray, boxes: list) -> dict:
    """How wide the soft edge of a mask is, in pixels, and how many pixels of the photo go into one that
    the model sees; both for one detected bird."""
    if len(boxes) != 1 or alpha.max() < 255:
        return dict(soft=None, zoom=None)
    lines, _ = cv2.findContours(
        (alpha >= 128).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
    )
    length = sum(cv2.arcLength(line, True) for line in lines)
    x1, y1, x2, y2 = boxes[0][:4]
    view = min((1 + 2 * MARGIN) * max(x2 - x1, y2 - y1), max(alpha.shape))
    mixed = (alpha > 0.02 * 255) & (alpha < 0.98 * 255)
    return dict(soft=float(mixed.sum() / max(length, 1)), zoom=view / MODEL)


def share_of(seen: np.ndarray, box) -> float:
    x1, y1, x2, y2 = box[:4]
    inside = seen[
        max(int(y1), 0) : int(np.ceil(y2)), max(int(x1), 0) : int(np.ceil(x2))
    ]
    return float(inside.mean()) if inside.size else 0.0


def missing_in(box, birds: list[dict]) -> float | None:
    """How much is missing of the bird that a detected box is about, if there is one."""

    def overlap(a, b) -> float:
        w = min(a[2], b[2]) - max(a[0], b[0])
        h = min(a[3], b[3]) - max(a[1], b[1])
        both = max(w, 0) * max(h, 0)
        areas = ((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
        return both / (sum(areas) - both)

    best = max(birds, key=lambda bird: overlap(box, bird["box"]))
    return best["missing"] if overlap(box, best["box"]) >= 0.3 else None


def trimmed(
    label: np.ndarray, alpha: np.ndarray, birds: list[dict], bounds: dict | None
) -> dict:
    """What `--trim` does to the birds that are in the cutout: the share of their area that it cuts
    off though the cutout shows it, and by which share of their length the bounds are too long. What
    the model missed is no fault of the trimming."""
    there = [bird["box"] for bird in birds if bird["missing"] <= 0.5]
    if not bounds or not there:
        return dict(cut=None, long=None)
    x1, y1 = bounds["x"], bounds["y"]
    x2, y2 = x1 + bounds["width"], y1 + bounds["height"]
    left, top, right, bottom = kept_by_trim((x1, y1, x2, y2), label.shape)
    shown = (label > 0) & (label < BOX_ONLY) & (alpha >= HAZE[0] * 255)
    area = int(shown.sum())
    shown[top:bottom, left:right] = False
    left, top = (min(box[k] for box in there) for k in (0, 1))
    right, bottom = (max(box[k] for box in there) for k in (2, 3))
    longer = max((x2 - x1) - (right - left), (y2 - y1) - (bottom - top))
    return dict(
        cut=int(shown.sum()) / area, long=longer / max(right - left, bottom - top)
    )


def kept_by_trim(box: tuple, shape: tuple[int, int]) -> tuple[int, int, int, int]:
    """What `--trim` keeps round the bounds."""
    x1, y1, x2, y2 = box
    margin = TRIM_MARGIN * max(x2 - x1, y2 - y1)
    return (
        max(int(np.floor(x1 - margin)), 0),
        max(int(np.floor(y1 - margin)), 0),
        min(int(np.ceil(x2 + margin)), shape[1]),
        min(int(np.ceil(y2 + margin)), shape[0]),
    )


def mask_of(folder: Path, row: dict) -> np.ndarray:
    """The opacity beaker gave. Without a bird or a subject it saves nothing: all is missing."""
    path = folder / "masks" / f"{row['id']}.png"
    if path.exists():
        return read(path, cv2.IMREAD_GRAYSCALE)
    return np.zeros((row["height"], row["width"]), np.uint8)


def boxes_of(data: Path, variant: str, part: str) -> dict[str, list]:
    """The boxes that a variant found itself, or else those that all share."""
    own = data / "runs" / variant / part / "boxes.jsonl"
    shared = data / "runs" / "boxes" / f"{part}.jsonl"
    listing = own if own.exists() else shared
    return {row["id"]: row["boxes"] for row in jsonl(listing)}


def measure(data: Path, variant: str, part: str):
    folder = data / "runs" / variant / part
    files = {row["id"]: row for row in listed(part).to_dicts()}
    boxes = boxes_of(data, variant, part)
    rows, odd = [], 0
    for found in jsonl(folder / "cutouts.jsonl"):
        name = found["id"]
        about = files[name]
        row = dict(id=name, error=found.get("error"), detected=found.get("birds"))
        row |= dict(
            shown=found.get("bounds") is not None,
            peak=found.get("peak"),
        )
        odd += found.get("birds") not in (None, len(boxes.get(name, [])))
        if about["birds"] and "error" not in found:
            label = read(data / part / "labels" / f"{name}.png")
            alpha = mask_of(folder, found)
            row |= compare(
                label,
                alpha,
                about["complete"],
                boxes.get(name, []),
                found.get("bounds"),
            )
            row |= softness(alpha, boxes.get(name, []))
        rows.append(row)
    pl.DataFrame(rows, infer_schema_length=None).write_parquet(folder / "facts.parquet")
    print(f"{len(rows)} photos measured; in {odd} the number of boxes differs")

    small, rows = folder / "small", []
    for found in jsonl(small / "cutouts.jsonl"):
        truth = np.load(data / "small" / part / "truth" / f"{found['id']}.npz")
        alpha = mask_of(small, found)
        facts = compare(truth["label"], alpha, files[found["id"]]["complete"])
        facts.pop("boxes")
        rows.append(
            dict(id=found["id"], edge=edge_error(alpha, truth["opacity"])) | facts
        )
    if rows:
        pl.DataFrame(rows, infer_schema_length=None).write_parquet(
            folder / "edges.parquet"
        )


# ---------------------------------------------------------------- summing up


class Groups:
    """Draws whole groups again, the same draws for every number."""

    def __init__(self, groups: np.ndarray, seed: int = 0):
        names, self.index = np.unique(groups, return_inverse=True)
        self.count = len(names)
        even = np.full(self.count, 1 / max(self.count, 1))
        rng = np.random.default_rng(seed)
        drawn = rng.multinomial(self.count, even, DRAWS) if self.count else even[None]
        self.weights = drawn.astype(np.float32)

    def sums(self, values: np.ndarray) -> np.ndarray:
        return np.bincount(self.index, values, self.count)

    def ratio(
        self, over: np.ndarray, under: np.ndarray, level: float = 0.95
    ) -> tuple[float, float, float]:
        """Sum over sum, with its interval."""
        top, bottom = self.sums(over), self.sums(under)
        if not bottom.sum():
            return (float("nan"),) * 3
        drawn = self.weights @ bottom
        drawn = np.divide(
            self.weights @ top, drawn, where=drawn > 0, out=drawn * np.nan
        )
        tail = (1 - level) / 2
        low, high = np.nanquantile(drawn, [tail, 1 - tail])
        return float(top.sum() / bottom.sum()), float(low), float(high)

    def mean(
        self, values: np.ndarray, level: float = 0.95, is_change: bool = False
    ) -> tuple[float, float, float]:
        known = ~np.isnan(values)
        point, low, high = self.ratio(np.where(known, values, 0), known, level)
        # If all photos agree, drawing them again says nothing about the next one.
        if known.any() and len(set(values[known])) == 1 and point in (0, 1):
            n, tail = len(set(self.index[known])), (1 - level) / 2
            rare = float(beta.ppf(1 - tail, 1, n))
            least = -rare if is_change else 0.0
            low, high = (1 - rare, 1.0) if point else (least, rare)
        return point, low, high


def spoiled(facts: pl.DataFrame, limit: float = SPOILED) -> np.ndarray:
    return (
        facts.select(
            (pl.col("lost") > limit)
            | (pl.col("stray").fill_null(0) > limit)
            | (pl.col("gone") > 0)
        )
        .to_series()
        .to_numpy()
    )


SUBGROUPS: dict[str, pl.Expr] = {
    "largest bird under 10%": pl.col("relative") < 0.1,
    "largest bird 10 to 30%": pl.col("relative").is_between(0.1, 0.3, closed="left"),
    "largest bird 30 to 60%": pl.col("relative").is_between(0.3, 0.6, closed="left"),
    "largest bird 60% or more": pl.col("relative") >= 0.6,
    "1 bird": pl.col("birds") == 1,
    "2 birds or more": pl.col("birds") >= 2,
    "5 birds or more": pl.col("birds") >= 5,
    "another bird within the margin": pl.col("neighbour"),
    "something in front": pl.col("occluded"),
    "cut off by the photo": pl.col("cut_off"),
    "hidden (COD10K)": pl.col("source") == "cod10k",
    "among plants": pl.col("branches"),
    "on water": pl.col("water"),
    "in flight": pl.col("flight"),
    "spread wings, long legs": pl.col("solidity") < 0.6,
    "dark": pl.col("light") < 0.2,
    "COCONut": pl.col("source") == "coconut",
    "Open Images": pl.col("source") == "open-images",
    "VOC": pl.col("source").str.starts_with("voc-"),
    "OVIS": pl.col("source") == "ovis",
    "EntitySeg and BIG": pl.col("source").is_in(["entityseg", "big"]),
    "ImageNet-S": pl.col("source") == "imagenet-s",
    "Objects365": pl.col("source") == "objects365",
}


def load(data: Path, parts: list[str], variant: str, table: str) -> pl.DataFrame:
    """The table of a variant beside what is known of its photos, without those that a judge
    rejected. With `--any-subject` nothing was detected: a column without values."""
    frames = []
    for part in parts:
        path = data / "runs" / variant / part / f"{table}.parquet"
        if not path.exists():
            return pl.DataFrame(schema={"id": pl.String})
        frame = pl.read_parquet(path).join(listed(part), on="id", how="inner")
        frame = frame.with_columns(pl.col("^detected$").cast(pl.Int64))
        for name in (part, f"{part}-empty", f"{part}-food"):
            checks = HERE / "checks" / f"{name}.csv"
            if not checks.exists():
                continue
            rejected = pl.read_csv(checks).filter(pl.col("rejected"))["id"]
            frame = frame.filter(~pl.col("id").is_in(rejected.implode()))
        frames.append(frame)
    longest = pl.max_horizontal("width", "height")
    return (
        pl.concat(frames, how="diagonal_relaxed")
        .with_columns(relative=pl.col("largest") / longest)
        .sort("id")
    )


def paired(one: pl.DataFrame, other: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    both = set(one["id"]) & set(other["id"])
    if len(both) < max(len(one), len(other)):
        print(f"\nOnly {len(both)} photos are in both.\n")
    return tuple(
        f.filter(pl.col("id").is_in(list(both))).sort("id") for f in (one, other)
    )


Measure = Callable[[pl.DataFrame], np.ndarray]


def numbers(expression: pl.Expr) -> Measure:
    return lambda facts: (
        facts.select(expression.cast(pl.Float64))
        .to_series()
        .fill_null(np.nan)
        .to_numpy()
    )


BIRDS: dict[str, Measure] = {
    "spoiled": lambda f: spoiled(f).astype(float),
    "spoiled, at 5%": lambda f: spoiled(f, 0.05).astype(float),
    "spoiled, at 20%": lambda f: spoiled(f, 0.20).astype(float),
    "- over 10% of the birds missing": numbers(pl.col("lost") > SPOILED),
    "- over 10% stray": numbers(pl.col("stray") > SPOILED),
    "- a bird mostly missing": numbers(pl.col("gone") > 0),
    "- a bird missing that the detector missed": numbers(pl.col("gone_unseen") > 0),
    "hazy": numbers(pl.col("haze") > HAZY),
    "nothing shown": numbers(~pl.col("shown")),
    "nothing shown of detected birds": numbers(
        pl.when(pl.col("detected") > 0).then(~pl.col("shown"))
    ),
}
BIRDS_BRIEF = {
    "- over 10% of the birds missing": "over 10% missing",
    "- over 10% stray": "over 10% stray",
    "- a bird mostly missing": "a bird missing",
    "hazy": "hazy",
}
# Judged where the cutout is good.
TRIM: dict[str, Measure] = {
    "trimmed picture cuts a bird": numbers(pl.col("cut") > CUT),
    "bounds over a fifth too long": numbers(
        pl.when(pl.col("complete")).then(pl.col("long") > TOO_LONG)
    ),
    "either": numbers((pl.col("cut") > CUT) | (pl.col("long") > TOO_LONG)),
}
NO_BIRDS: dict[str, Measure] = {
    "a bird detected": numbers(pl.col("detected") > 0),
    "something shown": numbers(pl.col("shown")),
    "nothing shown of what was detected": numbers(
        pl.when(pl.col("detected") > 0).then(~pl.col("shown"))
    ),
}


def percent(
    found: tuple[float, float, float], unit: str = "%", sign: bool = False
) -> str:
    form = "+.1f" if sign else ".1f"
    point, low, high = (100 * value for value in found)
    return f"{point:{form}}{unit} ({low:{form}} to {high:{form}})"


def plain(found: tuple[float, float, float], digits: int = 4) -> str:
    return "{} ({} to {})".format(*(f"{value:.{digits}f}" for value in found))


def table(head: list[str], rows: list[list[str]]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines)


def shares(facts: pl.DataFrame, measures: dict[str, Measure]) -> str:
    draw, rows = Groups(facts["group"].to_numpy()), []
    for name, of in measures.items():
        values = of(facts)
        known = int((~np.isnan(values)).sum())
        if known:
            count = int(np.nansum(values))
            rows.append([name, f"{count} of {known}", percent(draw.mean(values))])
    return table(["", "photos", "share, 95% interval"], rows)


def differences(
    one: pl.DataFrame, other: pl.DataFrame, measures: dict[str, Measure]
) -> str:
    """OTHER minus ONE: above 0, the other has more of it."""
    draw, rows = Groups(one["group"].to_numpy()), []
    for name, of in measures.items():
        a, b = of(one), of(other)
        if np.isnan(a).all() or np.isnan(b).all():
            continue
        only = [int((x > y).sum()) for x, y in ((a, b), (b, a))]
        rows.append(
            [
                name,
                *only,
                percent(draw.mean(b - a, is_change=True), " points", sign=True),
            ]
        )
    return table(["", "only first", "only other", "difference, 95% interval"], rows)


def refusals(one: pl.DataFrame, other: pl.DataFrame) -> tuple[int, int, str]:
    """Photos of detected birds of which ONE shows nothing, though what OTHER shows is not spoiled."""
    seen = (one["detected"] > 0).fill_null(False).to_numpy()
    lost = (seen & ~one["shown"].to_numpy() & ~spoiled(other)).astype(float)
    draw = Groups(one["group"].to_numpy())
    return (
        int(lost.sum()),
        int(seen.sum()),
        percent(draw.mean(np.where(seen, lost, np.nan))),
    )


def by_subgroup(one: pl.DataFrame, other: pl.DataFrame | None) -> str:
    rows, bad = [], spoiled(one).astype(float)
    worse = spoiled(other).astype(float) if other is not None else None
    for name, expression in SUBGROUPS.items():
        inside = one.select(expression.fill_null(False)).to_series().to_numpy()
        if not inside.any():
            continue
        draw = Groups(one["group"].to_numpy()[inside])
        row = [name, int(inside.sum()), percent(draw.mean(bad[inside]))]
        if worse is not None:
            change = (worse - bad)[inside]
            wide = draw.mean(change, 0.99, is_change=True)
            mark = " *" if inside.sum() >= 100 and not wide[1] <= 0 <= wide[2] else ""
            row.append(percent(wide, " points", sign=True) + mark)
        rows.append(row)
    head = ["photos with", "n", "spoiled, 95% interval"]
    return table(head + ["difference, 99% interval"] * (other is not None), rows)


def on_edges(data: Path, parts: list[str], first: str, other: str | None) -> str:
    """Edges and colours of the photos where they are known."""
    lines = []
    for kind, column, digits, width in (
        ("edges", "edge", 4, None),
        *(("colours", "colour", 2, width) for width in (0, *SOFT)),
    ):
        frames = [load(data, parts, v, kind) for v in (first, other) if v]
        if width is not None:
            frames = [
                f.filter(pl.col("width") == width)
                if "width" in f.columns
                else f.clear()
                for f in frames
            ]
        if any(frame.is_empty() for frame in frames):
            continue
        if other:
            frames = list(paired(*frames))
        if kind == "edges":
            # An edge can be judged where there is a bird.
            good = np.logical_and.reduce([~spoiled(frame) for frame in frames])
            frames = [frame.filter(pl.Series(good)) for frame in frames]
        values = [frame[column].to_numpy() for frame in frames]
        draw = Groups(frames[0]["group"].to_numpy())
        where = f", edge of {width} pixels" if width else ", shrunk"
        text = f"{kind[:-1]} error{where}, {len(values[0])} photos: {first} {plain(draw.mean(values[0]), digits)}"
        if other:
            higher = draw.mean((values[1] > values[0]).astype(float))
            text += (
                f"; {other} {plain(draw.mean(values[1]), digits)}; "
                f"ratio {plain(draw.ratio(values[1], values[0]), 3)}; "
                f"{other} higher in {percent(higher)} of the photos"
            )
        lines.append(text)
    return "\n\n".join(lines)


def seconds(data: Path, parts: list[str], variant: str) -> str:
    path = data / "runs" / variant / parts[0] / "times.json"
    if not path.exists():
        return ""
    rows = [[few, n, f"{each:.2f}"] for few, n, each in json.loads(path.read_text())]
    return table(["detected", "photos", "seconds per photo"], rows)


def warnings(facts: pl.DataFrame) -> str:
    """The candidate that warns of a detected box with little opacity in it: what each limit finds.
    A bird counts as missing if the cutout lacks most of it; a photo is good if it is not spoiled."""
    good = facts.filter(pl.Series(~spoiled(facts)) & (pl.col("detected") > 0))
    boxes = facts.explode("boxes", empty_as_null=True).unnest("boxes")
    missing = boxes.filter(pl.col("missing") > 0.5)
    rows = []
    for limit in (0.02, 0.05, 0.1, 0.15, 0.2, 0.3):
        alarm = good.select(
            pl.col("boxes").list.eval(pl.element().struct["filled"] < limit).list.any()
        ).to_series()
        found = (missing["filled"] < limit).to_numpy().astype(float)
        rows.append(
            [
                f"{limit:.0%}",
                f"{int(found.sum())} of {len(found)}",
                percent(Groups(missing["group"].to_numpy()).mean(found)),
                percent(Groups(good["group"].to_numpy()).mean(alarm.to_numpy() * 1.0)),
            ]
        )
    head = ["warn below", "missing birds found", "share", "good photos with a warning"]
    return table(head, rows)


def widths(facts: pl.DataFrame) -> str:
    """How wide the edges of the masks are."""
    if "zoom" not in facts.columns:
        return ""
    rows = []
    for low, high in ((0, 0.5), (0.5, 1), (1, 2), (2, 3), (3, 99)):
        some = facts.filter(pl.col("zoom").is_between(low, high, closed="left"))["soft"]
        if len(some):
            low_, middle, high_ = (some.quantile(q) for q in (0.1, 0.5, 0.9))
            rows.append(
                [
                    f"{low} to {high}",
                    len(some),
                    f"{middle:.1f} ({low_:.1f} to {high_:.1f})",
                ]
            )
    return table(
        ["pixels for one of the model's", "photos", "width of the edge, 10% to 90%"],
        rows,
    )


def with_birds(facts: pl.DataFrame) -> pl.DataFrame:
    return facts.filter((pl.col("birds") > 0) & pl.col("lost").is_not_null())


def overview(
    data: Path, parts: list[str], base: pl.DataFrame, others: list[str]
) -> str:
    """A line for each variant: OTHER minus the first, in points, with 95% intervals."""
    rows = []
    for name in others:
        other = load(data, parts, name, "facts")
        if other.is_empty():
            continue
        one, two = (with_birds(frame) for frame in paired(base, other))
        draw, row = Groups(one["group"].to_numpy()), [name]
        for measure in ("spoiled", *BIRDS_BRIEF):
            change = BIRDS[measure](two) - BIRDS[measure](one)
            row.append(percent(draw.mean(change, is_change=True), "", sign=True))
        rows.append(row)
    return (
        table(["against the first", "spoiled", *BIRDS_BRIEF.values()], rows)
        if rows
        else ""
    )


def report(data: Path, args: argparse.Namespace):
    parts = args.part.split("+")
    if unknown := set(parts) - set(PARTS):
        sys.exit(f"no such part: {', '.join(unknown)}")
    sealed = [part for part in parts if part in SEALED]
    if sealed and not args.open:
        sys.exit(
            f"{' and '.join(sealed)} is sealed. To open it for good, give --open QUESTION."
        )
    unchecked = [p for p in parts if not (HERE / "checks" / f"{p}.csv").exists()]
    if waiting := set(sealed) & set(unchecked):
        sys.exit(f"Judges first: {', '.join(waiting)} has no table in checks/.")
    base = load(data, parts, args.variant, "facts")
    if base.is_empty():
        sys.exit("nothing measured yet")
    birds, none = with_birds(base), base.filter(pl.col("birds") == 0)
    show = [f"# {args.part}: {args.variant}"]
    show.append(
        f"{len(birds)} photos with birds in {birds['group'].n_unique()} groups; {len(none)} "
        f"without; {base['error'].count()} failed."
    )
    if unchecked:
        show.append(f"No judge has checked the outlines of {', '.join(unchecked)}.")
    fine = birds.filter(pl.Series(~spoiled(birds)))
    show += [shares(birds, BIRDS), shares(fine, TRIM)]
    if len(none):
        show.append(shares(none, NO_BIRDS))
    show += [by_subgroup(birds, None), warnings(birds), widths(birds)]
    show += [
        on_edges(data, parts, args.variant, None),
        seconds(data, parts, args.variant),
    ]
    if args.others:
        show.append(overview(data, parts, base, args.others))
    for name in [] if args.brief else args.others:
        other = load(data, parts, name, "facts")
        show.append(f"# {name} against {args.variant}")
        if not other.is_empty():
            one, two = paired(base, other)
            one, two = with_birds(one), with_birds(two)
            show.append(differences(one, two, BIRDS))
            for group in ("2 birds or more", "another bird within the margin"):
                inside = SUBGROUPS[group].fill_null(False)
                show.append(f"With {group}:")
                only = dict(spoiled=BIRDS["spoiled"])
                show.append(differences(one.filter(inside), two.filter(inside), only))
            good = pl.Series(~spoiled(one) & ~spoiled(two))
            show.append(differences(one.filter(good), two.filter(good), TRIM))
            for a, b, here, there in (
                (one, two, args.variant, name),
                (two, one, name, args.variant),
            ):
                count, among, share = refusals(a, b)
                show.append(
                    f"{here} shows nothing of detected birds, though {there} is not spoiled: "
                    f"{count} of {among}, {share}"
                )
            empty = [f.filter(pl.col("birds") == 0) for f in paired(base, other)]
            if len(empty[0]):
                show.append(differences(*empty, NO_BIRDS))
            show.append(by_subgroup(one, two))
        show += [on_edges(data, parts, args.variant, name), seconds(data, parts, name)]
    if sealed:
        # Noted first: a reader may stop the output half-way.
        share = percent(Groups(birds["group"].to_numpy()).mean(BIRDS["spoiled"](birds)))
        line = [
            args.part,
            datetime.now(UTC).date().isoformat(),
            commit(),
            args.open,
            f"{args.variant}: {share} spoiled of {len(birds)}"
            + (f"; compared with {', '.join(args.others)}" if args.others else ""),
        ]
        with (HERE / "OPENED.md").open("a") as file:
            print("| " + " | ".join(line) + " |", file=file)
    print("\n\n".join(part for part in show if part))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--data", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("small").add_argument("part", choices=PARTS)
    for name in ("run", "colours", "times"):
        command = commands.add_parser(name)
        command.add_argument("variant")
        command.add_argument("part", choices=PARTS)
        command.add_argument("--beaker", type=Path, required=True)
        command.add_argument("--device", default="cpu")
        command.add_argument("--threads", type=int, default=4)
        command.add_argument("--jobs", type=int, default=1, help="programs at once")
        command.add_argument("--only", type=int, help="this many photos, by chance")
        command.add_argument("--set", default="", help="for a build of variants.patch")
        command.add_argument("--commit", help="where there is no git")
        command.add_argument(
            "--own-boxes",
            action="store_true",
            help="for a program with other rules of the detector: keep its boxes apart",
        )
    command = commands.add_parser("measure")
    command.add_argument("variant")
    command.add_argument("part", choices=PARTS)
    command = commands.add_parser("report")
    command.add_argument("part")
    command.add_argument("variant")
    command.add_argument("others", nargs="*")
    command.add_argument("--open", metavar="QUESTION")
    command.add_argument("--brief", action="store_true", help="a line for each OTHER")
    # What follows -- is for beaker.
    words = sys.argv[1:]
    end = words.index("--") if "--" in words else len(words)
    args = parser.parse_args(words[:end])
    args.options = words[end + 1 :]
    cv2.setNumThreads(2)

    if hasattr(args, "variant") and not re.fullmatch(r"[a-z0-9-]+", args.variant):
        sys.exit("use lower-case letters, digits and dashes for the name of a variant")
    if hasattr(args, "beaker"):
        args.beaker = args.beaker.resolve()
        args.env = dict(os.environ, BEAKER_TRY=args.set)
    match args.command:
        case "small":
            make_small(args.data, args.part)
        case "run":
            run(args.data, args)
        case "colours":
            colours(args.data, args)
        case "times":
            times(args.data, args)
        case "measure":
            measure(args.data, args.variant, args.part)
        case "report":
            report(args.data, args)


if __name__ == "__main__":
    main()
