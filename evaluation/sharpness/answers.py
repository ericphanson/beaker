"""Beaker's answers about the photos of one part, kept in FOLDER/runs/<variant>/<part>.

score.py calls this. Each file has one JSON object per line, with the photo's name in `photo`:

    detect.jsonl   beaker detect --json, on the photos of birds
    whole.jsonl    beaker quality --json, on whole photos
    crops.jsonl    beaker quality --json, on the head and on the bird, cut out by detect's boxes
    squares.jsonl  beaker quality --json, on squares of dpdd and realblur
    worse.jsonl    beaker detect --json, on photos made worse on purpose
    cull.jsonl     beaker cull --json, on the pairs of a series, given the same time of day
    simple.jsonl   other measures of the same boxes and photos, calculated here

A variant is either a program, or a change of the measure such as "box=inner60,NOISY=0.06". The change
is calculated by docs/blur-score/regions.py from the boxes that the program found, which takes minutes
instead of hours. It serves to choose; the final numbers come from a program.
"""

import json
import struct
import subprocess
import sys
import tempfile
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import polars as pl

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "docs/blur-score"))
import regions  # noqa: E402

cv2.setNumThreads(1)
BIRDS = ("commons", "inat")
WHOLE = ("bid", "spaq", "vizwiz")
SQUARES = ("dpdd", "realblur")
SQUARE = 256
THREADS = 4
SIGMAS = np.arange(0, 8.01, 0.25)
STEPS = ("detect", "cull", "whole", "crops", "squares", "worse", "simple")
WORSE = (
    "noise 4",
    "noise 10",
    "quality 75",
    "quality 50",
    "quality 30",
    "half size",
)


# Files ----------------------------------------------------------------------------------------------


def photos(folder: Path, part: str, sources) -> pl.DataFrame:
    """The listed photos that are on the disk, and how many are not."""
    files = pl.read_parquet(HERE / "files.parquet").filter(
        pl.col("split") == part, pl.col("source").is_in(sources)
    )
    here = pl.Series([(folder / path).exists() for path in files["path"]], dtype=bool)
    if not here.all():
        missing = files.filter(~here).group_by("source").len().sort("source")
        print("not downloaded:", dict(missing.rows()), file=sys.stderr)
    return files.filter(here)


def read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()] if path.exists() else []


def read_photo(path: Path) -> np.ndarray:
    pixels = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if pixels is None:
        raise ValueError(f"cannot read {path.name}")
    return pixels


def grey(pixels: np.ndarray) -> np.ndarray:
    return regions.grey(pixels[..., ::-1])


# The program ----------------------------------------------------------------------------------------


def ask(beaker: Path, command: str, files: dict[str, Path], to: Path):
    """Adds the program's answers about `files`, which are named by the keys, to the file `to`."""
    names = {str(path): name for name, path in files.items()}
    paths = list(names)
    for i in range(0, len(paths), 100):
        with to.with_name("log.txt").open("a") as log:
            answer = subprocess.run(
                ["nice", "-n", "15", beaker, "--threads", str(THREADS)]
                + [*command.split(), "--json", "--permissive", *paths[i : i + 100]],
                stdout=subprocess.PIPE,
                stderr=log,
                text=True,
            )
        lines = answer.stdout.splitlines()
        if len(lines) < len(paths[i : i + 100]):
            raise SystemExit(f"{beaker} did not answer about every photo: {log.name}")
        with to.open("a") as out:
            for line in lines:
                row = json.loads(line)
                row["photo"] = names[row["photo"]]
                row.pop("folder", None)
                out.write(json.dumps(row) + "\n")


def todo(names, to: Path) -> list[str]:
    done = {row["photo"] for row in read_lines(to)}
    return [name for name in names if name not in done]


def ask_about_made(beaker: Path, command: str, names: list[str], make, to: Path):
    """The same for pictures that `make(name)` yields as (name, ending, bytes). They are deleted."""
    for i in range(0, len(names), 40):
        with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(3) as pool:
            files = {}
            for made in pool.map(lambda name: list(make(name)), names[i : i + 40]):
                for name, ending, data in made:
                    path = Path(folder) / f"{len(files):05}.{ending}"
                    path.write_bytes(data)
                    files[name] = path
            ask(beaker, command, files, to)


TIME = b"2026:05:01 06:00:00\0"
# Exif with that time alone: a directory that names a second one, which has the time
EXIF = (
    b"Exif\0\0II*\0"
    + struct.pack("<IHHHIII", 8, 1, 0x8769, 4, 1, 26, 0)
    + struct.pack("<HHHIII", 1, 0x9003, 2, len(TIME), 44, 0)
    + TIME
)


def with_time(photo: bytes) -> bytes:
    """The JPEG or PNG with the time of day that `cull` needs to see a series"""
    if photo[:2] == b"\xff\xd8":
        segment = struct.pack(">H", len(EXIF) + 2) + EXIF
        return photo[:2] + b"\xff\xe1" + segment + photo[2:]
    if photo[1:4] != b"PNG":
        raise ValueError("neither a JPEG nor a PNG")
    chunk = b"eXIf" + EXIF[6:]
    size, check = (
        struct.pack(">I", len(chunk) - 4),
        struct.pack(">I", zlib.crc32(chunk)),
    )
    header = 8 + 25  # the signature and the first chunk
    return photo[:header] + size + chunk + check + photo[header:]


def ask_cull(beaker: Path, folder: Path, part: str, to: Path):
    """Which photo of each pair `cull` keeps. A row has the pair, and for each photo its rank and whether it
    is kept."""
    pairs = (
        photos(folder, part, BIRDS)
        .filter(pl.col("pair").is_not_null())
        .group_by("pair")
        .agg(pl.col("path").sort())
        .filter(pl.col("path").list.len() == 2)
        .sort("pair")
    )
    done = {row["pair"] for row in read_lines(to)}
    left = [row for row in pairs.iter_rows() if row[0] not in done]
    for i in range(0, len(left), 40):
        with tempfile.TemporaryDirectory() as temporary:
            names, wanted = {}, []
            for n, (pair, paths) in enumerate(left[i : i + 40]):
                place = Path(temporary) / f"{n:02}"
                place.mkdir()
                for path in paths:
                    copy = place / Path(path).name
                    copy.write_bytes(with_time((folder / path).read_bytes()))
                    names[str(copy)] = pair, path
                    wanted.append(copy)
            rows = {pair: {"pair": pair, "photos": {}} for pair, _ in names.values()}
            with to.with_name("log.txt").open("a") as log:
                answer = subprocess.run(
                    ["nice", "-n", "15", beaker, "--threads", str(THREADS), "cull"]
                    + ["--json", "--permissive", *wanted],
                    stdout=subprocess.PIPE,
                    stderr=log,
                    text=True,
                )
            for line in answer.stdout.splitlines():
                row = json.loads(line)
                pair, path = names[row["photo"]]
                place = row.get("cull", row)  # as it was before docs/json.md
                rows[pair]["photos"][path] = {
                    key: place.get(key) for key in ("rank", "of", "keep")
                }
            for row in rows.values():
                if [p["of"] for p in row["photos"].values()] != [2, 2]:
                    raise SystemExit(f"cull saw no series in {row['pair']}: {log.name}")
            with to.open("a") as out:
                out.writelines(json.dumps(row) + "\n" for row in rows.values())


def png(pixels: np.ndarray) -> bytes:
    return cv2.imencode(".png", pixels, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes()


# Birds and boxes ------------------------------------------------------------------------------------


def corners(box: dict) -> np.ndarray:
    return np.array([box[k] for k in ("x1", "y1", "x2", "y2")], float)


def area(bird: dict) -> float:
    x1, y1, x2, y2 = corners(bird["bbox"])
    return (x2 - x1) * (y2 - y1)


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Shared area over joint area."""
    sides = np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])
    shared = np.prod(np.clip(sides, 0, None))
    return shared / (np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - shared)


def main_bird(row: dict, like: np.ndarray | None = None) -> dict | None:
    """The largest bird, or the one in the same place as the box `like`."""
    birds = row.get("birds") or []
    if like is None:
        return max(birds, key=area, default=None)
    best = max(birds, key=lambda b: overlap(corners(b["bbox"]), like), default=None)
    return best if best and overlap(corners(best["bbox"]), like) > 0.5 else None


def pixels_of(box: np.ndarray, width: int, height: int) -> tuple[int, int, int, int]:
    """x, y, width, height of the pixels that beaker takes for a box."""
    x1, y1 = np.clip(np.floor(box[:2]), 0, (width, height)).astype(int)
    x2, y2 = np.clip(np.ceil(box[2:]), 0, (width, height)).astype(int)
    return int(x1), int(y1), int(x2 - x1), int(y2 - y1)


def resized(box: np.ndarray, times: float) -> np.ndarray:
    middle, half = (box[:2] + box[2:]) / 2, (box[2:] - box[:2]) / 2 * times
    return np.concatenate([middle - half, middle + half])


# Changes of the measure -----------------------------------------------------------------------------


# What beaker measures of a head: "middle", or something else that was tried. The verdict on "middle"
# goes by its own size, that on the others by the size of the head. Without a head, only "middle" gives
# no verdict: that is how beaker is now.
UNCHANGED = "box=head,SHARP=0.09/1.26,BLURRED=0.18/1.76,WIDER=0"  # beaker 0.6.1
BOXES = ("middle", "head", "inner60", "eye", "eye3", "bird")


def parse(variant: str) -> dict | None:
    """ "box=eye,NOISY=0.06" as a dictionary; None if it is the name of a program."""
    if "=" not in variant:
        return None
    change = dict(entry.split("=", 1) for entry in variant.split(","))
    for key, value in change.items():
        if key == "box" and value in BOXES:
            continue
        if not (key.isupper() and hasattr(regions, key)):
            raise SystemExit(f"{variant}: regions.py has no {key}, or no {value}")
        old = getattr(regions, key)
        numbers = [float(n) for n in value.split("/")]
        if isinstance(old, tuple):
            if len(numbers) != len(old):
                raise SystemExit(f"{variant}: {key} has {len(old)} numbers, as in 1/2")
            change[key] = tuple(numbers)
        else:
            change[key] = type(old)(numbers[0])
    return change


@contextmanager
def changed(change: dict):
    old = {key: getattr(regions, key) for key in change if key != "box"}
    try:
        for key in old:
            setattr(regions, key, change[key])
        yield
    finally:
        for key, value in old.items():
            setattr(regions, key, value)


def region(bird: dict, box: str) -> tuple[str, np.ndarray, np.ndarray]:
    """What to call the part, the box to measure, and the one whose size the verdict goes by."""
    whole = corners(bird["bbox"])
    if box == "bird" or "head" not in bird:
        return "bird", whole, whole
    head = corners(bird["head"]["bbox"])
    if box == "middle":
        middle = np.array(regions.middle(head))
        return "head", middle, middle
    if box == "inner60":
        return "head", resized(head, 0.6), head
    if box.startswith("eye") and bird.get("eyes"):
        eye = corners(max(bird["eyes"], key=lambda e: e["confidence"])["bbox"])
        return "head", resized(eye, float(box[3:] or 1)), head
    return "head", head, head


def judged(
    gray: np.ndarray, box: np.ndarray, size: np.ndarray | None = None, head: float = 0
) -> dict:
    """As in sharpness.rs. `size` is the box whose short side the verdict goes by, `head` the root of the
    area of the head's box."""
    height, width = gray.shape
    x, y, w, h = pixels_of(box, width, height)
    if min(w, h) <= 0:
        return {}
    blur, resolved, _ = regions.measure(gray, (x, y, w, h), head=head)
    pixels = min(pixels_of(box if size is None else size, width, height)[2:])
    if pixels < regions.SMALLEST:
        verdict = "too_small"
    elif resolved == 0:
        verdict = "blurred"
    else:
        edge = regions.in_head(min(w, h) / resolved, head)
        verdict = regions.verdict(edge, pixels)
        resolved *= pixels / min(w, h)  # in the part, not in the box that was measured
    return {"verdict": verdict, "blur": blur, "resolved": resolved, "pixels": pixels}


def judge_again(row: dict, gray: np.ndarray, box: str) -> dict:
    """A row of detect.jsonl with only its main bird, judged by regions.py."""
    bird = main_bird(row)
    if bird is None:
        return row
    if gray.shape != (row["height"], row["width"]):
        raise ValueError(f"{row['photo']} has another size than beaker says")
    part, measured, size = region(bird, box)
    head = corners(bird["head"]["bbox"]) if part == "head" else np.zeros(4)
    sharpness = {"part": part} | judged(
        gray, measured, size, float(np.sqrt(np.prod(head[2:] - head[:2])))
    )
    if box == "middle" and part == "bird":
        sharpness["verdict"] = "no_head"
    return row | {"birds": [bird | {"sharpness": sharpness}]}


# Squares of the photos taken twice --------------------------------------------------------------------


def squares(first: np.ndarray, second: np.ndarray):
    """(place, square of the first, square of the second) on a fixed grid"""
    rows, columns = (n // SQUARE for n in first.shape[:2])
    for i in range(rows * columns):
        y, x = i // columns * SQUARE, i % columns * SQUARE
        cut = np.s_[y : y + SQUARE, x : x + SQUARE]
        yield f"{x}-{y}", first[cut], second[cut]


def blur_between(sharp: np.ndarray, other: np.ndarray) -> tuple[float, float]:
    """The Gaussian blur in pixels that turns `sharp` into `other`, and the share of the difference
    between them that it explains. A small shift and another exposure do not count."""
    edge = 24
    inside = np.s_[edge:-edge, edge:-edge]
    # The shift in whole pixels
    seen = [cv2.GaussianBlur(image, (0, 0), 2) for image in (sharp, other)]
    match = cv2.matchTemplate(seen[1], seen[0][inside], cv2.TM_CCOEFF_NORMED)
    row, column = np.unravel_index(np.argmax(match), match.shape)
    move = np.float32([[1, 0, column - edge], [0, 1, row - edge]])
    size = sharp.shape[::-1]
    sharp = cv2.warpAffine(sharp, move, size, borderMode=cv2.BORDER_REFLECT)
    target = other[inside].ravel()
    left = []
    for sigma in SIGMAS:
        made = cv2.GaussianBlur(sharp, (0, 0), sigma) if sigma else sharp
        # The gradient stands for the rest of the shift, which is under half a pixel.
        parts = [made, *np.gradient(made)]
        parts = np.stack([p[inside].ravel() for p in parts] + [np.ones_like(target)], 1)
        best = np.linalg.solve(parts.T @ parts + 1e-3 * np.eye(4), parts.T @ target)
        left.append(float(np.mean((target - parts @ best) ** 2)))
    best = int(np.argmin(left))
    return float(SIGMAS[best]), 1 - left[best] / max(left[0], 1e-9)


def true_blurs(folder: Path, part: str) -> list[dict]:
    """For each square of dpdd and realblur, how much blurrier the blurred one is."""
    to = folder / "runs/truth" / f"{part}.jsonl"
    if not to.exists():
        to.parent.mkdir(parents=True, exist_ok=True)

        def one(pair):
            sharp, blurred = (grey(read_photo(folder / path)) for path in pair["paths"])
            return [
                {
                    "photo": f"{pair['pair']}/{place}",
                    "pair": pair["pair"],
                    "group": pair["group"],
                    "source": pair["source"],
                    "sigma": sigma,
                    "explained": explained,
                }
                for place, a, b in squares(sharp, blurred)
                for sigma, explained in [blur_between(a, b)]
            ]

        with ThreadPoolExecutor(3) as pool:
            found = [
                row for rows in pool.map(one, taken_twice(folder, part)) for row in rows
            ]
        to.write_text("".join(json.dumps(row) + "\n" for row in found))
    return read_lines(to)


def taken_twice(folder: Path, part: str) -> list[dict]:
    """The pairs of dpdd and realblur, the sharp photo first."""
    files = photos(folder, part, SQUARES).sort(
        pl.col("truth").is_in(["in focus", "still"]), descending=True
    )
    return (
        files.group_by("pair", "group", "source")
        .agg(pl.col("path").alias("paths"))
        .filter(pl.col("paths").list.len() == 2)
        .sort("pair")
        .to_dicts()
    )


# Photos made worse ------------------------------------------------------------------------------------


def made_worse(pixels: np.ndarray, how: str, name: str) -> tuple[np.ndarray, int]:
    """The photo and the JPEG quality to save it with."""
    kind, _, amount = how.partition(" ")
    if kind == "noise":
        rng = np.random.default_rng(zlib.crc32(f"{name} {how}".encode()))
        rgb = pixels[..., ::-1].astype(np.float32)
        return regions.camera(rgb, float(amount), rng)[..., ::-1], 90
    if kind == "quality":
        return pixels, int(amount)
    size = tuple(n // 2 for n in pixels.shape[1::-1])
    return cv2.resize(pixels, size, interpolation=cv2.INTER_AREA), 90


def as_jpeg(pixels: np.ndarray, quality: int) -> bytes:
    settings = [cv2.IMWRITE_JPEG_QUALITY, quality]
    return cv2.imencode(".jpg", pixels, settings)[1].tobytes()


# All answers of a variant -------------------------------------------------------------------------------


def sharpness_of_pixels(gray: np.ndarray) -> float:
    """Variance of the Laplacian"""
    return float(cv2.Laplacian(gray, cv2.CV_32F)[1:-1, 1:-1].var())


def simple_measures(gray: np.ndarray, box: np.ndarray) -> dict:
    """What question 3 compares blur with. More is sharper, except for the ratio."""
    x, y, w, h = pixels_of(box, *gray.shape[::-1])
    # Read beyond the box, as beaker does.
    around = regions.patch(gray, x, y, w, h, 1, 1)
    gx, gy = regions.gradients(around, 1)
    energy = float((gx**2 + gy**2).mean())
    ratio = regions.survival(gray, None, x, y, w, h, 1)
    return {
        "laplacian": sharpness_of_pixels(around),
        "tenengrad": energy,
        "tenengrad / variance": energy / max(float(around.var()), 1e-9),
        "plain ratio": regions.blur_score(ratio[0]) if ratio else 100.0,
    }


def answer(
    folder: Path, part: str, variant: str, beaker: Path, worse: list[str], steps=STEPS
):
    """Asks a program everything that it was not asked before. `worse` names the photos to make worse on
    purpose, `steps` the files to make."""
    out = folder / "runs" / variant / part
    out.mkdir(parents=True, exist_ok=True)
    birds = list(photos(folder, part, BIRDS)["path"])
    whole = [*birds, *photos(folder, part, WHOLE)["path"]]
    pairs = {p["pair"]: p for p in taken_twice(folder, part)}

    def cut_out(name):
        bird, pixels = main_bird(found[name]), read_photo(folder / name)
        for kind in ("head", "bird"):
            if box := box_of_kind(bird, kind):
                x, y, w, h = pixels_of(corners(box), *pixels.shape[1::-1])
                yield f"{name}#{kind}", "png", png(pixels[y : y + h, x : x + w])

    def cut_squares(name):
        for label, pixels in named_squares(folder, pairs[name]):
            yield label, "png", png(pixels)

    def spoil(name):
        yield name, "jpg", spoiled(folder, name)

    to = out / "detect.jsonl"
    if "detect" in steps:
        ask(beaker, "detect", {n: folder / n for n in todo(birds, to)}, to)
    found = {row["photo"]: row for row in read_lines(to)}
    if "cull" in steps:
        ask_cull(beaker, folder, part, out / "cull.jsonl")
    if "whole" in steps:
        to = out / "whole.jsonl"
        ask(beaker, "quality", {n: folder / n for n in todo(whole, to)}, to)
    # Several pictures are made of one photo, whose name is the start of theirs.
    if "crops" in steps:
        to = out / "crops.jsonl"
        done = {row["photo"].split("#")[0] for row in read_lines(to)}
        left = [name for name in found if name not in done and main_bird(found[name])]
        ask_about_made(beaker, "quality", left, cut_out, to)
    if "squares" in steps:
        true_blurs(folder, part)
        to = out / "squares.jsonl"
        done = {row["photo"].split("/")[0] for row in read_lines(to)}
        left = [pair for pair in pairs if pair not in done]
        ask_about_made(beaker, "quality", left, cut_squares, to)
    if "worse" in steps:
        to = out / "worse.jsonl"
        names = todo([f"{name}#{how}" for name in worse for how in WORSE], to)
        ask_about_made(beaker, "detect", names, spoil, to)
    if "simple" in steps:
        to = out / "simple.jsonl"
        boxes = {
            name: judged_box(found[name]) if name in found else None
            for name in todo(whole, to)
        }
        with ThreadPoolExecutor(3) as pool, to.open("a") as f:
            for row in pool.map(
                lambda name: measure_simply(folder, name, boxes[name]), boxes
            ):
                f.write(json.dumps(row) + "\n")


def box_of_kind(bird: dict, kind: str) -> dict | None:
    return bird["bbox"] if kind == "bird" else (bird.get("head") or {}).get("bbox")


def judged_box(row: dict) -> np.ndarray | None:
    bird = main_bird(row)
    return bird and corners((bird.get("head") or bird)["bbox"])


def named_squares(folder: Path, pair: dict):
    sharp, blurred = (read_photo(folder / path) for path in pair["paths"])
    for place, a, b in squares(sharp, blurred):
        yield f"{pair['pair']}/{place}/sharp", a
        yield f"{pair['pair']}/{place}/blurred", b


def spoiled(folder: Path, name: str) -> bytes:
    photo, how = name.split("#")
    return as_jpeg(*made_worse(read_photo(folder / photo), how, photo))


def measure_simply(folder: Path, name: str, box: np.ndarray | None) -> dict:
    """Of the judged box of a bird, or of a whole photo from a source that has grades for those."""
    gray = grey(read_photo(folder / name))
    if name.split("/")[1] in WHOLE:
        return {"photo": name, "whole": {"laplacian": sharpness_of_pixels(gray)}}
    return {"photo": name} | (
        {} if box is None else {"part": simple_measures(gray, box)}
    )


def all_of(gray: np.ndarray) -> np.ndarray:
    return np.array([0, 0, *gray.shape[::-1]], float)


def answer_again(job) -> list[tuple[str, str, dict]]:
    """(variant, file, row) of one photo or pair, for all changes of the measure."""
    folder, file, rows, changes = job
    made = []
    if file == "squares.jsonl":
        pictures = [
            (name, grey(pixels)) for name, pixels in named_squares(folder, rows)
        ]
    elif file == "worse.jsonl":
        pixels = cv2.imdecode(
            np.frombuffer(spoiled(folder, rows["photo"]), np.uint8), 1
        )
        gray = grey(pixels)
    else:
        gray = grey(read_photo(folder / rows["photo"]))
    for variant, change in changes.items():
        with changed(change):
            if file == "squares.jsonl":
                for name, gray in pictures:
                    row = {"photo": name, "sharpness": judged(gray, all_of(gray))}
                    made.append((variant, file, row))
            elif file == "whole.jsonl":
                row = rows | {"sharpness": judged(gray, all_of(gray))}
                made.append((variant, file, row))
            else:
                made.append(
                    (
                        variant,
                        file,
                        judge_again(rows, gray, change.get("box", "middle")),
                    )
                )
            if file == "detect.jsonl" and (bird := main_bird(rows)):
                for kind in ("head", "bird"):
                    if box := box_of_kind(bird, kind):
                        row = {"photo": f"{rows['photo']}#{kind}"}
                        row["sharpness"] = judged(gray, corners(box))
                        made.append((variant, "crops.jsonl", row))
    return made


def answer_changes(folder: Path, part: str, variants: list[str], base: str):
    """The answers that changes of the measure would give, about what the program `base` was asked."""
    changes = {variant: parse(variant) for variant in variants}
    source = folder / "runs" / base / part
    # The verdict's limits do not matter to a whole photo, nor does the box.
    of_whole = {
        v: c for v, c in changes.items() if set(c) - {"box", "SHARP", "BLURRED"}
    }
    jobs = [
        *(
            (folder, "detect.jsonl", row, changes)
            for row in read_lines(source / "detect.jsonl")
        ),
        *(
            (folder, "worse.jsonl", row, changes)
            for row in read_lines(source / "worse.jsonl")
        ),
        *(
            (folder, "squares.jsonl", pair, changes)
            for pair in taken_twice(folder, part)
        ),
        *(
            (folder, "whole.jsonl", row, of_whole)
            for row in read_lines(source / "whole.jsonl")
            if of_whole and row["photo"].split("/")[1] in WHOLE
        ),
    ]
    files = {}
    for variant in variants:
        out = folder / "runs" / variant / part
        out.mkdir(parents=True, exist_ok=True)
        for old in out.glob("*.jsonl"):
            old.unlink()
    with ProcessPoolExecutor(3) as pool:
        for made in pool.map(answer_again, jobs, chunksize=4):
            for variant, file, row in made:
                key = variant, file
                if key not in files:
                    files[key] = (folder / "runs" / variant / part / file).open("w")
                files[key].write(json.dumps(row) + "\n")
    for file in files.values():
        file.close()
