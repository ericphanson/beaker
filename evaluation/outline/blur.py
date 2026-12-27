# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "opencv-python-headless", "pillow", "polars", "scipy"]
# ///
"""Question B of PLAN.md: does the blur measure do better on the bird's outline than on its head?

    alias blur="uv run --with-requirements blur.py python -I blur.py"
    blur list EVAL OWN --out LIST     the birds that need a mask, for masks.py
    blur measure LIST MASKS --out FILE   the width of the edges on the head and on the outline, one line for each bird
    blur report EVAL OWN FILE         every number, and what follows by the plan
    blur afterwards EVAL OWN FILE     the birds without a head, not planned

EVAL holds the data of ../cull and ../sharpness, OWN the author's shots: detect.jsonl, own-answers.txt with a line
`<photo> keep|unsure|delete` for each, and the photos below it. Nothing about a single one of those is printed.
"""

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cull"))
import rules  # noqa: E402  (finds ../sharpness and docs/blur-score)
import answers  # noqa: E402
import score as sharpness  # noqa: E402
from answers import corners, regions  # noqa: E402
from score import NAN, Share, both, pick, resample, rows_of  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
cv2.setNumThreads(1)
PARTS = "dev", "test1", "test2"  # of ../sharpness, all opened before
FEWEST = 1024  # pixels to measure
CELLS, LEAST_RIM = 2, 4  # the rim: cells of the mask, and pixels
RIMS = {"": 1.0, ", half the rim": 0.5, ", twice the rim": 2.0}


# ── Which birds ──────────────────────────────────────────────


def bird_of(row: dict) -> dict | None:
    """The bird that `cull` judges the photo by"""
    return rules.judged(row)["at"]


def entry(name: str, path: Path, bird: dict) -> dict:
    found = {"id": name, "photo": str(path), "box": corners(bird["bbox"]).tolist()}
    if bird["sharpness"]["part"] == "head":
        found["head"] = corners(bird["head"]["bbox"]).tolist()
    s = bird["sharpness"]
    found["program"] = s["pixels"] / s["resolved"] if s["resolved"] else None
    return found


def asked_of_cull(top: Path) -> tuple[list[dict], dict]:
    """A row for each photo of ../cull that both judges keep or both delete, and all its photos by name"""
    found = {p["photo"]: p for p in rules.photos(top, rules.DEV)}
    table = rules.table_of(
        sharpness.read_labels("dev", HERE.parent / "cull/labels"), found
    )
    return pick(table, (table["weight"] > 0) & (table["kind"] != "none")), found


def pairs(top: Path):
    """(part, label, the two birds) for each pair of which both judges say that the same one is sharper"""
    for part in PARTS:
        birds = {
            row["photo"]: row
            for row in answers.read_lines(
                top / f"sharpness/runs/merged/{part}/detect.jsonl"
            )
        }
        for label in sharpness.asked(sharpness.read_labels(part), "two"):
            if both(label, "sharper") not in ("first", "second") or label["extra"]:
                continue
            sides = [
                answers.main_bird(birds.get(label[p], {}), sharpness.box_of(label[b]))
                for p, b in (("photo", "box"), ("other", "other_box"))
            ]
            if all(side and side.get("sharpness") for side in sides):
                yield part, label, sides


def own_shots(folder: Path):
    """(name, answer, bird or None, path)"""
    said = [
        line.split() for line in (folder / "own-answers.txt").read_text().splitlines()
    ]
    rows = {
        Path(r["photo"]).stem: r for r in answers.read_lines(folder / "detect.jsonl")
    }
    paths = {p.stem: p for p in folder.glob("*/*.JPG")}
    for photo, answer in said:
        yield photo, answer, bird_of(rows[photo]), paths[photo]


def key(*parts) -> str:
    return "-".join(str(p).replace("/", "_") for p in parts)


def list_(options):
    out = {}
    table, found = asked_of_cull(options.eval)
    some = table["kept"] | table["dud"]
    for name in table["photo"][some]:
        bird = bird_of(found[name]["row"])
        out[key("cull", name)] = entry(key("cull", name), options.eval / name, bird)
    print(len(out), "photos of cull/")
    for photo, _, bird, path in own_shots(options.own):
        if bird:
            out[key("own", photo)] = entry(key("own", photo), path, bird)
    count, missing = len(out), 0
    for part, label, sides in pairs(options.eval):
        photos = [options.eval / "sharpness" / label[p] for p in ("photo", "other")]
        if not all(photo.exists() for photo in photos):
            missing += 1
            continue
        for photo, bird in zip((label["photo"], label["other"]), sides):
            name = key("pair", photo, *np.rint(corners(bird["bbox"])).astype(int))
            out[name] = entry(name, options.eval / "sharpness" / photo, bird)
    print(
        f"{len(out) - count} birds in pairs; of {missing} pairs the photos are not here"
    )
    options.out.write_text("".join(json.dumps(row) + "\n" for row in out.values()))


# ── The measure ──────────────────────────────────────────────


def upright(path: str) -> np.ndarray:
    photo = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return regions.grey(np.asarray(photo))


def eroded(mask: np.ndarray, rim: int) -> np.ndarray:
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    return cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1] > rim


def edges(gray: np.ndarray, box, mask: np.ndarray) -> float:
    """Width of the edges on the pixels of `box` that are in `mask`; NaN if they are too few"""
    x, y, w, h = regions.pixels_of(box, 1, gray.shape)
    inside = mask[y : y + h, x : x + w]
    if inside.sum() < FEWEST:
        return NAN
    rows, columns = np.nonzero(inside)
    tight = x + columns.min(), y + rows.min(), np.ptp(columns) + 1, np.ptp(rows) + 1
    width = regions.edge_width(gray, tuple(map(int, tight)), mask.astype(np.float32))
    return np.inf if width is None else float(width)


def measured(job) -> dict:
    bird, folder = job
    gray = upright(bird["photo"])
    made = np.load(folder / f"{bird['id']}.npz")
    x, y, w, h = (int(v) for v in made["view"])
    mask = np.zeros(gray.shape, np.uint8)
    large = cv2.resize(made["opacity"], (w, h), interpolation=cv2.INTER_CUBIC)
    mask[y : y + h, x : x + w] = large >= 128
    cell = max(w, h) / made["opacity"].shape[0]
    row = {"id": bird["id"], "area": int(mask.sum()), "program": bird["program"]}
    head = bird.get("head")
    if head:
        row["head_size"] = float(np.sqrt((head[2] - head[0]) * (head[3] - head[1])))
        box = regions.pixels_of(regions.middle(head), 1, gray.shape)
        width = regions.edge_width(gray, box) if min(box[2:]) > 0 else None
        row["head"] = np.inf if width is None else float(width)
    for name, times in RIMS.items():
        inner = eroded(mask, max(CELLS * cell, LEAST_RIM) * times)
        row["outline" + name] = edges(gray, bird["box"], inner)
        if head:
            row["head in the outline" + name] = edges(gray, head, inner)
    return row


def measure(options):
    birds = [json.loads(line) for line in options.list.open()]
    birds = [b for b in birds if (options.masks / f"{b['id']}.npz").exists()]
    with ProcessPoolExecutor(options.jobs) as pool, options.out.open("w") as out:
        for row in pool.map(measured, [(b, options.masks) for b in birds]):
            out.write(json.dumps(row) + "\n")
    print(len(birds), "birds measured")


# ── The report ───────────────────────────────────────────────

NAMES = "head", "outline", "head in the outline", "both"


def details(row: dict, name: str, rim: str = "") -> float:
    """√S/e by one of the measures of the plan; NaN if there is nothing to go by"""
    head = row["head_size"] ** 0.5 / row["head"] if row.get("head") else NAN
    if name == "head":
        return head
    if name == "head in the outline":
        width = row.get(name + rim, NAN)
        return row["head_size"] ** 0.5 / width if width and np.isfinite(width) else head
    width = row["outline" + rim]
    outline = row["area"] ** 0.25 / width if np.isfinite(width) else head
    if name == "outline":
        return outline
    return float(np.sqrt(head * outline)) if np.isfinite(head) else outline


def widths(row: dict, name: str, rim: str = "") -> tuple[int, float]:
    """The key by which `cull` would order shots: heads first, then the narrower edges"""
    head = row.get("head") or NAN
    if name == "head":
        return (0, head) if row.get("head") else (1, row["outline"])
    width = row.get("outline" + rim if name in ("outline", "both") else name + rim, NAN)
    width = width if np.isfinite(width) else head
    if name == "both" and np.isfinite(head):
        width = float(np.sqrt(width * head))
    return 0, width


def difference(table: dict, metric, name: str) -> tuple[float, float, float]:
    """How much a measure is ahead of the head, with its interval over photographers"""
    drawn = resample(table, {n: metric(n) for n in ("head", name)})
    low, high = sharpness.middle_95(drawn[name] - drawn["head"])
    return metric(name)(table) - metric("head")(table), low, high


def cell(value, low, high, points=False) -> str:
    sign = "+" if points else ""
    return f"{100 * value:{sign}.1f} ({100 * low:.1f} to {100 * high:.1f})"


def report(options):
    rows = {row["id"]: row for row in map(json.loads, options.file.open())}
    found = [r for r in rows.values() if r["program"] and r.get("head")]
    ratio = np.array(
        [r["head"] / r["program"] for r in found if np.isfinite(r["head"])]
    )
    print(f"The copy beside the program, {len(ratio)} heads, width of the edges: "
          f"percentiles 1 and 99 of the ratio {np.percentile(ratio, [1, 99]).round(4)}")  # fmt: skip
    saved = []
    of_cull(options, rows, saved)
    of_pairs(options, rows, saved)
    of_own(options, rows)
    with (HERE / "results/blur.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            "question group rows measure value low high ahead ahead_low ahead_high".split()
        )
        out.writerows(
            [[f"{v:.4f}" if isinstance(v, float) else v for v in r] for r in saved]
        )


def of_cull(options, rows: dict, saved: list):
    table, _ = asked_of_cull(options.eval)
    table = pick(table, table["kept"] | table["dud"])
    mine = [rows.get(key("cull", name)) for name in table["photo"]]
    have = np.array([m is not None for m in mine])
    print(f"\n## Thrown out\n\n{have.sum()} of {len(have)} photos measured, "
          f"{int(table['kept'][have].sum())} good shots, {int(table['dud'][have].sum())} duds")  # fmt: skip
    table, mine = pick(table, have), [m for m in mine if m]
    for name in NAMES:
        for rim in RIMS:
            table[name + rim] = np.array([details(m, name, rim) for m in mine])
    table["no head"] = np.array([not m.get("head") for m in mine])
    groups = {
        "all": np.full(len(mine), True),
        "with a head": ~table["no head"],
        "heads under 200 px": table["size"] < rules.LARGE,
        "heads from 200 px": table["size"] >= rules.LARGE,
    }
    ways = {
        "caught, averaged up to 10% lost": rules.area,
        "caught at 3% lost": lambda n: rules.at_most(n, 0.03),
        "caught at 5% lost": lambda n: rules.at_most(n, 0.05),
    }
    for how, weigh in (("photos", lambda t: t), ("photographers", rules.by_person)):
        for group, mask in groups.items():
            some = weigh(pick(table, mask))
            kept, duds = int(some["kept"].sum()), int(some["dud"].sum())
            print(f"\n**{group}, over {how}**: {kept} good shots, {duds} duds\n")
            print(
                "| Measure | " + " | ".join(ways) + " | ahead of the head, averaged |"
            )
            print("|---|---|---|---|---|")
            for name in [n + r for n in NAMES for r in RIMS if n != "head" or not r]:
                cells = []
                for what, way in ways.items():
                    drawn = sharpness.middle_95(resample(some, {"x": way(name)})["x"])
                    value = way(name)(some)
                    ahead = difference(some, way, name) if name != "head" else ("",) * 3
                    saved.append(
                        [
                            f"{what}, over {how}",
                            group,
                            kept + duds,
                            name,
                            value,
                            *drawn,
                            *ahead,
                        ]
                    )
                    cells.append(cell(value, *drawn))
                    if what.endswith("averaged up to 10% lost"):
                        first = ahead
                cells.append(cell(*first, points=True) if name != "head" else "")
                print(f"| {name} | " + " | ".join(cells) + " |")
    without_head(table)


def afterwards(options):
    """Not planned: is the outline needed for the birds without a head, or will the bird's box do, which `cull` measures?"""
    rows = {row["id"]: row for row in map(json.loads, options.file.open())}
    table, found = asked_of_cull(options.eval)
    table = pick(table, table["kept"] | table["dud"])
    mine = [rows[key("cull", name)] for name in table["photo"]]
    boxes = []
    for name, m in zip(table["photo"], mine):
        x0, y0, x1, y1 = corners(bird_of(found[name]["row"])["bbox"])
        boxes.append(((x1 - x0) * (y1 - y0)) ** 0.25 / (m["program"] or np.inf))
    no_head = np.array([not m.get("head") for m in mine])
    head, outline, both_ = (
        np.array([details(m, n) for m in mine]) for n in ("head", "outline", "both")
    )
    ways = {
        "head": head,
        "head, else the bird's box": np.where(no_head, boxes, head),
        "head, else the outline": np.where(no_head, outline, head),
        "head, and none without a head is kept": np.where(no_head, 0, head),
        "both": both_,
    }
    table |= ways
    print(f"{no_head.sum()} without a head: {(no_head & table['dud']).sum()} duds, "
          f"{(no_head & table['kept']).sum()} good shots")  # fmt: skip
    print(
        "| Measure | caught, averaged up to 10% lost | less than both |\n|---|---|---|"
    )
    drawn = resample(table, {name: rules.area(name) for name in ways})
    for name in ways:
        value = rules.area(name)(table)
        less = rules.area("both")(table) - value
        cells = (
            cell(value, *sharpness.middle_95(drawn[name])),
            cell(less, *sharpness.middle_95(drawn["both"] - drawn[name]), points=True),
        )
        print(f"| {name} | " + " | ".join(cells) + " |")


def without_head(table: dict):
    """What the outline says of photos in which no head was found, at the limit that loses 5% of the good shots with one"""
    limit = 0.0
    heads, rest = pick(table, ~table["no head"]), pick(table, table["no head"])
    for value in np.sort(heads["outline"][heads["kept"]]):
        if rules.share(heads["outline"] < value, heads["kept"], heads["weight"]) > 0.05:
            break
        limit = value
    out = rest["outline"] < limit
    print(f"\nNo head: at a detail of {limit:.1f} on the outline, thrown out are "
          f"{(out & rest['dud']).sum()} of {rest['dud'].sum()} duds and "
          f"{(out & rest['kept']).sum()} of {rest['kept'].sum()} good shots")  # fmt: skip


def of_pairs(options, rows: dict, saved: list):
    groups = {}
    for part in PARTS:
        files = answers.photos(options.eval / "sharpness", part, answers.BIRDS)
        groups |= {row["path"]: row["group"] for row in files.to_dicts()}
    lines = []
    for part, label, sides in pairs(options.eval):
        two = [
            rows.get(key("pair", photo, *np.rint(corners(bird["bbox"])).astype(int)))
            for photo, bird in zip((label["photo"], label["other"]), sides)
        ]
        if None in two:
            continue
        line = {"group": groups[label["photo"]], "heads": sum("head" in t for t in two)}
        line["size"] = min(t.get("head_size", 0) for t in two)
        for name in NAMES:
            for rim in RIMS:
                a, b = (widths(t, name, rim) for t in two)
                right = (a < b) if both(label, "sharper") == "first" else (b < a)
                line[name + rim] = 0.5 if a == b else float(right)
        lines.append(line)
    table = rows_of(lines)
    print(f"\n## The order\n\n{len(lines)} pairs")
    masks = {
        "all": table["heads"] >= 0,
        "two heads": table["heads"] == 2,
        "two heads from 200 px": (table["heads"] == 2) & (table["size"] >= rules.LARGE),
    }
    for group, mask in masks.items():
        some = pick(table, mask)
        print(
            f"\n**{group}**: {mask.sum()} pairs\n\n| Measure | in the right order | ahead of the head |\n|---|---|---|"
        )
        for name in [n + r for n in NAMES for r in RIMS if n != "head" or not r]:
            value = Share(name)(some)
            low, high = sharpness.middle_95(resample(some, {"x": Share(name)})["x"])
            ahead = difference(some, Share, name) if name != "head" else ("",) * 3
            saved.append(
                [
                    "pairs in the right order",
                    group,
                    int(mask.sum()),
                    name,
                    value,
                    low,
                    high,
                    *ahead,
                ]
            )
            print(
                f"| {name} | {cell(value, low, high)} | {cell(*ahead, points=True) if name != 'head' else ''} |"
            )


def of_own(options, rows: dict):
    shots = [
        (path.parent.name, answer, rows[key("own", photo)])
        for photo, answer, bird, path in own_shots(options.own)
        if bird and key("own", photo) in rows
    ]
    print(
        f"\n## The author's shots\n\n{len(shots)} measured. Of pairs of a kept and a deleted shot, the kept one is ahead in …\n"
    )
    print(
        "| Measure | deleted shots caught before a kept one is lost | all pairs | pairs of the same bird |\n|---|---|---|---|"
    )
    for name in NAMES:
        for rim in RIMS:
            if rim and name == "head":
                continue
            value = {id(s): details(s[2], name, rim) for s in shots}
            kept = [s for s in shots if s[1] == "keep"]
            gone = [s for s in shots if s[1] == "delete"]
            least = np.nanmin([value[id(s)] for s in kept])
            caught = sum(value[id(s)] < least for s in gone)
            wins = [
                (k[0] == g[0], np.sign(value[id(k)] - value[id(g)]) / 2 + 0.5)
                for k in kept
                for g in gone
            ]
            wins = [w for w in wins if np.isfinite(w[1])]
            same = [w for s, w in wins if s]
            print(
                f"| {name}{rim} | {caught} of {len(gone)} | {np.mean([w for _, w in wins]):.0%} of {len(wins)} | {np.mean(same):.0%} of {len(same)} |"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    steps = parser.add_subparsers(dest="step", required=True)
    step = steps.add_parser("list")
    step.add_argument("eval", type=Path)
    step.add_argument("own", type=Path)
    step.add_argument("--out", type=Path, required=True)
    step = steps.add_parser("measure")
    step.add_argument("list", type=Path)
    step.add_argument("masks", type=Path)
    step.add_argument("--out", type=Path, required=True)
    step.add_argument("--jobs", type=int, default=2)
    for name in ("report", "afterwards"):
        step = steps.add_parser(name)
        step.add_argument("eval", type=Path)
        step.add_argument("own", type=Path)
        step.add_argument("file", type=Path)
    options = parser.parse_args()
    run = {
        "list": list_,
        "measure": measure,
        "report": report,
        "afterwards": afterwards,
    }
    run[options.step](options)


if __name__ == "__main__":
    main()
