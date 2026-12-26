# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "opencv-python-headless", "polars", "scipy"]
# ///
"""What was counted once test1 was open, to check the report: `uv run after.py FOLDER`

It chose nothing. The report compares the shares of wrong words before and after on different heads,
because beaker withholds more words now; the first table is about the heads that have one from both. The
second is about the order in `cull`: a head too small to judge came after birds without a head, which is
not what the plan says, until this was found. The third is about a constant that was removed on dev.
Needs the runs that the report needs.
"""

import sys
from pathlib import Path

import numpy as np

import answers
import score
from limits import MIDDLE, NEW
from score import Share, both, box_of, pick


def compare(part, what, table, metrics):
    """Two shares and their difference, on one line"""
    drawn = score.resample(table, metrics)
    (one, a), (two, b) = drawn.items()
    low, high = score.middle_95(a - b)
    cells = [f"{np.sum(m.values(table)):g}" for m in metrics.values()]
    apart = metrics[one](table) - metrics[two](table)
    cells += [f"{apart:+.3f} ({low:.3f} to {high:.3f})", str(len(table["group"]))]
    print(f"| {part} | {what} | " + " | ".join(cells) + " |")


def words(folder, part):
    crops = score.labelled_crops(folder, ["now", MIDDLE], "now", part)
    width = crops[f"width@{MIDDLE}"]
    crops["after"] = np.where(width <= NEW[1], 0, np.where(width < NEW[3], 1, 2))
    crops["before"] = crops["verdict@now"]
    given = np.isfinite(crops[f"verdict@{MIDDLE}"]) & np.isfinite(crops["before"])
    crops = pick(crops, given & np.isfinite(crops["said"]))
    for what, said, wrong in (
        ("blurred to people, sharp to beaker", 2, lambda v: v == 0),
        ("sharp to people, not sharp to beaker", 0, lambda v: v > 0),
        ("sharp to people, blurred to beaker", 0, lambda v: v == 2),
    ):
        heads = pick(crops, crops["said"] == said)
        for name in ("after", "before"):
            heads[f"wrong {name}"] = wrong(heads[name])
        shares = {name: Share(f"wrong {name}") for name in ("after", "before")}
        compare(part, what, heads, shares)


def of_round_1(side):
    """The place in `cull` that the check gave to small heads: by size, after the others"""
    if side["pixels"] < score.regions.SMALLEST:
        return (500 if side["part"] == "head" else 1500) - side["pixels"]
    return side["place"]


def as_opened(side):
    """The place in `cull` before a small head came before a bird without one"""
    if side["pixels"] < score.regions.SMALLEST:
        return 2000 - side["pixels"]
    return side["place"]


def order(folder, part):
    photos = answers.photos(folder, part, answers.BIRDS).to_dicts()
    files = {row["path"]: row for row in photos}
    given = {v: score.Answers(folder, part, v, "now") for v in ("now", MIDDLE)}
    rows = []
    for label in score.asked(score.read_labels(part), "two"):
        sides = {
            v: [
                a.bird(label["photo"], box_of(label["box"])),
                a.bird(label["other"], box_of(label["other_box"])),
            ]
            for v, a in given.items()
        }
        if not all(side["found"] for pair in sides.values() for side in pair):
            continue
        places = {
            "after": [of_round_1(side) for side in sides[MIDDLE]],
            "as opened": [as_opened(side) for side in sides[MIDDLE]],
            "before": [as_opened(side) for side in sides["now"]],
        }
        truth = {"first": 1, "second": -1}.get(both(label, "sharper"), 0)
        row = {"group": files[label["photo"]]["group"], "extra": label["extra"]}
        row |= {"seen": truth != 0, "small": False, "headless kept": False}
        for name, (first, second) in places.items():
            row[name] = float((1 + np.sign(second - first) * truth) / 2)
        heads = [side["part"] == "head" for side in sides[MIDDLE]]
        keep = both(label, "keep")
        if sum(heads) == 1 and keep in ("first", "second"):
            row["small"] = as_opened(sides[MIDDLE][heads.index(True)]) >= 1100
            row["headless kept"] = keep == ("second" if heads[0] else "first")
            row["one head"] = "yes"
        rows.append({"one head": ""} | row)
    pairs = score.rows_of(rows)
    seen = pick(pairs, pairs["seen"] & (pairs["extra"] == ""))
    for other in ("as opened", "before"):
        what = f"pairs in the right order: now, {other}"
        compare(part, what, seen, {n: Share(n) for n in ("after", other)})
    one = pick(pairs, pairs["one head"] == "yes")
    small = pick(one, one["small"])["headless kept"]
    print(
        f"\n{part}: the judges keep the photo without a head in {small.sum()} of {len(small)} pairs in "
        f"which the head is too small to judge, in {one['headless kept'].sum()} of "
        f"{len(one['small'])} with one head\n"
    )


def texture(folder):
    """What lost its blur with STRONGEST_NOISE: the same pixels, before and now"""
    before, now = (score.Answers(folder, "dev", v, "now") for v in ("now", "final"))
    pairs = [
        (name, row["sharpness"], now.squares[name]["sharpness"])
        for name, row in before.squares.items()
    ]
    for photo, row in now.birds.items():
        both_times = zip(before.birds[photo].get("birds", []), row.get("birds", []))
        pairs += [
            (photo, old["sharpness"], new["sharpness"])
            for old, new in both_times
            if old["sharpness"]["part"] == new["sharpness"]["part"] == "bird"
        ]
    print(f"\n{len(pairs)} squares and birds without a head on dev. Blur changes in")
    for name, old, new in pairs:
        if abs(old["blur"] - new["blur"]) > 1:
            print(f"- {name}: {old['blur']:.0f} to {new['blur']:.0f}")


def main():
    folder = Path(sys.argv[1])
    print("| part | heads with a word from both | now | before | difference | of |")
    print("|---|---|---|---|---|---|")
    for part in ("dev", "test1"):
        words(folder, part)
    for part in ("dev", "test1"):
        print(
            "\n| part | | first | second | difference | of |\n|---|---|---|---|---|---|"
        )
        order(folder, part)
    texture(folder)


if __name__ == "__main__":
    main()
