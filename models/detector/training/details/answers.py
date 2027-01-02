"""The answers of the labelers, and how well two of them agree.

    python answers.py FIRST.txt... --second SECOND.txt... [--list]

Reads lines in the form of LABELS.md. Prints the lines that can't be read, and for each question the agreement on the
birds that both described.
"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

CONTACTS = ["standing", "wading", "swimming", "air"]
ACTIVITIES = """landing carrying eating preening sleeping singing flying swimming walking still""".split()
HARDNESS = ["soft", "medium", "hard"]
DEPTHS = ["behind", "side", "camera"]
AROUND = 1.4  # as in sheets.py: the rulers cover this many times the longer side


def parse(text: str) -> dict:
    """One line. The ends of the line of contact are on the rulers from 0 to 100, the left one first."""
    name, *parts = [part.strip() for part in text.split("|")]
    if parts[0] == "bad":
        return {"name": name, "bad": parts[1] if len(parts) > 1 else ""}
    view, contact, activity, light = [part.split() for part in parts]
    toward, above = map(float, view)
    assert max(abs(toward), abs(above)) <= 1, "view"
    assert contact[0] in CONTACTS and len(contact) in (1, 5), "contact"
    assert len(activity) == 1 and activity[0] in ACTIVITIES, "activity"
    hardness, hour, depth = light
    assert hardness in HARDNESS and depth in DEPTHS, "light"
    assert hour == "-" or 1 <= float(hour) <= 12, "hour"
    line = np.full((2, 2), np.nan)
    if len(contact) == 5 and contact[0] != "air":
        line = np.array(sorted(np.array(contact[1:], float).reshape(2, 2).tolist()))
    return {
        "name": name,
        "toward": toward,
        "above": above,
        "contact": contact[0],
        "line": line,
        "activity": activity[0],
        "hardness": hardness,
        # Degrees clockwise, with 0 for the right side: 270 is the top.
        "from": np.nan if hour == "-" else (float(hour) * 30 + 270) % 360,
        "depth": depth,
    }


def read(paths: list[Path]) -> dict[str, dict]:
    found = {}
    for path in paths:
        for text in path.read_text().splitlines():
            if not text.strip():
                continue
            try:
                each = parse(text)
            except (AssertionError, ValueError, IndexError) as error:
                print(f"{path}: {error}: {text}")
                continue
            if each["name"] in found:
                print(f"{path}: twice: {each['name']}")
            found[each["name"]] = each
    return found


def kappa(a: list, b: list) -> float:
    """Agreement beyond chance: 1 is perfect, 0 what two labelers reach who know only how common each answer is."""
    same = np.mean([x == y for x, y in zip(a, b)])
    one, two = Counter(a), Counter(b)
    chance = sum(one[k] * two[k] for k in one) / len(a) ** 2
    return float((same - chance) / (1 - chance)) if chance < 1 else float("nan")


def turn(a, b, whole: float):
    """The angle between two directions, which repeat after `whole` degrees."""
    return np.abs((np.asarray(a) - b + whole / 2) % whole - whole / 2)


def slope(line: np.ndarray) -> np.ndarray:
    (dx, dy) = np.moveaxis(line[..., 1, :] - line[..., 0, :], -1, 0)
    return np.degrees(np.arctan2(dy, dx))


def compare(first: dict, second: dict) -> None:
    names = [n for n in first if n in second]
    both = [n for n in names if "bad" not in first[n] and "bad" not in second[n]]
    print(f"{len(names)} birds described twice, {len(names) - len(both)} of them bad")

    def pair(key):
        return [first[n][key] for n in both], [second[n][key] for n in both]

    for key in ("toward", "above"):
        a, b = map(np.array, pair(key))
        gap = np.abs(a - b)
        print(
            f"{key}: correlation {np.corrcoef(a, b)[0, 1]:.2f}, difference {np.median(gap):.2f} (median),"
            f" {np.quantile(gap, 0.9):.2f} (90%), other sign with both over 0.2:"
            f" {np.sum((a * b < 0) & (np.minimum(abs(a), abs(b)) > 0.2))}"
        )
    for key, kinds in (
        ("contact", CONTACTS),
        ("activity", ACTIVITIES),
        ("hardness", HARDNESS),
        ("depth", DEPTHS),
    ):
        a, b = pair(key)
        same = np.mean([x == y for x, y in zip(a, b)])
        print(f"{key}: the same for {same:.0%}, kappa {kappa(a, b):.2f}")
        for kind in kinds:
            one, two = a.count(kind), b.count(kind)
            if one + two:
                agreed = sum(x == y == kind for x, y in zip(a, b))
                share = 2 * agreed / (one + two)
                print(f"    {kind}: {one} and {two}, both {agreed}, {share:.2f}")
    a, b = pair("hardness")
    is_hard = [[x == "hard" for x in side] for side in (a, b)]
    is_soft = [[x == "soft" for x in side] for side in (a, b)]
    print(
        f"hard or not: kappa {kappa(*is_hard):.2f}, soft or not: {kappa(*is_soft):.2f}"
    )
    a, b = map(np.array, pair("from"))
    has = np.isfinite(a) & np.isfinite(b)
    if has.any():
        gap = turn(a[has], b[has], 360)
        print(
            f"from: {has.sum()} with a direction from both, {np.isfinite(a).sum()} and {np.isfinite(b).sum()} from one;"
            f" at most 45 degrees apart: {np.mean(gap <= 45):.0%}, median {np.median(gap):.0f}"
        )
    a, b = map(np.array, pair("line"))
    has = np.isfinite(a).all((1, 2)) & np.isfinite(b).all((1, 2))
    a, b = a[has], b[has]
    far = np.linalg.norm(a.mean(1) - b.mean(1), axis=1) * AROUND
    ends = np.linalg.norm(a - b, axis=2).mean(1) * AROUND
    angle = turn(slope(a), slope(b), 180)
    print(
        f"line: {has.sum()} from both; middles {np.median(far):.1f}% of the longer side apart (median),"
        f" {np.quantile(far, 0.9):.1f}% (90%); ends {np.median(ends):.1f}%; slopes {np.median(angle):.0f} degrees"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("first", type=Path, nargs="+")
    parser.add_argument("--second", type=Path, nargs="+", required=True)
    parser.add_argument("--list", action="store_true", help="where they differ")
    args = parser.parse_args()
    first, second = read(args.first), read(args.second)
    compare(first, second)
    if args.list:
        keys = ("toward", "above", "contact", "activity", "hardness", "from", "depth")
        for name in sorted(set(first) & set(second)):
            a, b = first[name], second[name]
            print(name, *(f"{a.get(k)}/{b.get(k)}" for k in keys))


if __name__ == "__main__":
    main()
