"""The joints, their labels, and the errors of a set of points."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

SINGLE = ["bill", "neck", "tail_base", "tail"]
LEG = ["leg", "ankle", "foot"]
WING = ["shoulder", "wrist", "wing_tip"]
# Each joint of a leg or wing comes twice: first the three of one side, then those of the other.
NAMES = [
    *SINGLE,
    *(
        f"{side}_{name}"
        for part in (LEG, WING)
        for side in ("left", "right")
        for name in part
    ),
]
KIND = [*SINGLE, *LEG, *LEG, *WING, *WING]
LEGS = [[4, 5, 6], [7, 8, 9]]
WINGS = [[10, 11, 12], [13, 14, 15]]


def read(paths: list[Path]) -> dict[str, np.ndarray]:
    """For each picture, the 16 joints on the rulers from 0 to 100. Hidden joints are NaN, and those that the line leaves
    out infinite: nobody looked at the wrists and tips of folded wings in the second round."""
    found = {}
    for path in paths:
        for line in path.open():
            each = json.loads(line)
            if "bad" not in each:
                points = [
                    [np.inf, np.inf] if name not in each else each[name] or [np.nan] * 2
                    for name in NAMES
                ]
                found[each["photo"]] = np.array(points, float)
    return found


def read_marks(path: Path) -> tuple[dict, dict]:
    """For each bird that the teacher marked, the 16 joints on the rulers, and how likely each one is visible."""
    lines = [json.loads(line) for line in path.open()]
    points = {e["photo"]: np.array([e[name] for name in NAMES], float) for e in lines}
    return points, {e["photo"]: np.array(e["seen"]) for e in lines}


def in_photo(points: np.ndarray, bird) -> np.ndarray:
    """From the rulers to pixels of the photo."""
    x0, y0, x1, y1 = bird.area
    return np.array([x0, y0]) + points / 100 * [x1 - x0, y1 - y0]


def area(box) -> float:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def shared(a, b) -> float:
    """Intersection over union."""
    both = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return both / (area(a) + area(b) - both + 1e-12)


def longer_side(bird) -> float:
    """Of the bird, in pixels of the photo."""
    x0, y0, x1, y1 = np.array(bird.box) * [*bird.size, *bird.size]
    return max(x1 - x0, y1 - y0)


def swapped(points: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """The points with the two legs exchanged if that fits the truth better, and the same for the wings. Which one is the
    left one makes no difference for an animation, but a leg must not get the foot of the other one."""
    points = points.copy()
    for one, other in (LEGS, WINGS):
        there, back = one + other, other + one

        def cost(order, there=there):
            gaps = np.linalg.norm(points[order] - truth[there], axis=-1)
            only_one = np.isnan(points[order][:, 0]) != np.isnan(truth[there][:, 0])
            # A joint that only one of them has counts like an error of a quarter of the picture.
            return np.nansum(gaps) + 25 * only_one.sum()

        if cost(back) < cost(there):
            points[there] = points[back]
    return points


def errors(found: dict, truth: dict, birds: pd.DataFrame) -> pd.DataFrame:
    """One row for each joint of each bird: whether both have it, and their distance in % of the bird's longer side.
    Both are on the rulers of the pictures. If a bird is missing in `found`, all of its joints count as not found."""
    rows, nothing = [], np.full((len(NAMES), 2), np.nan)
    for bird in birds.itertuples():
        if bird.name not in truth:
            continue
        goal = truth[bird.name]
        points = swapped(found.get(bird.name, nothing), goal)
        scale = (bird.area[2] - bird.area[0]) / longer_side(bird)
        gaps = np.linalg.norm(points - goal, axis=-1) * scale
        for k, gap in enumerate(gaps):
            if np.isinf(goal[k, 0]):
                continue
            is_there, is_said = np.isfinite(goal[k, 0]), np.isfinite(points[k, 0])
            rows.append((bird.name, bird.kind, KIND[k], is_there, is_said, gap))
    return pd.DataFrame(
        rows, columns=["bird", "kind", "joint", "visible", "said", "gap"]
    )


def table(rows: pd.DataFrame) -> pd.DataFrame:
    """The error of the joints that both have, and how well they agree on which ones can be seen."""

    def one(group):
        both = group[group.visible & group.said]
        return pd.Series(
            {
                "joints": int(group.visible.sum()),
                "median": both.gap.median(),
                "<5%": 100 * (both.gap < 5).mean(),
                "<10%": 100 * (both.gap < 10).mean(),
                "found": 100 * group.said[group.visible].mean(),
                "false": 100 * group.said[~group.visible].mean(),
                "right": 100 * (group.said == group.visible).mean(),
            }
        )

    order = {name: k for k, name in enumerate([*SINGLE, *LEG, *WING])}
    parts = rows.groupby("joint")[["visible", "said", "gap"]].apply(one)
    parts = parts.sort_index(key=lambda index: index.map(order))
    parts.loc["all"] = one(rows)
    return parts.round(1)
