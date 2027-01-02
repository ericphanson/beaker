"""Check the criteria for the second test, which docs/training/joints.md explains: a new head against the present one, on the same birds.

    python second_test.py BIRDS.parquet FEATURES LABELS.jsonl NEW.pt:0.75 PRESENT.pt:0.6 [--split test2] [--rigs NEW,PRESENT]

FEATURES are those of features.py. The numbers after the heads are their limits for the visibility. --rigs has, for each head, a
JSON file with the birds whose rig can beat all visible wings or walk, as {"test2-0000": true, ...}. The intervals are 95% of
2,000 draws of the birds.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fit import Views, outputs, said
from head import Head, centers
from labels import LEGS, WINGS, errors, longer_side, read, swapped

DRAWS = 2000


def joints_of(path: Path, views: Views, legs: float) -> list[dict]:
    """The joints of each bird with the hidden ones as NaN, the places of all, and the joints with another limit for legs."""
    name, limit = str(path).rsplit(":", 1)
    saved = torch.load(name, map_location="cpu")
    known = saved["args"]
    head = Head(views.cells[0].shape[1], known["width"], known["dilations"])
    head.load_state_dict(saved["head"])
    at = centers(views.cells[0].shape[-1], known["room"])
    found = outputs(head, views)
    lower = np.where(np.isin(np.arange(16), LEGS), legs, float(limit))
    limits = (float(limit), -np.inf, lower)
    return [said(*found, views, at, each).get("whole", {}) for each in limits]


def wings_in_place(places: dict, truth: dict, birds: pd.DataFrame) -> dict:
    """For each flying bird with a labeled wing, whether the shoulder (10%) and the tip (15%) of all of these are in place. A
    bird that the detector doesn't find has none."""
    found = {}
    for bird in birds[birds.kind == "flying"].itertuples():
        goal = truth[bird.name]
        there = [w for w in WINGS if np.isfinite(goal[[w[0], w[2]], 0]).all()]
        if not there:
            continue
        points = places.get(bird.name, np.full((16, 2), np.inf))
        wings = [k for wing in WINGS for k in wing]
        # Only the wings count, and all places are known, so the assignment of the sides is by distance.
        only = np.where(np.isin(np.arange(16), wings)[:, None], goal, np.nan)
        gaps = np.linalg.norm(swapped(points, only) - goal, axis=-1)
        gaps = gaps * (bird.area[2] - bird.area[0]) / longer_side(bird)
        found[bird.name] = all(gaps[a] < 10 and gaps[c] < 15 for a, _, c in there)
    return found


def numbers(
    found: dict, places: dict, can_move: dict, truth: dict, birds: pd.DataFrame, weights
) -> dict[str, np.ndarray]:
    """The numbers of a head for each row of `weights`, which says how often each bird counts."""
    names = pd.Index(birds.name)
    rows = errors(found, truth, birds)
    rows["far"] = rows.visible & rows.said & (rows.gap > 20)
    near, feet, shown = rows.gap < 10, rows.joint == "foot", rows.visible & rows.said

    def share(part, of) -> np.ndarray:
        """The percentage of the joints in `of` that are in `part`, too."""
        each = [x[of].groupby(rows.bird[of]).sum() for x in (part, of.astype(float))]
        one, every = (x.reindex(names, fill_value=0).to_numpy(float) for x in each)
        return 100 * (weights @ one) / (weights @ every)

    def of_birds(values: dict) -> np.ndarray:
        there = names.isin(list(values)).astype(float)
        yes = np.array([float(values.get(name, False)) for name in names])
        return 100 * (weights @ yes) / (weights @ there)

    gaps, at = rows.gap[shown].to_numpy(), names.get_indexer(rows.bird[shown])
    order = np.argsort(gaps)
    counts = weights[:, at[order]].cumsum(1)
    half = (counts < counts[:, -1:] / 2).sum(1)
    return {
        "rigs that can move": of_birds({n: can_move.get(n, False) for n in names}),
        "feet in place": share(shown & near, rows.visible & feet),
        "wings in place": of_birds(wings_in_place(places, truth, birds)),
        "hidden feet reported": share(rows.said, ~rows.visible & feet),
        "hidden joints reported": share(rows.said, ~rows.visible),
        "within 10%": share(near & shown, shown),
        "median": gaps[order][half],
        "birds with a joint off": of_birds(rows.groupby("bird").far.any().to_dict()),
        "visible joints reported": share(rows.said, rows.visible),
    }


def criteria(new: dict, present: dict) -> dict[str, np.ndarray]:
    more = {name: new[name] - present[name] for name in new}
    return {
        "1. more rigs that can move": more["rigs that can move"] > 0,
        "2. feet at most 1 point worse": more["feet in place"] >= -1,
        "3. wings at most 4 points worse": more["wings in place"] >= -4,
        "4. false feet at most 3 points more": more["hidden feet reported"] <= 3,
        "4. at most 14% of the hidden joints": new["hidden joints reported"] <= 14,
        "5. at least 88% within 10%": new["within 10%"] >= 88,
        "5. median at most 3.5": new["median"] <= 3.5,
        "6. at most 20% with a joint off": new["birds with a joint off"] <= 20,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("birds", "features", "labels", "new", "present"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--split", default="test2")
    parser.add_argument(
        "--flying-legs", type=float, default=-0.5, help="their limit in the new head"
    )
    parser.add_argument(
        "--rigs", required=True, help="two JSON files with a comma between them"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    truth, birds = read([args.labels]), pd.read_parquet(args.birds)
    birds = birds[(birds.split == args.split) & birds.name.isin(truth)]
    views = Views(args.features, args.split, birds, truth).only(["whole"], 0)
    print(len(birds), "birds,", len(views.rows), "found by the detector")
    rng = np.random.default_rng(0)
    draws = rng.multinomial(len(birds), [1 / len(birds)] * len(birds), DRAWS)
    weights = np.vstack([np.ones(len(birds)), draws])

    both = []
    for path, rigs in zip((args.new, args.present), args.rigs.split(",")):
        found, places, lower = joints_of(path, views, args.flying_legs)
        can_move = json.loads(Path(rigs).read_text())
        both.append(numbers(found, places, can_move, truth, birds, weights))
        for name, some in (("one limit", found), ("their own limit", lower)):
            feet = errors(some, truth, birds[birds.kind == "flying"])
            feet = feet[feet.joint == "foot"]
            right = (feet.said & (feet.gap < 10))[feet.visible]
            wrong = feet.said[~feet.visible]
            print(
                f"{path.name}, feet of flying birds, {name}: {right.sum()} of {len(right)} in place, "
                f"{wrong.sum()} of {len(wrong)} hidden ones reported"
            )

    def text(values: np.ndarray) -> str:
        low, high = np.nanpercentile(values[1:], [2.5, 97.5])
        return f"{values[0]:.1f} ({low:.1f} to {high:.1f})"

    new, present = both
    lines = {n: map(text, (new[n], present[n], new[n] - present[n])) for n in new}
    columns = ["new", "present", "difference"]
    print(pd.DataFrame(lines, index=columns).T.to_string(), "\n")
    for name, passes in criteria(new, present).items():
        print("passed" if passes[0] else "FAILED", name)


if __name__ == "__main__":
    main()
