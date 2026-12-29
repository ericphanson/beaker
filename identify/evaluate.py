"""Choose the temperature, the weight of the location and the confidence thresholds on the validation set, and then
evaluate the complete model on the test set.

    python evaluate.py --data DIR --picture final.pth --place place.pth --out DIR

Writes the chosen parameters to answer.pt, which export.py needs, and the metrics to results.json.

The metrics are computed separately for each kind of photo. `balanced` has a similar number of photos for every species,
and `natural` is a random sample of the photos that people upload. Both have the same weight when the parameters are
chosen, and a threshold has to reach its target accuracy on both. `unlisted` contains species that the model doesn't
cover.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from data import read
from model import Answer, load_picture, load_place
from train import predict

LEVELS = ("species", "genus", "family")
TARGETS = (0.90, 0.95, 0.98)
SAMPLES = ("balanced", "natural")


class Split:
    """The photos of one split, with the logits of the image network, the locations and the labels."""

    def __init__(
        self, table: pd.DataFrame, picture: torch.Tensor, place_model, names: dict
    ):
        self.table = table
        self.picture = picture
        place = table[["lat", "lon"]].astype(np.float32).copy()
        place["day"] = pd.to_datetime(table.day).dt.day_of_year.astype(np.float32)
        self.place = torch.from_numpy(place.to_numpy(np.float32)).cuda()
        self.known = ~self.place[:, :2].isnan().any(1)
        self.place_model = place_model.cuda()
        self.label = torch.from_numpy(table.label.to_numpy(np.int64)).cuda()
        self.truth = {"species": self.label}
        for level in LEVELS[1:]:
            # Even if the model doesn't cover the species of a bird, it may cover its genus or family.
            index = pd.Index(names[level]).get_indexer(table[level])
            self.truth[level] = torch.from_numpy(index).cuda()

    def scores(
        self, answer: Answer, rows: torch.Tensor, use_place: bool
    ) -> torch.Tensor:
        place = self.place[rows]
        if not use_place:
            place = torch.full_like(place, torch.nan)
        known = self.known[rows] & use_place
        with torch.no_grad():
            chance = self.place_model(place)
        return answer(self.picture[rows.cpu()].cuda().float(), chance, known)


def fit(answer: Answer, dev: Split, steps: int = 300) -> None:
    """Minimizes the cross-entropy on the validation set, using half of the samples with and half without the location."""
    optimiser = torch.optim.Adam(answer.parameters(), lr=0.03)
    pools = [
        torch.from_numpy(
            np.flatnonzero((dev.table["sample"] == s) & (dev.table.label >= 0))
        ).cuda()
        for s in SAMPLES
    ]
    for step in range(steps):
        for group in optimiser.param_groups:
            group["lr"] = 0.03 * (1 - step / steps)
        loss = 0
        for pool in pools:
            for use_place in (False, True):
                rows = pool[torch.randint(len(pool), (2048,), device="cuda")]
                loss = loss + F.cross_entropy(
                    dev.scores(answer, rows, use_place), dev.label[rows]
                )
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()


@torch.no_grad()
def outcome(
    answer: Answer, split: Split, use_place: bool, groups: dict
) -> pd.DataFrame:
    """For each photo and rank (species, genus, family): the best answer, its confidence, and whether it is correct."""
    found = []
    for rows in torch.arange(len(split.table), device="cuda").split(2048):
        chance = split.scores(answer, rows, use_place).softmax(-1)
        top = chance.topk(5, 1).indices
        own = {"top5": (top == split.label[rows][:, None]).any(1)}
        for level in LEVELS:
            summed = chance
            if level != "species":
                size = int(groups[level].max()) + 1
                summed = chance.new_zeros(len(rows), size).index_add_(
                    1, groups[level], chance
                )
            sure, best = summed.max(1)
            own[f"{level}_sure"] = sure
            own[f"{level}_best"] = best
            own[f"{level}_right"] = best == split.truth[level][rows]
        found.append(pd.DataFrame({k: v.cpu().numpy() for k, v in own.items()}))
    return pd.concat(found, ignore_index=True)


def threshold(sure: np.ndarray, right: np.ndarray, target: float) -> float:
    """The lowest threshold for which at least a fraction `target` of the answers above it is correct."""
    order = np.argsort(-sure)
    share = np.cumsum(right[order]) / np.arange(1, len(order) + 1)
    good = np.flatnonzero((share >= target) & (np.arange(len(order)) >= 30))
    return float(sure[order[good[-1]]]) if len(good) else 1.0


def choose(results: list[pd.DataFrame], target: float) -> list[float]:
    """Chooses a threshold for each rank. The threshold for the genus only considers photos for which no species is
    reported, and the one for the family only those for which no genus is reported either."""
    left = results
    chosen = []
    for level in LEVELS:
        cuts = [
            threshold(
                r[f"{level}_sure"].to_numpy(), r[f"{level}_right"].to_numpy(), target
            )
            for r in left
        ]
        chosen.append(max(cuts))
        left = [r[r[f"{level}_sure"] < chosen[-1]] for r in left]
    return chosen


def answers(result: pd.DataFrame, cuts: list[float]) -> dict:
    """How often beaker would report each rank with these thresholds, and how often these answers are correct."""
    out, left = {}, result
    for level, cut in zip(LEVELS, cuts, strict=True):
        named = left[left[f"{level}_sure"] >= cut]
        out[level] = {
            "named": round(len(named) / len(result), 4),
            "right": round(float(named[f"{level}_right"].mean()), 4)
            if len(named)
            else None,
        }
        left = left[left[f"{level}_sure"] < cut]
    out["only bird"] = round(len(left) / len(result), 4)
    return out


def scores(result: pd.DataFrame) -> dict:
    sure, right = result.species_sure.to_numpy(), result.species_right.to_numpy()
    bins = np.minimum((sure * 15).astype(int), 14)
    gap = sum(
        abs(sure[bins == b].mean() - right[bins == b].mean()) * (bins == b).mean()
        for b in np.unique(bins)
    )
    return {
        "photos": len(result),
        "top1": round(float(right.mean()), 4),
        "top5": round(float(result.top5.mean()), 4),
        "genus": round(float(result.genus_right.mean()), 4),
        "family": round(float(result.family_right.mean()), 4),
        "calibration_error": round(float(gap), 4),
    }


def region(lat: np.ndarray, lon: np.ndarray) -> pd.Series:
    """The part of the world for each location. These are rectangles on the map, so the borders are only approximate."""
    parts = {
        "North America": (lon < -50) & (lat >= 25),
        "Central and South America": lon < -30,
        "Europe": (lon < 45) & (lat >= 36),
        "Africa": lon < 52,
        "Asia": (lat > -10) & (lon < 150),
        "Oceania": lon >= 52,
    }
    names = list(parts)
    found = np.select(list(parts.values()), names, default="unknown")
    return pd.Series(pd.Categorical(found, categories=[*names, "unknown"]))


def slices(table: pd.DataFrame, species: pd.DataFrame) -> dict[str, pd.Series]:
    """Subgroups of the test photos, for example by how common the species is, or by the size of the bird."""
    known = species.reindex(table.label).reset_index(drop=True)
    table = table.reset_index(drop=True)
    bird = np.maximum(table.x1 - table.x0, table.y1 - table.y0)

    def cut(values, edges, unit):
        names = [f"{a}-{b} {unit}" for a, b in itertools.pairwise(edges[:-1])]
        names.append(f"{edges[-2]}+ {unit}")
        return pd.cut(values, [*edges[:-1], np.inf], right=False, labels=names)

    return {
        "observations of the species": cut(
            known.sightings, [30, 100, 300, 1000, 10000, None], "observations"
        ),
        "training photos of the species": cut(
            known.train_photos, [30, 50, 80, 130, None], "photos"
        ),
        "longer side of the bird": cut(bird, [0, 60, 120, 240, 480, None], "px"),
        "part of the world": region(table.lat.to_numpy(), table.lon.to_numpy()),
        "birds in the photo": cut(table.birds, [1, 2, 5, None], "birds"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--picture", type=Path, required=True)
    parser.add_argument("--place", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--dev-only",
        action="store_true",
        help="only use the validation set, not the test set",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    species = pd.read_parquet(args.data / "species.parquet").set_index("label")
    groups, names = {}, {}
    for level in LEVELS[1:]:
        index, names[level] = pd.factorize(species[level])
        groups[level] = torch.from_numpy(index).cuda()
    table = read(args.data)
    place_model = load_place(args.place)
    picture, side = load_picture(args.picture)
    picture.cuda()

    def split(name: str) -> Split:
        rows = table[table.split == name].reset_index(drop=True)
        cache = args.out / f"{name}-logits.pt"
        if not cache.exists():
            torch.save(predict(picture, args.data / "crops.bin", rows, side), cache)
        return Split(rows, torch.load(cache), place_model, names)

    dev = split("dev")
    answer = Answer().cuda()
    fit(answer, dev)
    fitted = {
        "temperature": [round(t, 4) for t in answer.log_temperature.exp().tolist()],
        "place_weight": [round(w, 4) for w in answer.weight.tolist()],
        "floor": answer.floor_logit.sigmoid().item(),
    }
    print(json.dumps(fitted), flush=True)
    report = {"fitted, for an unknown and a known place": fitted, "input": side}

    thresholds = {}
    for use_place in (False, True):
        result = outcome(answer, dev, use_place, groups)
        labelled = dev.table.label.to_numpy() >= 0
        parts = [result[(dev.table["sample"] == s).to_numpy()] for s in SAMPLES]
        name = "with place" if use_place else "without place"
        for target in TARGETS:
            thresholds[name, target] = choose(parts, target)
        report[f"dev, {name}"] = {
            s: scores(result[(dev.table["sample"] == s).to_numpy() & labelled])
            for s in SAMPLES
        }
    report["thresholds"] = {
        f"{target:.0%}, {name}": [round(c, 4) for c in cuts]
        for (name, target), cuts in thresholds.items()
    }
    torch.save(
        {"answer": answer.state_dict(), "thresholds": thresholds, "fitted": fitted},
        args.out / "answer.pt",
    )

    if not args.dev_only:
        test = split("test")
        kinds = slices(test.table, species)
        labelled = test.table.label.to_numpy() >= 0
        for use_place in (False, True):
            name = "with place" if use_place else "without place"
            result = outcome(answer, test, use_place, groups)
            result.assign(row=test.table.index).to_parquet(
                args.out / f"test-{'place' if use_place else 'plain'}.parquet"
            )
            entry = {}
            for s in SAMPLES:
                chosen = (test.table["sample"] == s).to_numpy()
                entry[s] = scores(result[chosen & labelled])
                entry[s]["answers"] = {
                    f"{target:.0%}": answers(result[chosen], thresholds[name, target])
                    for target in TARGETS
                }
                entry[s]["by"] = {
                    kind: {
                        str(k): scores(result[chosen & labelled & (values == k)])
                        for k in values.cat.categories
                        if (chosen & labelled & (values == k)).sum() >= 50
                    }
                    for kind, values in kinds.items()
                }
            chosen = (test.table["sample"] == "unlisted").to_numpy()
            entry["species without a label"] = {
                "photos": int(chosen.sum()),
                "answers": {
                    f"{target:.0%}": answers(result[chosen], thresholds[name, target])
                    for target in TARGETS
                },
            }
            report[f"test, {name}"] = entry
        test.table.to_parquet(args.out / "test-photos.parquet")
    text = json.dumps(report, indent=1)
    (args.out / "results.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
