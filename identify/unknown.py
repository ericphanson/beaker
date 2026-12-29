"""Raise the confidence thresholds of a model, so that it names birds of unknown species no more often than another model.

    python unknown.py --data DIR --present EVAL --present-place place.pth --new COARSE --new-place COARSE/place.pth \\
        --out COARSE/answer-raised.pt

EVAL and COARSE are output directories of evaluate.py. The validation set has hardly any photos of species that the model
doesn't cover, so we simulate them: we remove the species of each validation photo from the list of answers. Any species that
is reported for the photo is then wrong. A threshold for the species is raised until this happens at most as often as with
the present model at its own threshold, for the natural and for the balanced photos. The thresholds for the genus and the
family are chosen again as in evaluate.py, for the photos that are left. No threshold for the species is lowered.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from data import read
from evaluate import LEVELS, SAMPLES, TARGETS, Split, outcome, threshold
from model import Answer, load_place


@torch.no_grad()
def without_own_species(answer: Answer, split: Split, use_place: bool) -> np.ndarray:
    """The confidence of the best answer if the species of the photo is not in the list."""
    found = []
    for rows in torch.arange(len(split.table), device="cuda").split(2048):
        logits = split.scores(answer, rows, use_place)
        known = split.label[rows] >= 0
        logits[known.nonzero()[:, 0], split.label[rows][known]] = -torch.inf
        found.append(logits.softmax(-1).amax(1))
    return torch.cat(found).cpu().numpy()


def lowest(sure: np.ndarray, share: float) -> float:
    """The lowest threshold that at most this fraction of the photos reaches."""
    count = int(share * len(sure))
    return float(np.nextafter(np.sort(sure)[::-1][count], np.float32(2)))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    names = ("data", "present", "present-place", "new", "new-place", "out")
    for name in names:
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()

    species = pd.read_parquet(args.data / "species.parquet").set_index("label")
    groups, labels = {}, {}
    for level in LEVELS[1:]:
        index, labels[level] = pd.factorize(species[level])
        groups[level] = torch.from_numpy(index).cuda()
    table = read(args.data)
    table = table[table.split == "dev"].reset_index(drop=True)
    parts = {s: (table["sample"] == s).to_numpy() for s in SAMPLES}

    def load(folder: Path, place: Path):
        saved = torch.load(folder / "answer.pt", weights_only=False)
        answer = Answer()
        answer.load_state_dict(saved["answer"])
        logits = torch.load(folder / "dev-logits.pt")
        return saved, answer.cuda(), Split(table, logits, load_place(place), labels)

    models = [
        load(args.present, args.present_place),
        load(args.new, args.new_place),
    ]
    saved, report = models[1][0], {}
    for use_place in (False, True):
        name = "with place" if use_place else "without place"
        sure = [without_own_species(a, s, use_place) for _, a, s in models]
        seen = [outcome(a, s, use_place, groups) for _, a, s in models]
        for target in TARGETS:
            old, first = (m[0]["thresholds"][name, target] for m in models)
            cut = first[0]
            for rows in parts.values():
                cut = max(cut, lowest(sure[1][rows], (sure[0][rows] >= old[0]).mean()))
            cuts, left = [cut], [seen[1][rows] for rows in parts.values()]
            for level, before in zip(LEVELS[1:], LEVELS[:-1], strict=True):
                left = [r[r[f"{before}_sure"] < cuts[-1]] for r in left]
                cuts.append(
                    max(
                        threshold(
                            r[f"{level}_sure"].to_numpy(),
                            r[f"{level}_right"].to_numpy(),
                            target,
                        )
                        for r in left
                    )
                )
            saved["thresholds"][name, target] = cuts
            entry = {"before": first, "after": cuts}
            for sample, rows in parts.items():
                for kind, k, c in (
                    ("present", 0, old[0]),
                    ("before", 1, first[0]),
                    ("after", 1, cut),
                ):
                    named = (seen[k].species_sure.to_numpy() >= c) & rows
                    entry[f"{sample}, {kind}"] = {
                        "unknown species named": 100 * (sure[k][rows] >= c).mean(),
                        "named": 100 * named.sum() / rows.sum(),
                        "wrong": 100 * (1 - seen[k].species_right[named].mean()),
                    }
            report[f"{target:.0%}, {name}"] = entry
    torch.save(saved, args.out)
    text = json.dumps(report, indent=1, default=lambda v: round(float(v), 4))
    args.out.with_suffix(".json").write_text(text + "\n")
    for key, entry in report.items():
        print(
            key, [[round(float(c), 4) for c in entry[k]] for k in ("before", "after")]
        )
        for sample in SAMPLES:
            for kind in ("present", "before", "after"):
                values = entry[f"{sample}, {kind}"]
                print(
                    f"  {sample:9} {kind:8}",
                    {k: round(float(v), 2) for k, v in values.items()},
                )


if __name__ == "__main__":
    main()
