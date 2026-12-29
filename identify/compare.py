"""Compare two species models photo by photo, as the ONNX files that beaker uses.

    python compare.py run bird-species.onnx --data DIR --split dev --out present.parquet
    python compare.py thresholds other-thresholds.onnx --answers new.parquet --out other.parquet
    python compare.py report --present present.parquet --new new.parquet --out compare.json

`run` identifies the bird in each crop from pack.py twice, without and with the location. It accepts the files for browsers as
well, which take one bird at a time. `thresholds` applies other thresholds to the same answers. `report` computes the criteria
of evaluation/PLAN-smaller-models.md. The intervals contain 95% of 2,000 random samples of observers.
"""

import argparse
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import pandas as pd
import torch
from data import as_run, loader, read

LEVELS = ("species", "genus", "family")
KINDS = ("plain", "place")
TARGETS = (90, 95, 98)
RARE = 100
# Files for browsers have a fixed batch size of one, and stand for an unknown location with this number instead of NaN.
UNKNOWN = -9999
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Files for browsers identify this many birds at a time. On the CPU, each gets one thread.
THREADS = 6 if DEVICE == "cuda" else len(os.sched_getaffinity(0))


def answer_all(
    session: onnxruntime.InferenceSession, photos: np.ndarray, place: np.ndarray
) -> np.ndarray:
    if session.get_inputs()[0].shape[0] != 1:
        return session.run(None, {"photo": photos, "place": place})[0]
    place = np.where(np.isnan(place), np.float32(UNKNOWN), place)
    feeds = (
        {"photo": photos[k : k + 1], "place": place[k : k + 1]}
        for k in range(len(photos))
    )
    with ThreadPoolExecutor(THREADS) as pool:
        return np.concatenate(
            [a[0] for a in pool.map(lambda f: session.run(None, f), feeds)]
        )


def add_ranks(result: pd.DataFrame, facts: dict, kind: str, prefix: str = "") -> None:
    """The rank of the name that beaker reports with each setting of `--accuracy`."""
    for target in TARGETS:
        key = f"beaker.thresholds_{target}" + ("_place" if kind == "place" else "")
        cuts = [float(cut) for cut in facts[key].split(",")]
        rank = np.full(len(result), "bird", dtype=object)
        for level, cut in reversed(list(zip(LEVELS, cuts, strict=True))):
            rank = np.where(result[f"{prefix}{level}_sure"] >= cut, level, rank)
        result[f"{prefix}rank_{target}"] = rank


def run(file: Path, data: Path, split: str, out: Path, batch: int) -> None:
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    options = onnxruntime.SessionOptions()
    if DEVICE == "cpu":
        options.intra_op_num_threads = 1
    session = onnxruntime.InferenceSession(file, options, providers=providers)
    facts = session.get_modelmeta().custom_metadata_map
    side = int(facts["beaker.input_size"])
    names = [line.split("\t") for line in facts["beaker.species"].split("\n")]
    family = np.array([name[2] for name in names])
    genus = np.array([name[0].split(" ")[0] for name in names])
    table = read(data)
    table = table[table.split == split].reset_index(drop=True)
    species = pd.read_parquet(data / "species.parquet").set_index("label")
    assert [n[0] for n in names] == species.scientific.sort_index().to_list()
    place = table[["lat", "lon"]].astype(np.float32)
    place["day"] = pd.to_datetime(table.day).dt.day_of_year.astype(np.float32)
    place = place.to_numpy(np.float32)
    own = table[["photo", "sample", "observer", "label"]].copy()
    own["rare"] = species.sightings.reindex(table.label).to_numpy() < RARE
    groups = {"genus": pd.factorize(genus), "family": pd.factorize(family)}
    rows = np.array_split(np.arange(len(table)), math.ceil(len(table) / batch))
    found = {kind: [] for kind in KINDS}
    for (photos, _), chosen in zip(
        loader(data / "crops.bin", table, rows, 14), rows, strict=True
    ):
        photos = as_run(photos.to(DEVICE), side).cpu().numpy()
        for kind in KINDS:
            where = (
                place[chosen]
                if kind == "place"
                else np.full_like(place[chosen], np.nan)
            )
            chance = torch.from_numpy(answer_all(session, photos, where))
            chance = chance.to(DEVICE)
            top = chance.topk(5, 1)
            answer = {
                "species_sure": top.values[:, 0],
                "species_best": top.indices[:, 0],
            }
            truth = torch.from_numpy(table.label.to_numpy(np.int64)[chosen]).to(DEVICE)
            answer["top5"] = (top.indices == truth[:, None]).any(1)
            for level, (index, _) in groups.items():
                summed = chance.new_zeros(len(chosen), index.max() + 1)
                summed.index_add_(1, torch.from_numpy(index).to(DEVICE), chance)
                answer[f"{level}_sure"], answer[f"{level}_best"] = summed.max(1)
            found[kind].append(
                pd.DataFrame({k: v.cpu().numpy() for k, v in answer.items()})
            )
    for kind in KINDS:
        result = pd.concat(found[kind], ignore_index=True)
        result["species_right"] = result.species_best == own.label
        for level, (_, values) in groups.items():
            result[f"{level}_right"] = values[result[f"{level}_best"]] == table[level]
        add_ranks(result, facts, kind)
        own = own.join(result.add_prefix(f"{kind}_"))
    own.to_parquet(out)
    print(
        out,
        len(own),
        {k: round(float(own[f"{k}_species_right"].mean()), 4) for k in KINDS},
    )


def use_thresholds(file: Path, answers: Path, out: Path) -> None:
    """Applies the thresholds of a file to the answers of another one with the same weights."""
    facts = {p.key: p.value for p in onnx.load(file).metadata_props}
    result = pd.read_parquet(answers)
    for kind in KINDS:
        add_ranks(result, facts, kind, f"{kind}_")
    result.to_parquet(out)


def interval(who: np.ndarray, top: list, bottom: list) -> list[float]:
    """The interval for sum(top[0]) / sum(bottom[0]) - sum(top[1]) / sum(bottom[1]), for random samples of observers."""
    index, people = pd.factorize(who)
    sums = [np.bincount(index, v, len(people)) for v in (*top, *bottom)]
    dice = np.random.default_rng(0)
    values = []
    for _ in range(2000):
        picked = np.bincount(
            dice.integers(0, len(people), len(people)), minlength=len(people)
        )
        a, b, n, m = (float(picked @ s) for s in sums)
        values.append(a / n - b / m)
    return [round(100 * float(v), 2) for v in np.percentile(values, [2.5, 97.5])]


def change(who, new, present, new_of=None, present_of=None) -> dict:
    """The percentages of both models, and the difference in points."""
    ones = np.ones(len(who))
    n, m = (ones if v is None else np.asarray(v, float) for v in (new_of, present_of))
    a, b = np.asarray(new, float) * n, np.asarray(present, float) * m
    rates = [100 * a.sum() / n.sum(), 100 * b.sum() / m.sum()]
    return {
        "photos": len(who),
        "present": round(rates[1], 2),
        "new": round(rates[0], 2),
        "change": round(rates[0] - rates[1], 2),
        "interval": interval(np.asarray(who), [a, b], [n, m]),
    }


def report(
    present: Path,
    new: Path,
    strangers: Path | None,
    left_out: Path | None,
    out: Path | None,
) -> None:
    a, b = pd.read_parquet(new), pd.read_parquet(present)
    assert (a.photo == b.photo).all() and (a["sample"] == b["sample"]).all()
    if left_out:
        gone = a.photo.isin(pd.read_csv(left_out).photo)
        a, b = (t[~gone].reset_index(drop=True) for t in (a, b))
    found = {}
    listed = (a.label >= 0).to_numpy()
    for kind in KINDS:
        name = "with location" if kind == "place" else "without location"
        for sample in ("natural", "balanced"):
            if not (a["sample"] == sample).any():
                continue
            rows = (a["sample"] == sample).to_numpy() & listed
            for level in ("species", "genus", "family"):
                own = change(
                    a.observer[rows],
                    *(t[f"{kind}_{level}_right"][rows] for t in (a, b)),
                )
                found[f"{level} right, {sample}, {name}"] = own
            if sample == "balanced":
                few = rows & a.rare.to_numpy()
                own = change(
                    a.observer[few], *(t[f"{kind}_species_right"][few] for t in (a, b))
                )
                found[f"species right, rare, {name}"] = own
            rows = (a["sample"] == sample).to_numpy()
            for target in TARGETS:
                sure = [(t[f"{kind}_rank_{target}"][rows] == "species") for t in (a, b)]
                wrong = [~t[f"{kind}_species_right"][rows] for t in (a, b)]
                own = change(a.observer[rows], *wrong, *sure)
                found[f"wrong species names at {target}%, {sample}, {name}"] = own
                own = change(a.observer[rows], *sure)
                found[f"gets a species at {target}%, {sample}, {name}"] = own
        parts = {"unlisted": (a["sample"] == "unlisted").to_numpy()}
        if strangers:
            known = set(pd.read_parquet(strangers, columns=["observer"]).observer)
            parts["unlisted, new observers"] = (
                parts["unlisted"] & ~a.observer.isin(known).to_numpy()
            )
        for part, rows in parts.items():
            for target in TARGETS if rows.any() else ():
                sure = [(t[f"{kind}_rank_{target}"][rows] == "species") for t in (a, b)]
                found[f"gets a species at {target}%, {part}, {name}"] = change(
                    a.observer[rows], *sure
                )
                # Every species name is wrong here, but the genus or the family can be right.
                wrong = [
                    (t[f"{kind}_rank_{target}"] == level) & ~t[f"{kind}_{level}_right"]
                    for t in (a, b)
                    for level in LEVELS
                ]
                wrong = [np.any([w[rows] for w in wrong[k : k + 3]], 0) for k in (0, 3)]
                found[f"gets a wrong name at {target}%, {part}, {name}"] = change(
                    a.observer[rows], *wrong
                )
    for key, value in found.items():
        print(
            f"{key}: {value['present']} -> {value['new']}  {value['change']:+} {value['interval']} ({value['photos']})"
        )
    if out:
        out.write_text(json.dumps(found, indent=1) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("run")
    one.add_argument("file", type=Path)
    one.add_argument("--data", type=Path, required=True)
    one.add_argument("--split", required=True, choices=["dev", "test"])
    one.add_argument("--out", type=Path, required=True)
    one.add_argument("--batch", type=int, default=64)
    three = commands.add_parser("thresholds")
    three.add_argument("file", type=Path)
    three.add_argument("--answers", type=Path, required=True)
    three.add_argument("--out", type=Path, required=True)
    two = commands.add_parser("report")
    two.add_argument("--present", type=Path, required=True)
    two.add_argument("--new", type=Path, required=True)
    two.add_argument(
        "--known", type=Path, help="photos of the other sets, to find new observers"
    )
    two.add_argument("--left-out", type=Path, help="CSV file with photos to ignore")
    two.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        run(args.file, args.data, args.split, args.out, args.batch)
    elif args.command == "thresholds":
        use_thresholds(args.file, args.answers, args.out)
    else:
        report(args.present, args.new, args.known, args.left_out, args.out)


if __name__ == "__main__":
    main()
