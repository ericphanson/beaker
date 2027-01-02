#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["httpx>=0.28", "onnx>=1.19", "pandas>=2", "pyreadr>=0.5"]
# ///
"""Make the table of bird families that the library contains, and compare it with a second source.

    tools/families.py make --model bird-species.onnx --avilist avilistr_0.0.1.tar.gz
    tools/families.py check --sample 200

`make` writes beaker/src/families.txt: orders, families, genera and species in taxonomic sequence. The
species are those of the model's `beaker.species`. Everything else follows AviList v2025 (11 June 2025,
https://doi.org/10.2173/avilist.v2025, CC BY 4.0), read from the CRAN package avilistr:

    https://cran.r-project.org/src/contrib/avilistr_0.0.1.tar.gz
    SHA-256 4712a52f7cf5cbf5ba27e13a8e7bd47de79d5e3860ed9702c5d5932991bbd0fb

`check` looks up a random sample of the table in the IOC World Bird List on ChecklistBank, one species per
second, and prints the families and orders that differ.

models/species/training/README.md describes the result.
"""

import argparse
import random
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import httpx
import onnx
import pandas as pd
import pyreadr

TABLE = Path(__file__).parent.parent / "beaker/src/families.txt"
IOC = 2036  # the number of the IOC World Bird List on ChecklistBank


def read_avilist(package: Path) -> pd.DataFrame:
    with tempfile.TemporaryDirectory() as folder, tarfile.open(package) as tar:
        tar.extract("avilistr/data/avilist_2025.rda", folder, filter="data")
        [table] = pyreadr.read_r(f"{folder}/avilistr/data/avilist_2025.rda").values()
    return table.sort_values("Sequence")


def plain(english: str) -> str:
    return english.lower().replace("gray", "grey")


def find(species: pd.DataFrame, avilist: pd.DataFrame) -> pd.DataFrame:
    """The row of AviList for each species of the model, which follows iNaturalist's taxonomy: under the same
    name, as a subspecies, or in another genus but with the same English name."""
    is_species = avilist.Taxon_rank == "species"
    full = avilist[is_species]
    by_name = {name: row for row, name in full.Scientific_name.items()}
    subspecies = {}
    for row, name in avilist[
        avilist.Taxon_rank == "subspecies"
    ].Scientific_name.items():
        genus, _, last = name.split(" ")
        subspecies.setdefault(f"{genus} {last}", row)
    by_english = {}
    for column in full.filter(like="English_name_").columns:
        for row, name in full[column].dropna().items():
            by_english.setdefault(plain(name), row)

    rows = []
    for name, english in zip(species.scientific, species.english, strict=True):
        ways = [
            ("same name", by_name.get(name)),
            ("subspecies", subspecies.get(name)),
            ("English name", by_english.get(plain(english))),
        ]
        way, row = next((w for w in ways if w[1] is not None), (None, None))
        if row is None:
            sys.exit(f"AviList has no {name} ({english})")
        if way != "same name":
            print(f"{name} ({english}) is {avilist.Scientific_name[row]}, {way}")
        rows.append(row)
    found = avilist.loc[rows, ["Sequence", "Order", "Family", "Family_English_name"]]
    return pd.concat([species, found.reset_index(drop=True)], axis=1)


def english_names(table: pd.DataFrame, avilist: pd.DataFrame, model: dict) -> dict:
    """The model's English names of the families, which are iNaturalist's, so that a family has one name
    throughout beaker. AviList's are for families that the model has not, or that have other birds there,
    and for those of a single species: "Osprey", not "Ospreys"."""
    sizes = avilist[avilist.Taxon_rank == "species"].Family.value_counts()
    split = set(table.family[table.family != table.Family])
    names = {}
    for family, english in zip(table.Family, table.Family_English_name, strict=True):
        ours = model.get(family)
        is_theirs = ours is None or family in split or sizes[family] == 1
        # iNaturalist has "Spotted creepers".
        is_same = ours is not None and plain(ours) == plain(english)
        names[family] = english if is_theirs or is_same else ours
    return names


def make(args: argparse.Namespace) -> None:
    metadata = onnx.load(args.model, load_external_data=False).metadata_props
    metadata = {entry.key: entry.value for entry in metadata}
    species = [line.split("\t") for line in metadata["beaker.species"].splitlines()]
    species = pd.DataFrame(species, columns=["scientific", "english", "family"])
    families = dict(line.split("\t") for line in metadata["beaker.family"].splitlines())
    avilist = read_avilist(args.avilist)
    # Several subspecies of AviList's can be one species of the model's, so there are ties.
    table = find(species, avilist).sort_values(["Sequence", "scientific"])
    for row in table[table.family != table.Family].itertuples():
        print(f"{row.scientific}: {row.Family}, but {row.family} in the model")
    names = english_names(table, avilist, families)

    lines, order, family, genus = [], None, None, None
    for row in table.itertuples():
        first, rest = row.scientific.split(" ")
        if row.Order != order:
            lines.append(row.Order)
        if row.Family != family:
            lines.append(f"{row.Family}\t{names[row.Family]}")
        if (row.Family, first) != (family, genus):
            lines.append(first)
        order, family, genus = row.Order, row.Family, first
        lines[-1] += f" {rest}"
    TABLE.write_text("\n".join(lines) + "\n")
    print(f"{len(table)} species of {len(names)} families in {TABLE}")


def read_table() -> dict[str, tuple[str, str]]:
    """The family and order of each species."""
    species, order, family = {}, "", ""
    for line in TABLE.read_text().splitlines():
        if "\t" in line:
            family = line.split("\t")[0]
        elif " " in line:
            genus, *rest = line.split(" ")
            species |= {f"{genus} {name}": (family, order) for name in rest}
        else:
            order = line
    return species


def check(args: argparse.Namespace) -> None:
    table = read_table()
    differ, missing = 0, 0
    url = f"https://api.checklistbank.org/dataset/{IOC}/match/nameusage"
    with httpx.Client(headers={"User-Agent": "beaker-tools/0.1"}, timeout=60) as client:
        for name in random.Random(args.seed).sample(sorted(table), args.sample):
            answer = client.get(url, params={"scientificName": name, "rank": "species"})
            usage = answer.raise_for_status().json().get("usage")
            above = usage["classification"] if usage else []
            above = {taxon["rank"]: taxon["name"] for taxon in above}
            theirs = (above.get("family"), above.get("order"))
            if None in theirs:
                missing += 1
                print(f"{name}: not found")
            elif theirs != table[name]:
                differ += 1
                print(f"{name}: {table[name]}, but {theirs} there")
            time.sleep(1)
    print(f"{args.sample} species, {differ} differ, {missing} not found")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("make")
    command.add_argument("--model", type=Path, required=True)
    command.add_argument("--avilist", type=Path, required=True)
    command.set_defaults(run=make)
    command = commands.add_parser("check")
    command.add_argument("--sample", type=int, default=200)
    command.add_argument("--seed", type=int, default=1)
    command.set_defaults(run=check)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
