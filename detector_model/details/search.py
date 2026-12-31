"""List photos of iNaturalist whose description names something that few birds of a random draw do: the columns of
joints/described.py, and in `wanted` what the words are about.

    python search.py --species SPECIES.parquet --out rare.parquet

The labels come from looking at the photos, not from these words.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1] / "joints"))
from described import search

WORDS = {
    "singing": ["singing", "cantando", "chantant", "singend", "in song"],
    "sleeping": ["sleeping", "asleep", "napping", "durmiendo", "dormido", "roosting"],
    "preening": ["preening", "grooming", "acicalando", "acicalándose"],
    "eating": ["eating", "feeding on", "comiendo", "with prey", "with a fish"],
    "carrying": ["nesting material", "nest material", "carrying", "in its beak"],
    "landing": ["landing", "taking off", "take off", "taking flight", "aterrizando"],
    "swimming": ["swimming", "nadando", "paddling"],
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--species", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    family = pd.read_parquet(args.species).set_index("species").family.to_dict()
    parts = [search(words, family, 10).assign(wanted=k) for k, words in WORDS.items()]
    table = pd.concat(parts).drop_duplicates("photo")
    table.to_parquet(args.out, index=False)
    print(table.groupby("wanted").agg({"photo": "size", "observer": "nunique"}))


if __name__ == "__main__":
    main()
