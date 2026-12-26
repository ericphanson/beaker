"""Replace the English names that table.py found by those that iNaturalist shows by default.

    python names.py --data data

The list that comes with the taxonomy has all English names of a bird without saying which is the
usual one: its first for Accipiter gentilis is "Gos". This asks iNaturalist's API, 30 species and one
second at a time, and rewrites `english` in species.parquet and groups.parquet.
"""

import argparse
import itertools
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

API = "https://api.inaturalist.org/v1/taxa/{}?locale=en"


def ask(ids: tuple[int, ...]) -> list[dict]:
    request = urllib.request.Request(
        API.format(",".join(map(str, ids))), headers={"User-Agent": "beaker-tools/0.1"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)["results"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    species = pd.read_parquet(args.data / "species.parquet")
    names = {}
    for ids in itertools.batched(species.species, 30):
        for taxon in ask(ids):
            names[taxon["id"]] = taxon.get("preferred_common_name")
            for above in taxon.get("ancestors", []):
                names[above["rank"], above["name"]] = above.get("preferred_common_name")
        time.sleep(1)

    def rename(file: str, table: pd.DataFrame, keys: list) -> None:
        new = [
            names.get(key) or old for key, old in zip(keys, table.english, strict=True)
        ]
        changed = [f"{a or '-'} > {b}" for a, b in zip(table.english, new) if a != b]
        missing = sum(key not in names for key in keys)
        print(f"{file}: {len(changed)} of {len(table)} changed, {missing} not found")
        print(*changed, sep="\n")
        table.assign(english=new).to_parquet(args.data / file, index=False)

    rename("species.parquet", species, list(species.species))
    groups = pd.read_parquet(args.data / "groups.parquet")
    rename(
        "groups.parquet", groups, list(zip(groups["rank"], groups.name, strict=True))
    )


if __name__ == "__main__":
    main()
