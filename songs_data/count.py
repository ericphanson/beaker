#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas>=2.2", "pyarrow>=17"]
# ///
"""Count for how many of beaker's species there are recordings, by source, license, continent and how common a species is.

    songs_data/count.py --folder DIR --species species.parquet

Needs the tables of collect.py in DIR, and the table of species_model/table.py with the number of observations on
iNaturalist of each species. Writes DIR/coverage.parquet with the number of recordings of each species.
"""

import argparse
import re
from pathlib import Path

import pandas as pd

FAMILIES = Path(__file__).parent.parent / "beaker/src/families.txt"
OPEN = ["cc0", "cc-by"]
GROUPS = {"cc0": "CC0", "cc-by": "CC BY", "cc-by-sa": "CC BY-SA"}
NAMES = {"cc-by-nc", "cc-by-nc-sa", "cc-by-nd", "cc-by-nc-nd"}


def stem(name: str) -> str:
    """The second word of a species without its ending, which changes with the gender of the genus."""
    word = name.split(" ")[1]
    return (
        re.sub(r"(us|um|a|is|e|er|ra|rum|os|on|i|ii|ae)$", "", word)
        if len(word) > 4
        else word
    )


def family_of_genus() -> dict[str, str]:
    family, out = "", {}
    for line in FAMILIES.read_text().splitlines():
        if "\t" in line:
            family = line.split("\t")[0]
        elif " " in line:
            out.setdefault(line.split(" ")[0], family)
    return out


class Matcher:
    """Finds beaker's name for a species that has another genus or another ending in the source."""

    def __init__(self, species: pd.DataFrame):
        self.names, self.family = set(species.scientific), family_of_genus()
        self.stems: dict[str, list[str]] = {}
        for name in species.scientific:
            self.stems.setdefault(stem(name), []).append(name)

    def table(self, names) -> dict[str, str]:
        names = {n for n in names if isinstance(n, str) and n.count(" ") == 1}
        out = {n: n for n in names & self.names}
        for name in names - self.names:
            # A species that the source has under beaker's name can't be meant by another name as well.
            same = [n for n in self.stems.get(stem(name), []) if n not in names]
            family = self.family.get(name.split(" ")[0])
            if family:
                same = [n for n in same if self.family[n.split(" ")[0]] == family]
            if len(same) == 1:
                out[name] = same[0]
        return out


def read(folder: Path, species: pd.DataFrame) -> pd.DataFrame:
    """The number of recordings for each species, source and license."""
    matcher, parts = Matcher(species), []
    inat = pd.read_parquet(folder / "inaturalist.parquet")
    inat = inat[(inat.what == "sounds") & (inat.name != "any")].merge(
        species[["taxon", "scientific"]], on="taxon", suffixes=("_", "")
    )
    parts.append(
        pd.DataFrame(
            {
                "source": "iNaturalist",
                "scientific": inat.scientific,
                "license": inat.name,
                "n": inat.observations,
            }
        )
    )
    for name in ("xeno-canto", "gbif", "commons"):
        file = folder / f"{name}.parquet"
        if not file.exists():
            print("missing:", file)
            continue
        table = pd.read_parquet(file, columns=["source", "scientific", "license"])
        if name == "commons":
            # The title and the categories of a file, in which beaker's names are searched
            words = table.scientific.map(
                lambda text: [
                    " ".join(p)
                    for p in re.findall(r"(?=\b([A-Z][a-z]+) ([a-z-]{3,})\b)", text)
                ]
            )
            known = matcher.names
            table["scientific"] = words.map(
                lambda found: next(
                    (w for w in found if w in known), next(iter(found), None)
                )
            )
        renamed = matcher.table(table.scientific.unique())
        direct = table.scientific.isin(matcher.names).mean()
        table["scientific"] = table.scientific.map(renamed)
        print(
            f"{name}: {len(table)} recordings, {direct:.1%} with beaker's name, {table.scientific.notna().mean():.1%} matched"
        )
        parts.append(
            table.dropna()
            .groupby(["source", "scientific", "license"])
            .size()
            .rename("n")
            .reset_index()
        )
    wabad = folder / "wabad.parquet"
    if wabad.exists():
        # One row for each voice that was marked. A recording counts once for each species.
        names = (
            pd.read_parquet(wabad, columns=["Species", "Recording"])
            .drop_duplicates()
            .Species
        )
        renamed = matcher.table(names.unique())
        found = names.map(renamed).dropna().value_counts()
        parts.append(
            pd.DataFrame(
                {
                    "source": "WABAD",
                    "scientific": found.index,
                    "license": "cc-by",
                    "n": found.values,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--species", type=Path, required=True)
    args = parser.parse_args()
    species = (
        pd.read_parquet(args.species)
        .rename(columns={"species": "taxon"})
        .sort_values("sightings", ascending=False)
    )
    found = read(args.folder, species)
    found.to_parquet(args.folder / "coverage.parquet")

    def share(names: set, of: pd.DataFrame) -> str:
        has = of.scientific.isin(names)
        return f"{has.sum():5d} {has.mean():4.0%}"

    def names(rows: pd.DataFrame, least: int = 1) -> set:
        total = rows.groupby("scientific").n.sum()
        return set(total[total >= least].index)

    is_open = found.license.isin(OPEN)
    print(f"\nBy source and license: recordings, species of {len(species)}")
    for source in found.source.unique():
        mine = found[found.source == source]
        line = f"{source:32s}"
        for licenses in (["cc0"], ["cc-by"], OPEN, ["cc-by-sa"], list(NAMES)):
            rows = mine[mine.license.isin(licenses)]
            line += f" | {rows.n.sum():7d} {rows.scientific.nunique():5d}"
        print(line)
    print("  columns: CC0 | CC BY | both | CC BY-SA | NC or ND")

    sets = {
        "iNaturalist, open": names(found[is_open & (found.source == "iNaturalist")]),
        "others, open": names(found[is_open & (found.source != "iNaturalist")]),
        "all, open": names(found[is_open]),
        "all, open, 3 or more": names(found[is_open], 3),
        "all, open, 10 or more": names(found[is_open], 10),
        "open or BY-SA": names(found[is_open | (found.license == "cc-by-sa")]),
        "any license": names(found[found.license != "other"]),
    }
    print("\nSpecies with at least one recording, by how often a species is observed")
    for name, which in sets.items():
        line = f"{name:24s}"
        for top in (100, 500, 1000, 2000, len(species)):
            line += f" | {share(which, species.head(top))}"
        seen = (
            species.sightings[species.scientific.isin(which)].sum()
            / species.sightings.sum()
        )
        print(line + f" | {seen:.1%} of observations")

    inat = pd.read_parquet(args.folder / "inaturalist.parquet")
    places = inat[inat.what == "continent"].merge(
        species[["taxon", "scientific"]], on="taxon", suffixes=("_", "")
    )
    total = places.groupby("taxon").observations.transform("sum")
    places = places[places.observations >= 0.05 * total]
    print(
        "\nBy continent: species, then with 1 open recording, 3, and observations covered"
    )
    for name, group in places.groupby("name"):
        known = group.scientific.isin(sets["all, open"])
        print(f"{name:14s} {len(group):5d} | {share(sets['all, open'], group)} | {share(sets['all, open, 3 or more'], group)} | "
              f"{share(sets['any license'], group)} | {group.observations[known].sum() / group.observations.sum():.1%}")  # fmt: skip
    missing = species[~species.scientific.isin(sets["all, open"])]
    print(
        "\nMost observed without an open recording:",
        ", ".join(
            f"{s.english} ({s.sightings})" for s in missing.head(25).itertuples()
        ),
    )


if __name__ == "__main__":
    main()
