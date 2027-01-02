# /// script
# requires-python = ">=3.12"
# dependencies = ["duckdb>=1.4", "httpx>=0.28", "polars>=1.30", "pyarrow"]
# ///
"""Choose new test photos of bird species that the species models don't cover, by people who have no photos in the validation
and test sets.

    uv run models/species/evaluation/new_photos.py find --taxa taxa.csv.gz --tables TABLES --out observations.parquet
    uv run models/species/evaluation/new_photos.py choose observations.parquet --tables TABLES --out photos.parquet \\
        --list models/species/evaluation/new-photos.csv

`find` asks the API of iNaturalist for all research-grade observations of these species with a location and an open license,
with at most one request per second. taxa.csv.gz is from https://inaturalist-open-data.s3.amazonaws.com. TABLES has the
tables from models/species/training/: `species.parquet` (the species of the models), `photos.parquet` (the photos of all sets, from table.py) and
`more-photos.parquet` (the additional training photos of the small model, from more.py).

`choose` draws the photos at random, and writes the input of models/species/training/pack.py. First come all photos by people who don't have
photos in the training set either, then one photo of every other person, and then their second and third ones. It doesn't look
at the photos.
"""

import argparse
import time
from collections import Counter
from pathlib import Path

import duckdb
import httpx
import polars as pl

API = "https://api.inaturalist.org/v2/observations"
FIELDS = (
    "(id:!t,created_at:!t,observed_on:!t,location:!t,public_positional_accuracy:!t,user:(id:!t),"
    "taxon:(id:!t,rank:!t,ancestor_ids:!t),photos:(id:!t,license_code:!t,url:!t))"
)
FREE = {"cc0": "CC0", "cc-by": "CC-BY", "cc-by-nc": "CC-BY-NC"}
PER_PAGE, SPECIES_PER_REQUEST = 200, 100
BIRDS = 3  # iNaturalist's taxon ID for birds (Aves)
# Some test sets of the detector are still sealed, and all of their photos from iNaturalist are from this year.
SEALED_YEAR = 2026
PER_OBSERVER, PER_SPECIES = 3, 10


def uncovered(taxa: Path, tables: Path) -> pl.DataFrame:
    """The bird species of iNaturalist that aren't in the models, neither by ID nor by name."""
    return duckdb.sql(f"""
        WITH taxon AS (
            SELECT taxon_id::INT AS id, ancestry, rank, name FROM read_csv('{taxa}', delim='\t', header=true,
                quote='', all_varchar=true) WHERE active = 'true'),
        above AS (
            SELECT id, unnest(string_split(ancestry, '/'))::INT AS above FROM taxon
            WHERE rank = 'species' AND ancestry LIKE '%/{BIRDS}/%'),
        known AS (SELECT species, scientific FROM '{tables / "species.parquet"}')
        SELECT s.id AS species, s.name AS scientific,
            coalesce(max(t.name) FILTER (t.rank = 'genus'), '') AS genus,
            coalesce(max(t.name) FILTER (t.rank = 'family'), '') AS family
        FROM taxon s JOIN above a USING (id) JOIN taxon t ON t.id = a.above
        WHERE s.id NOT IN (SELECT species FROM known) AND s.name NOT IN (SELECT scientific FROM known)
        GROUP BY ALL ORDER BY s.id
    """).pl()


def find(taxa: Path, tables: Path, out: Path) -> None:
    species = uncovered(taxa, tables)
    ids = species["species"].to_list()
    print(f"{len(ids)} species that the models don't cover", flush=True)
    wanted, rows, asked, last = set(ids), [], 0, 0.0
    with httpx.Client(headers={"User-Agent": "beaker-tools/0.1"}, timeout=60) as http:
        for start in range(0, len(ids), SPECIES_PER_REQUEST):
            above = 0
            while True:
                query = {
                    "taxon_id": ",".join(
                        map(str, ids[start : start + SPECIES_PER_REQUEST])
                    ),
                    "quality_grade": "research",
                    "photo_license": ",".join(FREE),
                    "geo": "true",
                    "order_by": "id",
                    "order": "asc",
                    "id_above": above,
                    "per_page": PER_PAGE,
                    "fields": FIELDS,
                }
                for attempt in range(6):
                    time.sleep(max(0.0, last + 1.1 * 2**attempt - time.monotonic()))
                    last, asked = time.monotonic(), asked + 1
                    answer = http.get(API, params=query)
                    if answer.status_code == 200:
                        break
                answer.raise_for_status()
                found = answer.json()["results"]
                for one in found:
                    photo = one["photos"][0] if one["photos"] else None
                    own = wanted.intersection(one["taxon"]["ancestor_ids"])
                    # Only the first photo of each observation, as in table.py
                    if not photo or photo["license_code"] not in FREE or len(own) != 1:
                        continue
                    if "inaturalist-open-data" not in photo["url"]:
                        continue
                    lat, lon = map(float, one["location"].split(","))
                    rows.append(
                        {
                            "photo": photo["id"],
                            "extension": photo["url"].rsplit(".", 1)[1],
                            "license": FREE[photo["license_code"]],
                            "species": own.pop(),
                            "observer": one["user"]["id"],
                            "lat": lat,
                            "lon": lon,
                            "accuracy": one["public_positional_accuracy"],
                            "day": one["observed_on"],
                            "created": one["created_at"][:10],
                        }
                    )
                if len(found) < PER_PAGE:
                    break
                above = found[-1]["id"]
            print(f"{start} {asked} requests, {len(rows)} photos", flush=True)
    table = pl.DataFrame(rows, infer_schema_length=None).with_columns(
        pl.col("day").str.to_date(strict=False), pl.col("created").str.to_date()
    )
    table.join(
        species.with_columns(pl.col("species").cast(pl.Int64)), on="species"
    ).write_parquet(out)


def choose(found: Path, tables: Path, seed: int, out: Path, listing: Path) -> None:
    columns = ["photo", "observer", "split"]
    ours = pl.concat(
        pl.read_parquet(tables / name, columns=columns)
        for name in ("photos.parquet", "more-photos.parquet")
    )
    tested = ours.filter(pl.col("split") != "train")["observer"].unique().to_list()
    trained = ours.filter(pl.col("split") == "train")["observer"].unique().to_list()
    table = (
        pl.read_parquet(found)
        .unique("photo", keep="none")
        .filter(
            pl.col("extension").is_in(["jpg", "jpeg", "png"]),
            pl.col("day").dt.year() < SEALED_YEAR,
            ~pl.col("observer").is_in(tested),
            ~pl.col("photo").is_in(ours["photo"].unique().to_list()),
        )
        .with_columns(in_training=pl.col("observer").is_in(trained))
        .sort("photo")
        .sample(fraction=1, shuffle=True, seed=seed)
        .with_columns(turn=pl.int_range(pl.len()).over("observer"))
        .sort("in_training", "turn", maintain_order=True)
    )
    print(f"{len(table)} photos by {table['observer'].n_unique()} people qualify")
    of_observer, of_species, chosen = Counter(), Counter(), []
    for k, (observer, species) in enumerate(table["observer", "species"].iter_rows()):
        if of_observer[observer] < PER_OBSERVER and of_species[species] < PER_SPECIES:
            of_observer[observer] += 1
            of_species[species] += 1
            chosen.append(k)
    table = table[chosen]
    # The columns that pack.py and compare.py expect. The label -1 stands for a species that the models don't cover.
    table.with_columns(
        sample=pl.lit("unlisted"), split=pl.lit("test"), label=pl.lit(-1, pl.Int32)
    ).drop("turn", "created", "scientific").write_parquet(out)
    names = ["photo", "extension", "license", "observer", "in_training"]
    table.select(*names, "species", "scientific").sort("photo").write_csv(listing)
    for name, part in (("all", table), ("new", table.filter(~pl.col("in_training")))):
        sizes = {c: part[c].n_unique() for c in ("observer", "species", "family")}
        print(name, len(part), "photos", sizes)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("find")
    one.add_argument("--taxa", type=Path, required=True)
    one.add_argument("--tables", type=Path, required=True)
    one.add_argument("--out", type=Path, required=True)
    two = commands.add_parser("choose")
    two.add_argument("found", type=Path)
    two.add_argument("--tables", type=Path, required=True)
    two.add_argument("--seed", type=int, default=0)
    two.add_argument("--out", type=Path, required=True)
    two.add_argument("--list", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "find":
        find(args.taxa, args.tables, args.out)
    else:
        choose(args.found, args.tables, args.seed, args.out, args.list)


if __name__ == "__main__":
    main()
