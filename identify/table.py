"""Select species and photos from the iNaturalist open data tables.

    python table.py --tables DIR --out DIR

The --tables directory has to contain taxa.csv.gz, observations.csv.gz and photos.csv.gz from
https://inaturalist-open-data.s3.amazonaws.com and VernacularNames-english.csv from
https://www.inaturalist.org/taxa/inaturalist-taxonomy.dwca.zip. The script writes:

  species.parquet    one row per species, sorted by family, genus and scientific name
  groups.parquet     the genera and families of these species, with English names
  photos.parquet     the selected photos, with their `split` and `sample` (see below)
  sightings.parquet  location, date and split of every research-grade observation of these species

The data is split by observer, so no observer is in more than one split. There are three samples:

  balanced  about the same number of photos for every species, from as many observers, places and months as possible
  natural   a random sample of all photos, so common species dominate. It also contains species that the model does not
            cover, which have the label -1
  unlisted  a few photos of every species that the model does not cover, to test what happens with unknown species
"""

import argparse
import threading
import time
from pathlib import Path

import duckdb

BIRDS = 3  # iNaturalist's taxon ID for birds (Aves)
FREE = "('CC0', 'CC-BY', 'CC-BY-NC')"
# For each of the two connections that read the large tables.
LIMITS = {"memory_limit": "8GB"}
# Percentage of the observers in each split. The others are in the training set.
TEST, DEV = 12, 6


def read(path: Path) -> str:
    return f"read_csv('{path}', delim='\t', header=true, quote='', all_varchar=true)"


def taxa(db: duckdb.DuckDBPyConnection, tables: Path) -> None:
    """Creates the table `bird`, which maps every bird taxon, including subspecies, to its species, genus and family."""
    db.execute(f"""
        CREATE TABLE taxon AS SELECT taxon_id::INT AS id, ancestry, rank, name, active = 'true' AS active
        FROM {read(tables / "taxa.csv.gz")}
        WHERE ancestry LIKE '%/{BIRDS}/%';
        CREATE TABLE above AS
        SELECT id, unnest(string_split(ancestry, '/'))::INT AS ancestor FROM taxon
        UNION ALL SELECT id, id FROM taxon;
        CREATE TABLE bird AS
        SELECT a.id,
            max(t.id) FILTER (t.rank = 'species') AS species,
            max(t.name) FILTER (t.rank = 'species') AS scientific,
            max(t.name) FILTER (t.rank = 'genus') AS genus,
            max(t.name) FILTER (t.rank = 'family') AS family
        FROM above a JOIN taxon t ON t.id = a.ancestor
        GROUP BY a.id HAVING species IS NOT NULL;
        CREATE TABLE english AS
        SELECT id::INT AS id, arg_min(vernacularName, n) AS english FROM (
            SELECT *, row_number() OVER () AS n
            FROM read_csv('{tables / "VernacularNames-english.csv"}', header=true, all_varchar=true)
        ) GROUP BY id;
    """)


def scan(tables: Path, work: Path, taxa_file: Path) -> None:
    """Extracts the rows and columns we need from the two large tables, in parallel. A gzip file can only be read by one
    thread, so this uses two CPU cores."""

    def observations():
        duckdb.connect(config=LIMITS).execute(f"""
            COPY (
                SELECT observation_uuid::UUID AS uuid, observer_id::INT AS observer, b.species,
                    latitude::FLOAT AS lat, longitude::FLOAT AS lon,
                    try_cast(observed_on AS DATE) AS day, positional_accuracy::FLOAT AS accuracy
                FROM {read(tables / "observations.csv.gz")} o
                JOIN '{taxa_file}' b ON b.id = try_cast(o.taxon_id AS INT)
                WHERE quality_grade = 'research'
            ) TO '{work / "observations.parquet"}'
        """)

    def photos():
        duckdb.connect(config=LIMITS).execute(f"""
            COPY (
                SELECT observation_uuid::UUID AS uuid, photo_id::BIGINT AS photo, extension,
                    license, width::INT AS width, height::INT AS height
                FROM {read(tables / "photos.csv.gz")}
                WHERE position = '0' AND license IN {FREE}
            ) TO '{work / "photos.parquet"}'
        """)

    threads = [threading.Thread(target=job) for job in (observations, photos)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--least",
        type=int,
        default=30,
        help="minimum number of training photos for a species to be included",
    )
    parser.add_argument(
        "--train",
        type=int,
        default=130,
        help="maximum number of training photos per species",
    )
    parser.add_argument(
        "--dev",
        type=int,
        default=6,
        help="maximum number of validation photos per species in the balanced sample",
    )
    parser.add_argument(
        "--test",
        type=int,
        default=10,
        help="maximum number of test photos per species in the balanced sample",
    )
    parser.add_argument(
        "--natural",
        type=int,
        default=20000,
        help="number of photos per split in the natural sample",
    )
    parser.add_argument(
        "--unlisted",
        type=int,
        default=3,
        help="maximum number of photos per species in the unlisted sample",
    )
    args = parser.parse_args()
    work = args.out / "work"
    work.mkdir(parents=True, exist_ok=True)

    started = time.time()
    db = duckdb.connect(str(work / "table.db"))
    if not (work / "bird.parquet").exists():
        taxa(db, args.tables)
        db.execute(f"COPY bird TO '{work / 'bird.parquet'}'")
    if not (work / "photos.parquet").exists():
        scan(args.tables, work, work / "bird.parquet")
    print(f"tables read after {time.time() - started:.0f} s", flush=True)

    db.execute(f"""
        SELECT setseed(0.5);
        CREATE OR REPLACE TABLE sighting AS
        SELECT *, CASE WHEN bucket < {TEST} THEN 'test' WHEN bucket < {TEST + DEV} THEN 'dev'
            ELSE 'train' END AS split
        FROM (SELECT *, hash(observer) % 100 AS bucket FROM '{work / "observations.parquet"}');
        CREATE OR REPLACE TABLE candidate AS
        SELECT s.*, p.photo, p.extension, p.license, p.width, p.height, hash(p.photo) AS dice
        FROM sighting s JOIN '{work / "photos.parquet"}' p USING (uuid)
        WHERE p.extension IN ('jpg', 'jpeg', 'png');
        CREATE OR REPLACE TABLE label AS
        SELECT row_number() OVER (ORDER BY family, genus, scientific) - 1 AS label, * FROM (
            SELECT b.species, b.scientific, coalesce(e.english, '') AS english, b.genus, b.family,
                c.photos, c.train_photos, c.train_observers, s.sightings
            FROM bird b
            JOIN (SELECT species, count(*) AS photos,
                    count(*) FILTER (split = 'train') AS train_photos,
                    count(DISTINCT observer) FILTER (split = 'train') AS train_observers
                FROM candidate GROUP BY species) c ON c.species = b.id
            JOIN (SELECT species, count(*) AS sightings FROM sighting GROUP BY species) s
                ON s.species = b.id
            LEFT JOIN english e ON e.id = b.id
            WHERE c.train_photos >= {args.least}
        );
        -- First every observer's first photo, one for each place and month, then the second ones.
        CREATE OR REPLACE TABLE ranked AS
        SELECT *, row_number() OVER (
                PARTITION BY species, split ORDER BY greatest(by_observer, by_place), dice
            ) AS turn
        FROM (
            SELECT *,
                row_number() OVER (PARTITION BY species, split, observer ORDER BY same_day, dice)
                    AS by_observer,
                row_number() OVER (PARTITION BY species, split, floor(lat), floor(lon),
                    month(day) ORDER BY same_day, dice) AS by_place
            FROM (SELECT *, row_number() OVER (
                    PARTITION BY species, observer, day ORDER BY dice) AS same_day
                FROM candidate)
        );
        CREATE OR REPLACE TABLE chosen AS
        SELECT 'balanced' AS sample, * EXCLUDE (by_observer, by_place, same_day, turn)
        FROM ranked JOIN label USING (species)
        WHERE turn <= CASE split WHEN 'train' THEN {args.train} WHEN 'dev' THEN {args.dev}
            ELSE {args.test} END
        UNION ALL BY NAME
        SELECT 'natural' AS sample, * EXCLUDE (turn) FROM (
            SELECT *, row_number() OVER (PARTITION BY split ORDER BY hash(photo, 1)) AS turn
            FROM candidate WHERE split != 'train')
        LEFT JOIN label USING (species) WHERE turn <= {args.natural}
        UNION ALL BY NAME
        SELECT 'unlisted' AS sample, * EXCLUDE (turn) REPLACE ('test' AS split) FROM (
            SELECT *, row_number() OVER (PARTITION BY species ORDER BY dice) AS turn
            FROM candidate WHERE species NOT IN (SELECT species FROM label))
        WHERE turn <= {args.unlisted};
        COPY label TO '{args.out / "species.parquet"}';
        COPY (SELECT t.rank, t.name, coalesce(e.english, '') AS english
            FROM taxon t LEFT JOIN english e USING (id)
            WHERE (rank = 'genus' AND name IN (SELECT genus FROM label))
                OR (rank = 'family' AND name IN (SELECT family FROM label))
            QUALIFY row_number() OVER (PARTITION BY rank, name ORDER BY active DESC) = 1
            ORDER BY rank, name) TO '{args.out / "groups.parquet"}';
        COPY (SELECT photo, extension, width, height, license, sample, split,
                coalesce(label, -1)::INT AS label, bird.genus, bird.family, bird.species, observer,
                lat, lon, accuracy, day
            FROM chosen JOIN bird ON bird.id = chosen.species ORDER BY hash(photo, 2), sample) TO '{args.out / "photos.parquet"}';
        COPY (SELECT label::SMALLINT AS label, lat, lon, accuracy, dayofyear(day)::SMALLINT AS day,
                split, observer
            FROM sighting JOIN label USING (species)
            WHERE lat IS NOT NULL ORDER BY hash(uuid))
            TO '{args.out / "sightings.parquet"}';
    """)
    print(db.sql("SELECT count(*), sum(sightings), sum(photos) FROM label"))
    print(
        db.sql(
            "SELECT sample, split, count(*), count(DISTINCT label) FROM chosen GROUP BY ALL"
        )
    )
    print(
        db.sql("""SELECT least, count(*) FROM label, (SELECT unnest([30, 50, 75, 100, 130]) AS least)
        WHERE train_photos >= least GROUP BY least ORDER BY least""")
    )
    print(f"done after {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
