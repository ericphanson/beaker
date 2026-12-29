"""Select more training photos than table.py did, and join crop files.

    python more.py select --tables tables --data data --most 300 --out more.parquet
    python more.py join data/crops more/crops --out both

`select` takes further photos of the same species, from the same tables of iNaturalist. It only uses photos by observers
of the training set, as recorded in `sightings.parquet`, and none by observers who have photos in the validation or test set.

`join` copies several files from pack.py into one. It leaves out the test photos, so that distill.py can't use them.
"""

import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from data import read
from table import scan, taxa


def select(tables: Path, data: Path, most: int, out: Path) -> None:
    work = out.parent / "work"
    work.mkdir(parents=True, exist_ok=True)
    db = duckdb.connect(str(work / "more.db"))
    db.execute("SET memory_limit = '16GB'; SET threads = 8")
    if not (work / "bird.parquet").exists():
        taxa(db, tables)
        db.execute(f"COPY bird TO '{work / 'bird.parquet'}'")
    if not (work / "photos.parquet").exists():
        scan(tables, work, work / "bird.parquet")
    old, seen = data / "photos.parquet", data / "sightings.parquet"
    db.execute(f"""
        CREATE OR REPLACE TABLE had AS SELECT * FROM '{old}';
        CREATE OR REPLACE TABLE person AS
        SELECT observer FROM '{seen}' GROUP BY observer HAVING bool_and(split = 'train')
        EXCEPT SELECT observer FROM had WHERE split != 'train';
        CREATE OR REPLACE TABLE candidate AS
        SELECT p.photo, p.extension, p.width::DOUBLE AS width, p.height::DOUBLE AS height, p.license,
            'more' AS sample, 'train' AS split, l.label::INT AS label, l.genus, l.family,
            o.species, o.observer, o.lat, o.lon, o.accuracy, o.day
        FROM '{work / "observations.parquet"}' o
        JOIN person USING (observer)
        JOIN '{work / "photos.parquet"}' p USING (uuid)
        JOIN '{data / "species.parquet"}' l USING (species)
        WHERE p.extension IN ('jpg', 'jpeg', 'png') AND p.photo NOT IN (SELECT photo FROM had);
        COPY (
            SELECT c.* EXCLUDE (turn, by_observer) FROM (
                SELECT *, row_number() OVER (PARTITION BY label ORDER BY by_observer, hash(photo)) AS turn
                FROM (SELECT *, row_number() OVER (PARTITION BY label, observer ORDER BY hash(photo))
                        AS by_observer FROM candidate)
            ) c JOIN (SELECT label, count(*) AS n FROM had WHERE split = 'train' GROUP BY label) h USING (label)
            WHERE turn <= {most} - n ORDER BY hash(photo, 2)
        ) TO '{out}';
    """)
    print(db.sql(f"SELECT count(*), count(DISTINCT label), count(DISTINCT observer), "
                 f"count(DISTINCT photo) FROM '{out}'"))  # fmt: skip


def join(sources: list[Path], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    tables, end = [], 0
    with (out / "crops.bin").open("wb") as file:
        for source in sources:
            table = read(source.parent, source.name)
            table = table[
                (table.split != "test") & ((table.label >= 0) | (table.split == "dev"))
            ]
            table = table.sort_values("offset").reset_index(drop=True)
            data = np.memmap(source.with_suffix(".bin"), np.uint8, "r")
            size = table["size"].to_numpy(np.int64)
            for start, length in zip(
                table.offset.to_numpy(np.int64), size, strict=True
            ):
                file.write(data[start : start + length])
            table["offset"] = end + np.cumsum(size) - size
            end += int(size.sum())
            tables.append(table)
    whole = pd.concat(tables, ignore_index=True)
    whole.to_parquet(out / "crops.parquet")
    people = whole.groupby("split").observer.unique()
    shared = set(people.get("train", [])) & set(people.get("dev", []))
    print(whole.groupby(["split", "sample"]).size(), f"{end / 1e9:.1f} GB")
    print(f"observers in both sets: {len(shared)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("select")
    one.add_argument("--tables", type=Path, required=True)
    one.add_argument("--data", type=Path, required=True)
    one.add_argument("--most", type=int, default=300, help="photos of a species in all")
    one.add_argument("--out", type=Path, required=True)
    two = commands.add_parser("join")
    two.add_argument("sources", type=Path, nargs="+", help="without the extension")
    two.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "select":
        select(args.tables, args.data, args.most, args.out)
    else:
        join(args.sources, args.out)


if __name__ == "__main__":
    main()
