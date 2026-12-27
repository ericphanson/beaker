# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas", "pyarrow"]
# ///
"""Split the labels into development and test, and list the unlabeled photos that may be learned from.

    uv run --with-requirements tables.py python -I tables.py DATA HABITATS

HABITATS is a directory with the habitats that a vision-language model predicted for three groups of training photos.

This writes `DATA/meta/dev.parquet`, `test.parquet` (which is only read by the scripts that score a finished model) and
`pool.parquet`. Photographers of a test set are excluded from the pool. They are compared by numeric id, login and full
name. The heads in version 2.1.0 of the detector were trained before the ids were compared, so one photographer of the
test half, who had changed the login, also has one photo in their pool. The test photo of that person is not part of the
random sample.
"""

import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
HOME = Path.home() / "beaker-data"
PARTS = {
    "pool157": "rest-000157",
    "pool_rest000": "rest-000000",
    "pool_new000": "new-000000",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("data", type=Path)
    parser.add_argument("habitats", type=Path)
    args = parser.parse_args()
    meta = args.data / "meta"
    labels = pd.read_parquet(meta / "labels.parquet").rename(
        columns={"observer": "photographer"}
    )
    columns = ["item", "part", "photographer", "perch", "habitat", "habitat_alt"]
    test = labels.split == "test"
    labels[~test][columns].reset_index(drop=True).to_parquet(meta / "dev.parquet")
    labels[test][columns].reset_index(drop=True).to_parquet(meta / "test.parquet")

    flocks = pd.read_csv(HOME / "meta/flocks/MANIFEST.csv")
    flocks = flocks[flocks.photo_id.isin(pd.read_csv(HERE / "birds.csv").photo)]
    names = set(labels[test].photographer) | set(flocks.observer)
    credits = labels[test].item.map(
        pd.read_csv(meta / "sample.csv").set_index("item").attribution
    )
    names |= set(credits.str.extract(r"\(c\) (.*?),")[0].dropna())
    ids = set(pd.read_parquet(HOME / "cc0/photos.parquet").observer)
    ids |= set(labels[test].observer_id.dropna().astype(int))
    pool = []
    for name, part in PARTS.items():
        rows = pd.read_parquet(meta / f"rows-{part}.parquet")
        guesses = pd.read_csv(args.habitats / f"{name}.csv")
        rows = rows[["sample_key", "photo_id", "observer_login", "observer_name"]].join(
            rows.observer_id.isin(ids).rename("known")
        )
        pool.append(rows.merge(guesses, left_on="sample_key", right_on="key"))
    pool = pd.concat(pool, ignore_index=True).drop_duplicates("photo_id")
    known = (
        pool.known | pool.observer_login.isin(names) | pool.observer_name.isin(names)
    )
    print(f"{len(pool)} photos for the pool, {known.sum()} by photographers of a test")
    pool = pool[~known & ~pool.photo_id.isin(labels.photo_id)]
    pool = pool.rename(columns={"observer_login": "photographer"})
    pool["photo"] = pool.photo_id.astype(str)
    answers = [c for c in pool if c.startswith("p_")]
    pool = pool[["photo", "photographer", "observer_name", *answers]]
    pool.reset_index(drop=True).to_parquet(meta / "pool.parquet")
    print(
        f"{(~test).sum()} for development, {test.sum()} for the test, {len(pool)} in the pool"
    )


if __name__ == "__main__":
    main()
