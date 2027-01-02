# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "polars>=1.30"]
# ///
"""Compare the present and the small species model for groups of birds: families, regions, sizes, and how common a species is.

    uv run models/species/evaluation/groups.py ANSWERS --tables TABLES --out models/species/evaluation/results/groups.csv

ANSWERS has the answers of both models for each photo of the validation set (dev) and the test set, by name, and TABLES has the
tables of pack.py with the location and the bounding box of each bird. They aren't in this repository.

The CSV file has a line for each group with at least 100 photos and each question: whether the most likely species is correct
(`right`), and whether the bird gets a species name at the default setting (`named`, for the small model with the higher
thresholds). `lost` counts the photos for which this is only true for the present model, and `won` those for which it is only
true for the small one. Then follow the difference in percentage points with a 95% interval, and `p` for the hypothesis that the
difference is the same as for the rest of the photos. `holm` is this p-value after correcting for all comparisons of the same
question and set. The standard errors take into account that photos by the same observer aren't independent. They are at least as large as for
a group with an average number of disagreements, because small groups can have none by chance.
"""

import argparse
from math import erfc, sqrt
from pathlib import Path

import numpy as np
import polars as pl

LOCATIONS = {"without": "", "with": "_with_location"}
SMALLEST = 100
WATER_BIRDS = """Alcidae Anatidae Anhimidae Anhingidae Anseranatidae Aramidae Ardeidae Balaenicipitidae Charadriidae Ciconiidae
Diomedeidae Dromadidae Fregatidae Gaviidae Glareolidae Gruidae Haematopodidae Heliornithidae Hydrobatidae Ibidorhynchidae
Jacanidae Laridae Oceanitidae Pelecanidae Phaethontidae Phalacrocoracidae Phoenicopteridae Podicipedidae Procellariidae Rallidae
Recurvirostridae Rostratulidae Scolopacidae Scopidae Spheniscidae Stercorariidae Sulidae Threskiornithidae""".split()


def bins(value: pl.Expr, edges: list[int], unit: str) -> pl.Expr:
    name = pl.lit(f"{edges[-1]}+ {unit}")
    for low, high in reversed(list(zip(edges, edges[1:], strict=False))):
        name = (
            pl.when(value < high).then(pl.lit(f"{low}-{high} {unit}")).otherwise(name)
        )
    return name


def region(lat: pl.Expr, lon: pl.Expr) -> pl.Expr:
    """The same rectangles as in models/species/training/evaluate.py."""
    return (
        pl.when(lat.is_null() | lat.is_nan())
        .then(pl.lit("unknown"))
        .when((lon < -50) & (lat >= 25))
        .then(pl.lit("North America"))
        .when(lon < -30)
        .then(pl.lit("Central and South America"))
        .when((lon < 45) & (lat >= 36))
        .then(pl.lit("Europe"))
        .when(lon < 52)
        .then(pl.lit("Africa"))
        .when((lat > -10) & (lon < 150))
        .then(pl.lit("Asia"))
        .otherwise(pl.lit("Oceania"))
    )


def read(answers: Path, tables: Path, split: str) -> pl.DataFrame:
    """The photos of species that the model covers, with what both models got right and the groups of each photo."""
    answers = {
        name: pl.read_parquet(answers / f"{split}-{file}.parquet")
        for name, file in (
            ("present", "present"),
            ("small", "small"),
            ("raised", "small-raised-thresholds"),
        )
    }
    present = answers["present"]
    crops = pl.read_parquet(tables / f"{split}-crops.parquet")
    crops = crops.filter((pl.col("birds") > 0) & (pl.col("split") == split))
    same = ("photo", "observer")
    if not all(
        (present[c] == t[c]).all() for t in (*answers.values(), crops) for c in same
    ):
        raise SystemExit("the tables don't have the same photos in the same order")
    species = pl.read_parquet(tables / "species.parquet").with_columns(
        pl.len().over("genus").alias("in genus")
    )
    table = present.select(
        pl.col("set").cast(pl.String),
        "observer",
        "left_out",
        pl.col("true_label").alias("label"),
        pl.col("true_family").cast(pl.String).alias("family"),
    )
    for location, end in LOCATIONS.items():
        right = pl.col(f"species_right{end}")
        named = pl.col(f"level_98{end}").cast(pl.String) == "species"
        for question, answer, new in (
            ("right", right, "small"),
            ("named", named, "raised"),
        ):
            table = table.with_columns(
                answers[model].select(answer.cast(pl.Int8).alias(name)).to_series()
                for model, name in (
                    ("present", f"present {question} {location}"),
                    (new, f"small {question} {location}"),
                )
            )
    crops = crops.select("lat", "lon", "x0", "y0", "x1", "y1", "birds")
    side = pl.max_horizontal(pl.col("x1") - pl.col("x0"), pl.col("y1") - pl.col("y0"))
    return (
        table.hstack(crops)
        .join(species.select("label", "sightings", "in genus"), on="label")
        .filter(~pl.col("left_out"))
        .with_columns(
            region(pl.col("lat"), pl.col("lon")).alias("part of the world"),
            bins(side, [0, 60, 120, 240, 336, 480], "px").alias("size of the bird"),
            bins(
                pl.col("sightings"), [30, 100, 300, 1000, 10000], "observations"
            ).alias("observations of the species"),
            bins(pl.col("in genus"), [1, 2, 5, 10, 20], "species").alias(
                "species in the genus"
            ),
            bins(pl.col("birds"), [1, 2, 5], "birds").alias("birds in the photo"),
            pl.when(pl.col("family").is_in(WATER_BIRDS))
            .then(pl.lit("water birds"))
            .otherwise(pl.lit("other birds"))
            .alias("water birds"),
        )
    )


KINDS = (
    "observations of the species",
    "size of the bird",
    "part of the world",
    "species in the genus",
    "birds in the photo",
    "water birds",
    "family",
)


def compare(table: pl.DataFrame, question: str) -> list[dict]:
    found = []
    for (kind_of_photo,), photos in table.group_by("set", maintain_order=True):
        who = np.unique(photos["observer"].to_numpy(), return_inverse=True)[1]
        for location in LOCATIONS:
            before = photos[f"present {question} {location}"].to_numpy()
            change = (
                photos[f"small {question} {location}"].to_numpy().astype(float) - before
            )
            for kind in KINDS:
                names = photos[kind].to_numpy()
                for name, count in zip(
                    *np.unique(names, return_counts=True), strict=True
                ):
                    if count < SMALLEST:
                        continue
                    own = names == name
                    mean, rest = change[own].mean(), change[~own].mean()
                    part = np.where(own, (change - mean) / count, 0)
                    other = np.where(own, 0, (change - rest) / (~own).sum())
                    least = sqrt((change**2).mean() / count)
                    error, both = (
                        max(least, sqrt((np.bincount(who, weights=w) ** 2).sum()))
                        for w in (part, part - other)
                    )
                    found.append(
                        {
                            "photos": kind_of_photo,
                            "location": location,
                            "kind": kind,
                            "group": name,
                            "count": int(count),
                            "present": 100 * before[own].mean(),
                            "lost": int((change[own] < 0).sum()),
                            "won": int((change[own] > 0).sum()),
                            "difference": 100 * mean,
                            "low": 100 * (mean - 1.96 * error),
                            "high": 100 * (mean + 1.96 * error),
                            "compared to the rest": 100 * (mean - rest),
                            "p": erfc(abs(mean - rest) / both / sqrt(2)),
                        }
                    )
    return found


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("answers", type=Path)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = []
    for split, name in (("test", "test"), ("dev", "validation")):
        table = read(args.answers, args.tables, split)
        for question in ("right", "named"):
            found = pl.DataFrame(compare(table, question)).sort("p")
            left = len(found) - pl.int_range(len(found))
            found = found.with_columns(
                (pl.col("p") * left).cum_max().clip(0, 1).alias("holm")
            )
            print(f"{name}, {question}: {len(found)} comparisons")
            results.append(
                found.select(
                    pl.lit(question).alias("question"),
                    pl.lit(name).alias("set"),
                    pl.all(),
                )
            )
    table = pl.concat(results).sort(
        "question",
        "kind",
        "group",
        "photos",
        "location",
        "set",
        descending=[True, *[False] * 5],
    )
    table.with_columns(
        pl.col(pl.Float64).exclude("p", "holm").round(2),
        pl.col("p", "holm").map_elements("{:.2g}".format, return_dtype=pl.String),
    ).write_csv(args.out)


if __name__ == "__main__":
    main()
