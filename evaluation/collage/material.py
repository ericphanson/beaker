# /// script
# requires-python = ">=3.12"
# dependencies = ["httpx", "numpy>=2", "pillow", "polars"]
# ///
"""The photos and birds on which the rules of `beaker collage` for leaving out birds are tested.

    alias material="uv run --with-requirements material.py python -I material.py"
    material list TABLES SEEN     choose the photos of the pool, and write pool.parquet
    material photos DIR CUTOUT    download those of iNaturalist to DIR/photos, and link the others from CUTOUT
    material one DIR              choose one of the birds that `beaker detect` found in each photo
    material draw DIR CUTOUT      draw the birds for the judges from the pool
    material verdicts DIR BEAKER  let the program BEAKER make collages of them, and write birds.csv
    material after DIR BEAKER     the same with other rules: write only the verdicts, to after.csv

Between `photos` and `verdicts`, beaker runs in DIR, built with `facts.patch`:

    beaker detect --json --device cpu photos/dev photos/test > birds.jsonl
    material one DIR
    mkdir cutouts; facts one.jsonl cutouts > facts.jsonl    (cargo build --release -p beaker --example facts)
    material draw DIR CUTOUT

TABLES has photos.parquet of `models/species/training/table.py` and crops.parquet of `models/cutout/training/prepare.py`. SEEN is a text file with the
numbers of photos on iNaturalist that somebody has looked at, or that another evaluation uses. CUTOUT is the folder that
`models/cutout/evaluation/fetch.py` fills.
"""

import argparse
import hashlib
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import httpx
import numpy as np
import polars as pl
from PIL import Image

HERE = Path(__file__).resolve().parent
CUTOUTS = HERE.parents[1] / "models" / "cutout" / "evaluation"
POOL, BIRDS = HERE / "pool.parquet", HERE / "birds.csv"
PARTS = {"dev": "dev", "test": "sealed-1"}
SALT = "beaker collage 1"
UPLOADS = 2000  # photos of iNaturalist in each part
# Photos without birds, and those of iNaturalist, whose photographers are not in the list
NOT_USED = [
    "coco-no-bird",
    "coco-no-object",
    "open-images-no-bird",
    "inat-night",
    "inat-phone",
]
NATURE = "https://inaturalist-open-data.s3.amazonaws.com/photos"

# Birds for the judges in each part
ORDINARY = 120
# With each flaw, near a limit, with a flaw that only the people who drew the outlines saw, and the rest. The ordinary birds count.
FLAWED = 16
OTHERS = {
    "inat": {"near": 40, "rest": 0},
    "other": {"labeled": 20, "near": 16, "rest": 20},
}

# The limits of beaker-collage
SMALLEST, WHOLE, AT_EDGE, ELSEWHERE = 0.4, 0.8, 0.05, 0.35
CANVAS, COVERED, COMPANY = 3000 * 2000, 0.45, 24
# In one collage, so many of the 24 birds are tested, and the others are ordinary birds.
TESTED = 6
# The usual layout, in which cut off birds can stand at the edge of the picture, and one in which they cannot.
LAYOUTS = ["packed", "ring"]


def dice(text: str) -> int:
    """A number that depends on nothing but the text, so that the same photos are drawn on every computer."""
    return int.from_bytes(hashlib.sha256(f"{SALT} {text}".encode()).digest()[:8])


def order(frame: pl.DataFrame, by: str = "id") -> pl.DataFrame:
    dices = pl.Series([dice(text) for text in frame[by].cast(pl.String)], dtype=pl.UInt64)
    return frame.with_columns(dices.alias("dice")).sort("dice").drop("dice")


def choose_photos(tables: Path, seen: Path) -> None:
    listed = pl.read_parquet(CUTOUTS / "files.parquet")
    known = set(re.findall(r"\d+", seen.read_text()))
    known |= set(listed["id"].str.extract(r"^inat-(\d+)$").drop_nulls())
    sharpness = pl.read_parquet(HERE.parent / "sharpness" / "files.parquet")
    known |= set(sharpness["id"].str.extract(r"^inat-(\d+)$").drop_nulls())
    crops = pl.read_parquet(tables / "crops.parquet", columns=["photo"])
    known |= set(crops["photo"].str.extract(r"^inat-(\d+)$").drop_nulls())

    # A random sample of what people upload, by photographers of whom the classifier has seen no photo. Other sets, which
    # are still closed, have photos of 2026.
    uploads = pl.read_parquet(tables / "photos.parquet").filter(
        pl.col("split") == "test",
        pl.col("sample") == "natural",
        pl.col("day").dt.year() < 2026,
    )
    uploads = uploads.filter(~pl.col("photo").cast(pl.String).is_in(list(known)))
    uploads = order(uploads, "photo").unique("observer", keep="first", maintain_order=True)
    uploads = order(uploads.head(len(PARTS) * UPLOADS), "observer").with_row_index()
    name = pl.col("photo").cast(pl.String)
    uploads = uploads.select(
        id="inat-" + name,
        part=pl.when(pl.col("index") % 2 == 0).then(pl.lit("dev")).otherwise(pl.lit("test")),
        source=pl.lit("inat"),
        group="inat-" + pl.col("observer").cast(pl.String),
        licence="license",
        url=pl.format(f"{NATURE}/{{}}/original.{{}}", name, "extension"),
    )

    others = listed.filter(pl.col("split").is_in(list(PARTS.values())), ~pl.col("source").is_in(NOT_USED))
    others = order(others).unique(["split", "group"], keep="first", maintain_order=True)
    others = others.select(
        "id",
        part=pl.col("split").replace({split: part for part, split in PARTS.items()}),
        source="source",
        group="cutout-" + pl.col("group").cast(pl.String),
        licence="licence",
        url="url",
    )
    pool = pl.concat([uploads, others]).sort("part", "id")
    assert pool["id"].is_unique().all()
    assert pool.group_by("group").agg(pl.col("part").n_unique())["part"].max() == 1
    pool.write_parquet(POOL)
    print(pool.group_by("part", "source").len().sort("part", "source").write_csv())


def download(folder: Path, cutout: Path) -> None:
    pool = pl.read_parquet(POOL)
    for part in PARTS:
        (folder / "photos" / part).mkdir(parents=True, exist_ok=True)

    def get(client: httpx.Client, row: dict) -> str | None:
        there = folder / "photos" / row["part"]
        if row["source"] != "inat":
            found = sorted((cutout / PARTS[row["part"]] / "photos").glob(row["id"] + ".*"))
            if not found:
                return row["id"]
            link = there / found[0].name
            link.is_symlink() or link.symlink_to(found[0].resolve())
            return None
        path = there / (row["id"] + Path(row["url"]).suffix)
        for _ in range(3):
            if path.exists():
                return None
            try:
                answer = client.get(row["url"]).raise_for_status()
                path.write_bytes(answer.content)
            except httpx.HTTPError:
                continue
        return row["id"]

    with httpx.Client(timeout=60) as client, ThreadPoolExecutor(32) as pool_of_threads:
        gone = list(pool_of_threads.map(lambda row: get(client, row), pool.iter_rows(named=True)))
    print("not there:", *[name for name in gone if name])


def one_bird(folder: Path) -> None:
    """Keeps one bird of each record of `beaker detect --json`."""
    with (folder / "one.jsonl").open("w") as out:
        for line in (folder / "birds.jsonl").open():
            record = json.loads(line)
            birds = record.get("birds")
            if not birds:
                continue
            index = dice("bird " + Path(record["photo"]).stem) % len(birds)
            out.write(json.dumps(record | {"birds": [birds[index]], "of": len(birds)}) + "\n")


def differs(folder: Path, cutout: Path, row: dict) -> float | None:
    """How much the cutout differs from the outlines that people drew, as a fraction of the bird. The outline of the bird is
    that with the most pixels in the cutout. Its neighbors do not count, as nobody chose them."""
    label = cutout / PARTS[row["part"]] / "labels" / (row["id"] + ".png")
    if row["source"] == "inat" or not label.exists():
        return None
    label = np.asarray(Image.open(label))
    alpha = np.asarray(Image.open(folder / "cutouts" / (row["id"] + ".png")))[..., 3] >= 128
    x, y = row["corner"]
    height, width = alpha.shape
    there = label[y : y + height, x : x + width]
    counts = np.bincount(there[alpha], minlength=256)
    counts[[0, 254, 255]] = 0
    if counts.max() == 0:
        return 1.0
    bird = counts.argmax()
    missing = (label == bird).sum() - counts[bird]
    beyond = (alpha & (there == 0)).sum()
    return float((missing + beyond) / max(1, (label == bird).sum()))


def judged(birds: pl.DataFrame) -> pl.DataFrame:
    """Applies the rules of beaker-collage to the numbers, in the company of the ordinary birds of the same part."""
    room = (COVERED * CANVAS / COMPANY) ** 0.5
    parts = []
    for (_,), mine in birds.group_by("part", maintain_order=True):
        ordinary = mine.filter(pl.col("draw") == "ordinary")
        usual = min(room, ordinary["unit"].median())
        crisp = min(usual, ordinary["crisp"].median())
        heads = ordinary["has_head"].mean() > 0.5
        parts.append(
            mine.with_columns(
                size=pl.col("unit") / usual,
                clear=pl.col("crisp") / crisp,
                too_small=pl.col("unit") < SMALLEST * usual,
                blurred=pl.col("crisp") < SMALLEST * crisp,
                torn=pl.col("whole") < WHOLE,
                headless=~pl.col("has_head") & heads,
                cut_off=pl.col("cut") > 1.0,
            )
        )
    return pl.concat(parts)


def checksum(folder: Path, row: dict) -> str:
    photo = next((folder / "photos" / row["part"]).glob(row["id"] + ".*"))
    return hashlib.sha256(photo.read_bytes()).hexdigest()


FLAWS = ["torn", "headless", "blurred", "too_small", "cut_off"]


def draw(folder: Path, cutout: Path) -> None:
    pool = pl.read_parquet(POOL)
    facts = pl.read_ndjson(folder / "facts.jsonl", infer_schema_length=None)
    birds = pool.join(facts, on="id").filter("is_clear")
    limits = np.where(np.array(birds["at_edge"].to_list()), AT_EDGE, ELSEWHERE)
    solid = np.array(birds["solid"].to_list())
    outline = {name: row for name, row in zip(listed_ids(), listed_rows(), strict=True)}
    birds = birds.with_columns(
        # Above 1, the bird is cut off on one side.
        cut=pl.Series((solid / limits).max(axis=1)),
        differs=pl.Series(
            [differs(folder, cutout, row) for row in birds.iter_rows(named=True)],
            dtype=pl.Float64,
        ),
        said_cut=pl.Series([bool(outline.get(name, (0, 0))[0]) for name in birds["id"]]),
        said_hidden=pl.Series([bool(outline.get(name, (0, 0))[1]) for name in birds["id"]]),
        kind=pl.when(pl.col("source") == "inat").then(pl.lit("inat")).otherwise(pl.lit("other")),
    )
    birds = order(birds)
    ordinary = birds.filter(pl.col("kind") == "inat").group_by("part").head(ORDINARY)["id"]
    is_ordinary = pl.col("id").is_in(ordinary.to_list())
    birds = birds.with_columns(draw=pl.when(is_ordinary).then(pl.lit("ordinary")))
    birds = judged(birds)

    near = (
        pl.col("size").is_between(SMALLEST, 2 * SMALLEST)
        | pl.col("clear").is_between(SMALLEST, 1.5 * SMALLEST)
        | pl.col("whole").is_between(WHOLE, 0.95)
        | pl.col("cut").is_between(0.5, 1.0)
    )
    labeled = pl.col("said_cut") | pl.col("said_hidden") | (pl.col("differs") > 0.2)
    first = pl.coalesce(
        [pl.when(pl.col(flaw)).then(pl.lit(flaw)) for flaw in FLAWS]
        + [
            pl.when(pl.col("kind") == "other", labeled).then(pl.lit("labeled")),
            pl.when(near).then(pl.lit("near")),
            pl.lit("rest"),
        ]
    )
    birds = birds.with_columns(stratum=first)
    drawn = []
    for (part,), mine in birds.group_by("part", maintain_order=True):
        have = mine.filter(pl.col("draw") == "ordinary")
        for kind, others in OTHERS.items():
            for stratum, want in (dict.fromkeys(FLAWS, FLAWED) | others).items():
                cell = pl.col("kind") == kind, pl.col("stratum") == stratum
                left = mine.filter(*cell, pl.col("draw").is_null())
                more = left.head(max(0, want - have.filter(*cell).height))
                have = pl.concat([have, more.with_columns(draw=pl.lit("stratum"))])
        drawn.append(have)
    chosen = pl.concat(drawn)
    sums = [checksum(folder, row) for row in chosen.iter_rows(named=True)]
    chosen = chosen.with_columns(sha256=pl.Series(sums))

    # A bird stands for all birds of its kind and stratum in the pool.
    cell = ["part", "kind", "stratum"]
    of_pool = birds.group_by(cell).agg(pl.len().alias("of_pool"))
    chosen = chosen.join(of_pool, on=cell).with_columns(weight=pl.col("of_pool") / pl.len().over(cell))
    chosen.sort("part", "id").write_parquet(folder / "drawn.parquet")
    birds.write_parquet(folder / "pool-facts.parquet")
    for frame in (birds, chosen):
        print(
            frame.group_by("part", "kind").agg(pl.len(), *[pl.col(flaw).sum() for flaw in FLAWS]).sort("part", "kind").write_csv()
        )
    print(
        chosen.group_by("part", "kind", "stratum")
        .agg(pl.len(), pl.col("of_pool").first())
        .sort("part", "kind", "stratum")
        .write_csv()
    )


def collages(part: str, birds: list[str], ordinary: list[str]) -> dict[int, tuple[list[str], list[str]]]:
    """The birds that are tested in each collage, and all birds in it."""
    found = {}
    birds = sorted(birds, key=lambda name: dice("tested " + name))
    for start in range(0, len(birds), TESTED):
        now = birds[start : start + TESTED]
        others = [name for name in ordinary if name not in now]
        others.sort(key=lambda name: dice(f"company {part} {start} {name}"))
        found[start] = now, now + others[: COMPANY - len(now)]
    return found


def verdicts(folder: Path, beaker: Path, is_after: bool = False) -> None:
    chosen = pl.read_parquet(folder / "drawn.parquet")
    lines = {}
    for line in (folder / "one.jsonl").open():
        record = json.loads(line)
        lines[Path(record["photo"]).stem] = line
    scratch = folder / "collages"
    scratch.mkdir(exist_ok=True)
    made = []
    for (part,), mine in chosen.group_by("part", maintain_order=True):
        ordinary = mine.filter(pl.col("draw") == "ordinary")["id"].to_list()
        for start, (now, birds) in collages(part, mine["id"].to_list(), ordinary).items():
            given = scratch / f"{part}-{start}.jsonl"
            given.write_text("".join(lines[bird] for bird in birds))
            made.append((given, now, birds))

    def make(task: tuple) -> list[tuple]:
        (given, tested, birds), layout = task
        command = [
            beaker,
            "collage",
            "--json",
            "-q",
            "--threads",
            "4",
            "--device",
            "cpu",
        ]
        command += [
            "--no-names",
            "--layout",
            layout,
            "-o",
            given.with_name(f"{given.stem}-{layout}.jpg"),
            given,
        ]
        done = subprocess.run(command, capture_output=True, text=True, check=True)
        found = []
        for line in done.stdout.splitlines():
            record = json.loads(line)
            there = record["collage"]
            flaws = there.get("left_out", []) + [place.get("flaw") for place in there["places"]]
            found.append(
                (
                    Path(record["photo"]).stem,
                    layout,
                    flaws[0],
                    bool(there.get("left_out")),
                )
            )
        assert {bird for bird, *_ in found} == set(birds)
        return [row for row in found if row[0] in tested]

    tasks = [(collage, layout) for collage in made for layout in LAYOUTS]
    with ThreadPoolExecutor(5) as threads:
        rows = [row for found in threads.map(make, tasks) for row in found]
    said = pl.DataFrame(rows, schema=["id", "layout", "flaw", "left_out"], orient="row")
    for layout in LAYOUTS:
        one = said.filter(pl.col("layout") == layout)
        one = one.select(
            "id",
            pl.col("flaw").alias(f"flaw_{layout}"),
            pl.col("left_out").alias(f"left_out_{layout}"),
        )
        chosen = chosen.join(one, on="id", how="left", validate="1:1")
    if is_after:
        columns = [f"{name}_{layout}" for layout in LAYOUTS for name in ("flaw", "left_out")]
        chosen.select("id", "part", *columns).sort("part", "id").write_csv(HERE / "after.csv")
        return
    chosen = chosen.with_columns(
        [pl.col(name).list.eval(pl.element().cast(pl.String)).list.join(" ") for name in ("box", "solid", "at_edge", "corner")]
    )
    chosen.select(COLUMNS).with_columns(pl.selectors.float().round(4)).sort("part", "id").write_csv(BIRDS)
    print(chosen.group_by("part", "flaw_ring", "flaw_packed").len().sort("part", "len").write_csv())


COLUMNS = [
    "id",
    "part",
    "source",
    "group",
    "draw",
    "kind",
    "stratum",
    "weight",
    "unit",
    "crisp",
    "whole",
    "has_head",
    "head_size",
    "detail",
    "blur",
    "solid",
    "at_edge",
    "cut",
    "size",
    "clear",
    "torn",
    "headless",
    "blurred",
    "too_small",
    "cut_off",
    "differs",
    "said_cut",
    "said_hidden",
    "confidence",
    "box",
    "corner",
    "photo_width",
    "photo_height",
    "flaw_packed",
    "left_out_packed",
    "flaw_ring",
    "left_out_ring",
    "sha256",
    "licence",
    "url",
]


def listed_ids() -> list[str]:
    return pl.read_parquet(CUTOUTS / "files.parquet")["id"].to_list()


def listed_rows() -> list[tuple]:
    listed = pl.read_parquet(CUTOUTS / "files.parquet")
    return listed.select("cut_off", "occluded").rows()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    steps = parser.add_subparsers(required=True)
    for name, step, paths in [
        ("list", choose_photos, ["tables", "seen"]),
        ("photos", download, ["folder", "cutout"]),
        ("one", one_bird, ["folder"]),
        ("draw", draw, ["folder", "cutout"]),
        ("verdicts", verdicts, ["folder", "beaker"]),
        ("after", partial(verdicts, is_after=True), ["folder", "beaker"]),
    ]:
        command = steps.add_parser(name)
        for path in paths:
            command.add_argument(path, type=Path)
        command.set_defaults(step=step, paths=paths)
    args = parser.parse_args()
    args.step(*[getattr(args, path) for path in args.paths])


if __name__ == "__main__":
    main()
