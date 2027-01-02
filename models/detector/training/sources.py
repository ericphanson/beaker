"""Choose more photos for the small detector, and a second validation set, from the tables of public datasets.

    python sources.py --tables DIR --exclude exclude.json --out photos.parquet

DIR has the tables listed under `Tables` below. `exclude.json` has the photos and photographers of every evaluation set
("eval") and of the photos that the detectors were already trained on ("old"). The output has one row per photo: where to
download it, its license, its photographer, the boxes of birds by people (as fractions of the photo) and `what` it shows.
`split` is "train", or "val2" for the validation set, whose photographers have no other photo in the table.
"""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

BIRD = "/m/015p6"
OI = "https://s3.amazonaws.com/open-images-dataset"
NATURE = "https://inaturalist-open-data.s3.amazonaws.com/photos"
# Classes of Open Images with boxes that a detector could take for a bird, or that are in the same places, and how many
# photos of each we take.
OTHERS = {
    3000: "Sculpture;Toy;Butterfly;Squirrel;Fish;Monkey;Cat;Dog",
    1500: "Bronze sculpture;Teddy bear;Kite;Balloon;Helicopter;Dragonfly;Bee;Moths and butterflies;Lizard;Turtle;"
    "Rabbit;Horse;Cattle;Sheep;Goat;Pig;Deer;Bear;Insect;Beetle;Spider;Frog;Snake;Seahorse;Jellyfish;Starfish;Shark;"
    "Dolphin;Whale;Sea lion;Harbor seal;Otter;Raccoon;Fox;Bat (Animal);Mouse;Hamster;Hedgehog;Kangaroo;"
    "Koala;Giraffe;Elephant;Zebra;Camel;Alpaca;Lantern;Flag;Umbrella;Boat;Snowman;Doll;Scarf;Fountain;Tree house",
}
# How many photos of each source, and at most how many by one photographer.
SIZES = {
    "openimages-2": (10**9, 40),
    "openimages-said": (45000, 3),
    "openimages-nobird-2": (70000, 6),
    "openimages-other": (30000, 4),
    "coco-bird-2": (10**9, 0),
    "coco-other": (18000, 0),
    "inat-birds": (55000, 12),
    "inat-other": (110000, 12),
    "camera-traps": (26000, 0),
}
VAL2 = {
    "openimages-2": 1000,
    "openimages-nobird-2": 300,
    "inat-birds": 500,
    "inat-other": 4000,  # 200 are chosen later, see teach.py
}
# iNaturalist numbers its members in order. Those above joined after the photos of iNaturalist 2017 were collected.
JOINED_LATER = 1_000_000
COLUMNS = ["id", "source", "url", "url2", "license", "who", "what", "boxes", "skip"]


def order(key: str) -> str:
    return hashlib.sha256(f"beaker small {key}".encode()).hexdigest()


def evaluated(who: str) -> str:
    """How models/detector/evaluation/files.parquet names a photographer."""
    return hashlib.sha256(f"beaker detector {who}".encode()).hexdigest()[:10]


def at_most(table: pd.DataFrame, most: int, each: int, by: str = "who") -> pd.DataFrame:
    table = table.assign(order=table.id.map(order)).sort_values("order")
    if each:
        table = table.groupby(by, sort=False).head(each)
    return table.head(most).drop(columns="order")


def open_images(tables: Path, old: set[str]) -> pd.DataFrame:
    said = pd.read_parquet(tables / "oi/birds-said.parquet")
    boxed = pd.read_parquet(tables / "oi_boxes.parquet")
    boxed = boxed[~boxed.duplicate]
    yes = set(said.id[said.yes > 0]) | set(boxed.image_id)
    a_bird = set(said.id[(said.yes > 0) & (said.label == BIRD)]) - set(boxed.image_id)
    no = set(
        said.id[(said.yes == 0) & (said.label == BIRD) & (said.by == "verification")]
    )
    names = pd.read_csv(tables / "oi/boxable.csv", names=["label", "name"])
    names = dict(zip(names.name, names.label, strict=True))
    others = pd.read_csv(tables / "oi/other-boxes.csv", names=["id", "label"])
    of_class = {name: list(g) for name, g in others.groupby("label").id}
    some, taken = [], yes | no
    for most, classes in OTHERS.items():
        for name in classes.split(";"):
            if name not in names:
                print("no class", name)
                continue
            mine = set(of_class.get(names[name], ())) - taken
            mine = sorted(mine, key=order)[:most]
            taken |= set(mine)
            some.append(pd.DataFrame({"id": mine, "what": name}))
    some = pd.concat(some)
    kinds = {
        "openimages-2": pd.DataFrame({"id": list(set(boxed.image_id)), "what": ""}),
        "openimages-said": pd.DataFrame({"id": list(a_bird), "what": "bird"}),
        "openimages-nobird-2": pd.DataFrame({"id": list(no - yes), "what": ""}),
        "openimages-other": some,
    }
    wanted = pd.concat([t.assign(source=k) for k, t in kinds.items()])
    ids = {*wanted.id, *(k[3:] for k in old if k.startswith("oi-"))}
    ids = {k.encode() for k in ids}
    rows, header = [], None
    for path in ("photos.csv", "validation.csv", "test.csv"):
        with (tables / "oi" / path).open("rb") as f:
            header = next(f)
            rows += [r for r in f if r[:16] in ids]
    (tables / "oi/about.csv").write_bytes(b"".join([header, *rows]))
    about = pd.read_csv(tables / "oi/about.csv").drop_duplicates("ImageID")
    about["who"] = "flickr " + about.AuthorProfileURL.str.extract(r"/people/([^/]+)")[0]
    known = set(about.who[about.ImageID.isin({k[3:] for k in old})].dropna())
    table = wanted.merge(about, left_on="id", right_on="ImageID")
    table = table[table.who.notna()]
    in_bucket = table.source.isin(["openimages-2", "openimages-other"])
    small = table.Thumbnail300KURL.fillna("")
    table["url"] = np.where(
        in_bucket,
        OI + "/" + table.Subset + "/" + table.id + ".jpg",
        small.str.replace("_z.jpg", "_b.jpg"),
    )
    table["url2"] = np.where(in_bucket, "", small)
    table = table[(table.url != "") & ~(~in_bucket & (table.Rotation.fillna(0) != 0))]
    corners = ["x0", "y0", "x1", "y1"]
    whole = (boxed.is_group == 0) & (boxed.is_depiction == 0)
    lists = [
        {
            k: g[corners].to_numpy(np.float32).ravel()
            for k, g in boxed[some].groupby("image_id")
        }
        for some in (whole, ~whole)
    ]
    table["boxes"], table["skip"] = (table.id.map(d) for d in lists)
    table["license"] = "CC BY 2.0"
    table["id"] = "oi-" + table.id
    return table[COLUMNS], known


def coco(tables: Path) -> pd.DataFrame:
    with zipfile.ZipFile(tables / "coco.zip") as z:
        truth = json.loads(z.read("annotations/instances_train2017.json"))
    licenses = {x["id"]: x["name"] for x in truth["licenses"]}
    names = {c["id"]: c["name"] for c in truth["categories"]}
    # Animals and what flies or is stuffed: 5 airplane, 38 kite, 88 teddy bear.
    alike = {*range(17, 26), 5, 38, 88}
    birds, others = {}, {}
    for a in truth["annotations"]:
        if a["category_id"] == 16:
            birds.setdefault(a["image_id"], []).append(a)
        elif a["category_id"] in alike:
            others[a["image_id"]] = names[a["category_id"]]
    rows = []
    for p in truth["images"]:
        key = p["id"]
        if key not in birds and key not in others:
            continue
        size = np.array([p["width"], p["height"]] * 2)
        xyxy = [
            np.array([x, y, x + w, y + h]) / size
            for x, y, w, h in (a["bbox"] for a in birds.get(key, []))
        ]
        crowd = [a["iscrowd"] for a in birds.get(key, [])]
        lists = [
            np.float32([b for b, c in zip(xyxy, crowd, strict=True) if c == k]).ravel()
            for k in (0, 1)
        ]
        rows.append(
            (
                f"coco-{key}",
                "coco-bird-2" if key in birds else "coco-other",
                f"http://images.cocodataset.org/train2017/{key:012d}.jpg",
                "",
                licenses[p["license"]],
                f"coco {key}",
                "bird" if key in birds else others[key],
                *lists,
            )
        )
    return pd.DataFrame(rows, columns=COLUMNS)


def inaturalist(tables: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    names = [
        "photo_id",
        "license",
        "observer_id",
        "observer_login",
        "observer_name",
        "taxon_name",
        "class_name",
        "order_name",
        "grp",
        "photo_url",
        "extension",
        "quality_grade",
    ]
    rows = pd.concat(
        [
            pd.read_parquet(path, columns=None)
            .reindex(columns=names)
            .assign(file=path.stem)
            for path in sorted((tables / "rows").glob("*.parquet"))
        ],
        ignore_index=True,
    ).drop_duplicates("photo_id")
    # Photos without a name have birds as often as not.
    rows = rows[rows.taxon_name.notna() & rows.class_name.notna()].copy()
    rows["id"] = "inat-" + rows.photo_id.astype(str)
    rows["who"] = "inat " + rows.observer_id.astype(str)
    rows["url"] = f"{NATURE}/" + rows.photo_id.astype(str) + "/large." + rows.extension
    rows["url2"], rows["boxes"], rows["skip"] = "", None, None
    rows["source"] = np.where(rows.class_name == "Aves", "inat-birds", "inat-other")
    rows["what"] = rows.taxon_name.fillna("")
    # Species, and groups of other organisms, take turns.
    group = np.where(
        rows.source == "inat-birds",
        rows.taxon_name,
        rows.file.str[:3] + " " + rows.grp.fillna(rows.order_name).astype(str),
    )
    rows["group"] = group
    rows["order"] = rows.id.map(order)
    rows = rows.sort_values("order")
    rows["turn"] = rows.groupby("group").cumcount()
    # A kind of organism with few photos gives them all, and mammals and fruits, which were mistaken for birds, count double.
    return rows.sort_values(["turn", "order"])


def camera_traps(tables: Path) -> pd.DataFrame:
    rows = pd.read_csv(tables / "lila.csv", low_memory=False)
    rows = rows[rows.url_gcp.notna() | rows.url_aws.notna()]
    rows["is_bird"] = rows["class"] == "aves"
    folder = rows.url_gcp.fillna(rows.url_aws).str.rpartition("/")[0]
    place = rows.dataset_name + " " + rows.location_id.fillna(folder)
    long = rows.sequence_id.map(rows.sequence_id.value_counts()) > 100  # "unknown"
    rows["sequence_id"] = rows.sequence_id.mask(long).fillna(rows.image_id)
    day = rows.datetime.fillna("").astype(str).str[:10]
    rows["id"] = "trap-" + rows.image_id.map(lambda k: order(str(k))[:16])
    rows["order"] = rows.id.map(order)
    rows = rows.assign(place=place, day=day).sort_values("order")
    rows = rows.drop_duplicates("sequence_id")
    birds = rows[rows.is_bird].groupby(["place", "day"], sort=False).head(1)
    birds = birds.groupby(["place", "common_name"], sort=False, dropna=False).head(6)
    kind = ["dataset_name", "common_name"]
    birds["turn"] = birds.groupby(kind, dropna=False).cumcount()
    birds = birds.sort_values(["turn", "order"]).groupby("dataset_name").head(2500)
    rest = rows[
        ~rows.is_bird & rows.place.isin(set(birds.place)) | (rows.index % 9 == 0)
    ]
    rest = rest[~rest.is_bird & ~rest.original_label.astype(str).str.contains("bird")]
    rest = rest.groupby("place", sort=False).head(3).groupby("dataset_name").head(500)
    table = pd.concat([birds, rest])
    table["what"] = np.where(
        table.is_bird,
        "bird: " + table.scientific_name.fillna(""),
        table.original_label.fillna(""),
    )
    table["url"], table["url2"] = table.url_gcp, table.url_aws
    table["source"], table["license"] = "camera-traps", table.dataset_name
    table["who"], table["boxes"], table["skip"] = table.place, None, None
    return table[COLUMNS]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    exclude = json.loads(args.exclude.read_text())
    never, old = (
        {k: set(v) for k, v in exclude[name].items()} for name in ("eval", "old")
    )

    flickr, known = open_images(args.tables, old["ids"])
    nature = inaturalist(args.tables)
    names = nature.observer_name.isin(never["inat_names"]) | nature.observer_login.isin(
        never["inat_names"]
    )
    out = nature.observer_id.astype(str).isin(never["inat"]) | names
    out |= nature.photo_id.astype(str).isin(never["inat_photos"])
    print(out.sum(), "of", len(nature), "iNaturalist photos by photographers of tests")
    nature = nature[~out]
    of_tests = set(flickr.who[flickr.id.str[3:].isin(never["oi"])]) | set(
        flickr.who[flickr.who.map(evaluated).isin(never["groups"])]
    )
    out = flickr.who.isin(of_tests) | flickr.id.str[3:].isin(never["oi"])
    print(out.sum(), "of", len(flickr), "Open Images photos by photographers of tests")
    flickr = flickr[~out]
    seen_before = nature.observer_id.astype(str).isin(old["inat"])
    seen_before |= nature.observer_name.isin(old["inat_names"])
    seen_before |= nature.observer_login.isin(old["inat_names"])
    nature["fresh"] = ~seen_before & (nature.observer_id > JOINED_LATER)

    # The validation set comes first: one photo each by photographers who are then left out of the training photos.
    tables = {"flickr": flickr.assign(fresh=~flickr.who.isin(known)), "nature": nature}
    chosen, taken = [], set()
    for source, most in VAL2.items():
        table = tables["flickr" if source.startswith("openimages") else "nature"]
        table = table[(table.source == source) & table.fresh & ~table.who.isin(taken)]
        some = at_most(table[~table.id.isin(old["ids"])], most, 1)
        taken |= set(some.who)
        chosen.append(some.assign(split="val2")[[*COLUMNS, "split"]])
    pools = pd.concat([flickr, nature[COLUMNS], coco(args.tables)], ignore_index=True)
    traps = camera_traps(args.tables)
    pools = pd.concat([pools, traps], ignore_index=True)
    done = old["ids"] | {k.replace("nonbird-", "inat-") for k in old["ids"]}
    pools = pools[~pools.id.isin(done) & ~pools.who.isin(taken)]
    pools = pools.drop_duplicates("id")
    for source, (most, each) in SIZES.items():
        table = pools[pools.source == source]
        if source.startswith(
            "inat"
        ):  # already in the order in which species take turns
            table = table.groupby("who", sort=False).head(each).head(most)
        else:
            table = at_most(table, most, each)
        chosen.append(table.assign(split="train"))
    table = pd.concat(chosen, ignore_index=True)
    none = np.zeros(0, np.float32)
    for name in ("boxes", "skip"):
        table[name] = [none if v is None or np.ndim(v) == 0 else v for v in table[name]]
    table.to_parquet(args.out)
    print(
        table.groupby(["split", "source"]).agg(
            photos=("id", "size"), people=("who", "nunique")
        )
    )
    print(table.groupby(["source", "license"]).size().to_string())


if __name__ == "__main__":
    main()
