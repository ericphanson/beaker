"""Add birds to the pool of the joints, of kinds that are rare there.

    python birds.py candidates DIR --rare RARE.parquet --pool POOL.parquet --known KNOWN.parquet
    python birds.py candidates DIR --water PHOTOS.parquet... --pool POOL.parquet --known KNOWN.parquet
    python ../joints/screen.py --out DIR ...
    python birds.py choose DIR --pool POOL.parquet --photos PHOTOS --train 900 --dev 80 --test 150

RARE comes from search.py. With --water, photos of families that swim or wade are drawn instead. POOL is birds.parquet of
the joints, and KNOWN has the photographers of the detector's training photos. The first step writes
DIR/candidates.parquet, screen.py finds the birds in them, and the second step writes DIR/birds.parquet: the pool with the
new birds, with what they were searched for in `wanted`. No photographer is in two splits, and those of dev and test have
no photo in the detector's training data.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1] / "joints"))
from screen import JOINED_LATER, address, read
from select_birds import smaller, usable

SWIMMERS = """Anatidae Podicipedidae Gaviidae Alcidae Phalacrocoracidae Anhingidae Pelecanidae Laridae Spheniscidae
Rallidae Procellariidae Hydrobatidae Diomedeidae Sulidae Heliornithidae Stercorariidae Anhimidae""".split()
WADERS = """Ardeidae Threskiornithidae Recurvirostridae Phoenicopteridae Ciconiidae Scolopacidae Charadriidae Gruidae
Jacanidae Aramidae Ibidorhynchidae Dromadidae Cinclidae""".split()


def swimmers(tables: list[Path], rng) -> pd.DataFrame:
    """Photos of families that swim or wade, which take turns."""
    photos = pd.concat([pd.read_parquet(path) for path in tables])
    photos = photos[photos.family.isin(SWIMMERS + WADERS)].drop_duplicates("photo")
    photos = photos.sample(frac=1, random_state=rng)
    photos["wanted"] = np.where(photos.family.isin(WADERS), "wading", "swimming")
    turn = photos.groupby("family").cumcount()
    return photos.iloc[np.argsort(turn, kind="stable")]


def candidates(args, rng) -> pd.DataFrame:
    """At most one photo of each photographer for each kind."""
    if args.water:
        photos = swimmers(args.water, rng)
    else:
        photos = pd.read_parquet(args.rare)
    pool = pd.read_parquet(args.pool)
    known = set(pd.read_parquet(args.known).observer)
    is_usable = (
        photos.license.isin(["CC0", "CC-BY"])
        & (photos[["width", "height"]].max(axis=1) >= 1024)
        & photos.extension.str.lower().isin(["jpg", "jpeg"])
        & ~photos.observer.isin(pool.observer)
        & (photos.family != "unknown")
    )
    photos = photos[is_usable]
    if not args.water:
        photos = photos.sample(frac=1, random_state=rng)
    photos = photos.drop_duplicates(["observer", "wanted"])
    is_new = (photos.observer > JOINED_LATER) & ~photos.observer.isin(known)
    # New photographers are split at random, because the detector's training data has few of the rare kinds.
    new = photos.observer[is_new].unique()
    held = set(rng.choice(new, int(len(new) * args.part_held), replace=False))
    photos["part"] = np.where(photos.observer.isin(held), "held", "train")
    parts = [
        photos[photos.part == part].groupby("wanted").head(most)
        for part, most in (("held", args.held), ("train", args.train))
    ]
    return pd.concat(parts).sample(frac=1, random_state=rng)


def choose(args, rng) -> pd.DataFrame:
    """The kinds take turns, and no photographer has more than two birds."""
    photos = pd.read_parquet(args.dir / "candidates.parquet")
    sizes = photos.set_index("photo")[["width", "height"]].max(axis=1).to_dict()
    lines = map(json.loads, (args.dir / "screened.jsonl").open())
    birds = [bird for line in lines if (bird := usable(line, sizes))]
    if args.pose:
        birds = [bird for bird in birds if bird["pose"] == args.pose]
    table = pd.DataFrame(birds).merge(photos, on="photo")
    print(table.groupby(["part", "wanted"]).size().unstack(0))
    table = table.sample(frac=1, random_state=rng)
    table = table[table.groupby("observer").cumcount() < 2]
    table["turn"] = table.groupby(["part", "wanted"]).cumcount()
    table = table.sort_values("turn", kind="stable")
    train = table[table.part == "train"].head(args.train).assign(split="train")
    held = table[table.part == "held"].head(args.dev + args.test)
    # The two birds of one photographer stay together.
    who = held.observer.unique()
    is_dev = held.observer.isin(
        rng.choice(who, int(len(who) * args.dev / (args.dev + args.test)), False)
    )
    held = held.assign(split=np.where(is_dev, "dev", "test"))
    return pd.concat([held, train]).assign(kind="rare")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("step", choices=["candidates", "choose"])
    parser.add_argument("dir", type=Path)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--rare", type=Path)
    parser.add_argument("--water", type=Path, nargs="+", help="tables of photos")
    parser.add_argument("--known", type=Path)
    parser.add_argument("--pose", help="only birds of which the detector says this")
    parser.add_argument("--photos", type=Path)
    parser.add_argument("--part-held", type=float, default=0.4)
    parser.add_argument("--held", type=int, default=70, help="photos per kind")
    parser.add_argument("--train", type=int, default=300, help="photos, or birds")
    parser.add_argument("--dev", type=int, default=80)
    parser.add_argument("--test", type=int, default=150)
    args = parser.parse_args()
    rng = np.random.default_rng(9)
    if args.step == "candidates":
        table = candidates(args, rng)
        print(table.groupby(["part", "wanted"]).size().unstack(0))
        table.to_parquet(args.dir / "candidates.parquet", index=False)
        return
    chosen = choose(args, rng)
    pool = pd.read_parquet(args.pool)
    args.photos.mkdir(parents=True, exist_ok=True)
    names, sizes = [], []
    count = (pool.name.str[-4:].astype(int).groupby(pool.split).max() + 1).to_dict()
    for row in chosen.itertuples():
        path = args.photos / f"{row.photo}.jpg"
        if not path.exists():
            path.write_bytes(smaller(read(address(row, row.version)) or b""))
            time.sleep(0.1)
        jpeg = np.frombuffer(path.read_bytes(), "u1")
        photo = cv2.imdecode(jpeg, cv2.IMREAD_COLOR) if len(jpeg) else None
        if photo is None:
            print("no photo", row.photo)
            names.append(None), sizes.append(None)
            continue
        names.append(f"{row.split}-{count[row.split]:04}")
        count[row.split] += 1
        sizes.append(photo.shape[1::-1])
    chosen = chosen.assign(name=names, size=sizes).dropna(subset="name")
    columns = [name for name in pool.columns if name != "area"] + ["wanted"]
    chosen = pd.concat([pool, chosen.reindex(columns=columns)], ignore_index=True)
    chosen.to_parquet(args.dir / "birds.parquet", index=False)
    assert chosen.groupby("observer").split.nunique().max() == 1
    print(chosen.groupby(["split", "kind"]).size().unstack(0))


if __name__ == "__main__":
    main()
