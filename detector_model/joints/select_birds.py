"""Choose the birds whose joints get labels, and make the pages for the labelers.

    python select_birds.py DIR held --photos PHOTOS --pages PAGES
    python select_birds.py DIR train --photos PHOTOS --pages PAGES

Reads candidates.parquet and screened.jsonl of screen.py in DIR, and writes DIR/birds.parquet: 200 birds for the test, 100
for dev and 600 for training. The photos go to PHOTOS, and a square page with rulers for each bird to PAGES.
"""

import argparse
import io
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from screen import LEGS, address, area, read

# Flying, long-legged and other birds, in this order.
SIZES = {"test": (80, 30, 90), "dev": (40, 15, 45), "train": (240, 90, 270)}
KINDS = ["flying", "long legs", "other"]
LEAST = 200  # pixels of the longer side
SMALLEST = 0.12  # the longer side as a fraction of that of the photo
SIDE, EDGE = 640, 40  # of a page: the picture and the rulers
AROUND = 1.2  # the picture shows this many times the longer side of the bird


def usable(line: dict, sizes: dict) -> dict | None:
    """The largest bird of a photo, if it can be used: large enough, whole, and not behind another one. `sizes` has the
    longer side of each original."""
    if not line["birds"]:
        return None
    bird, *others = line["birds"]
    x0, y0, x1, y1 = bird["box"]
    longest = max(line["width"], line["height"])
    side = max((x1 - x0) * line["width"], (y1 - y0) * line["height"]) / longest
    is_whole = min(x0, y0) > 0.008 and max(x1, y1) < 0.992
    for other in others:
        a, b = bird["box"], other["box"]
        both = [max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]
        if area(both) > 0.15 * area(a):
            return None
    is_small = side < SMALLEST or side * sizes[line["photo"]] < LEAST
    if is_small or not is_whole or bird["score"] < 0.6:
        return None
    # The large version has 1024 pixels, and is enough for a large bird.
    version = "large" if side * 1024 >= LEAST else "original"
    return {"photo": line["photo"], "side": side, "version": version, **bird}


def choose(table: pd.DataFrame, sizes: dict, most: int, rng) -> pd.DataFrame:
    """One bird per photographer, and at most `most` per family and kind. If there are too few, photographers of the last
    split give a second one."""
    table = table.sample(frac=1, random_state=rng)
    chosen, taken = [], set()
    for k, kind in enumerate(KINDS):
        few = table[(table.kind == kind) & ~table.observer.isin(taken)]
        few = few.drop_duplicates("observer")
        # Families take turns, so that rare ones are in every part.
        few = few.assign(turn=few.groupby("family").cumcount())
        few = few[few.turn < most].sort_values("turn", kind="stable")
        want = {split: size[k] for split, size in sizes.items()}
        few = few.head(sum(want.values()))
        # The last split gets fewer if there are too few.
        splits = np.repeat(list(want), list(want.values()))[: len(few)]
        few = few.assign(split=rng.permutation(splits))
        short = sum(want.values()) - len(few)
        if short:
            last = few[few.split == splits[-1]]
            more = table[(table.kind == kind) & table.observer.isin(last.observer)]
            more = more[~more.photo.isin(few.photo)].drop_duplicates("observer")
            few = pd.concat([few, more.head(short).assign(split=splits[-1])])
            print(f"{kind}: {short} too few, {min(short, len(more))} second photos")
        taken |= set(few.observer)
        chosen.append(few)
    return pd.concat(chosen)


def around(box) -> list[int]:
    """The square that the picture of a bird shows, in pixels."""
    x0, y0, x1, y1 = box
    half = max(x1 - x0, y1 - y0) / 2 * AROUND
    x, y = (x0 + x1) / 2, (y0 + y1) / 2
    return [round(v) for v in (x - half, y - half, x + half, y + half)]


def page(photo: Image.Image, box) -> tuple[Image.Image, list[float]]:
    """A square picture of the bird with rulers from 0 to 100, and the part of the photo in it, in pixels."""
    part = around(np.array(box) * [*photo.size, *photo.size])
    seen = photo.crop(part).resize((SIDE, SIDE), Image.Resampling.LANCZOS)
    whole = Image.new("RGB", (SIDE + EDGE, SIDE + EDGE), "white")
    whole.paste(seen, (EDGE, EDGE))
    draw, font = ImageDraw.Draw(whole, "RGBA"), ImageFont.load_default(15)
    for k in range(11):
        at = EDGE + SIDE // 10 * k
        draw.line([at, EDGE, at, SIDE + EDGE], fill=(255, 255, 255, 90))
        draw.line([EDGE, at, SIDE + EDGE, at], fill=(255, 255, 255, 90))
        draw.text((at - (4 if k < 10 else 24), 18), str(k * 10), "black", font)
        draw.text((6, at - (8 if k < 10 else 18)), str(k * 10), "black", font)
    return whole, part


def smaller(jpeg: bytes) -> bytes:
    """Large files with a JPEG quality of 85, which saves half of the space."""
    if len(jpeg) < 400_000:
        return jpeg
    out = io.BytesIO()
    Image.open(io.BytesIO(jpeg)).convert("RGB").save(out, "JPEG", quality=85)
    return min(jpeg, out.getvalue(), key=len)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dir", type=Path)
    parser.add_argument("part", choices=["held", "train"], help="held is dev and test")
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--pages", type=Path, required=True)
    args = parser.parse_args()
    photos = pd.read_parquet(args.dir / "candidates.parquet")
    sizes = photos.set_index("photo")[["width", "height"]].max(axis=1).to_dict()
    lines = map(json.loads, (args.dir / "screened.jsonl").open())
    birds = [usable(line, sizes) for line in lines]
    table = pd.DataFrame([bird for bird in birds if bird]).merge(photos, on="photo")
    is_flying = (table.pose == "flying") & (table.sure > 0.6)
    table["kind"] = np.select([is_flying, table.family.isin(LEGS)], KINDS[:2], KINDS[2])
    print(table.groupby(["part", "kind"]).agg({"photo": "size", "observer": "nunique"}))
    rng = np.random.default_rng(8)
    who = set(table.observer[table.part == "held"])
    table = table[(table.part == "held") | ~table.observer.isin(who)]
    splits = ["test", "dev"] if args.part == "held" else ["train"]
    table = table[table.part == args.part]
    most = 18 if args.part == "held" else 20
    chosen = choose(table, {name: SIZES[name] for name in splits}, most, rng)
    chosen = chosen.sample(frac=1, random_state=rng)
    order = {split: k for k, split in enumerate(SIZES)}
    chosen = chosen.sort_values("split", key=lambda s: s.map(order), kind="stable")
    args.photos.mkdir(parents=True, exist_ok=True)
    args.pages.mkdir(parents=True, exist_ok=True)
    names, parts, sizes = [], [], []
    count = dict.fromkeys(SIZES, 0)
    for row in chosen.itertuples():
        path = args.photos / f"{row.photo}.jpg"
        if not path.exists():
            path.write_bytes(smaller(read(address(row, row.version)) or b""))
            time.sleep(0.25)
        jpeg = np.frombuffer(path.read_bytes(), "u1")
        photo = cv2.imdecode(jpeg, cv2.IMREAD_COLOR) if len(jpeg) else None
        if photo is None:
            print("no photo", row.photo)
            names.append(None), parts.append(None), sizes.append(None)
            continue
        picture, part = page(Image.fromarray(photo[..., ::-1]), row.box)
        name = f"{row.split}-{count[row.split]:04}"
        count[row.split] += 1
        picture.save(args.pages / f"{name}.jpg", quality=88)
        names.append(name), parts.append(part), sizes.append(photo.shape[1::-1])
    chosen = chosen.assign(name=names, area=parts, size=sizes).dropna(subset="name")
    columns = "name split kind photo extension license observer family species version side box score pose sure area size"
    chosen, out = chosen[columns.split()], args.dir / "birds.parquet"
    if out.exists():
        before = pd.read_parquet(out)
        chosen = pd.concat([before[~before.split.isin(splits)], chosen])
    chosen.to_parquet(out, index=False)
    print(chosen.groupby(["split", "kind"]).agg({"name": "size", "family": "nunique"}))


if __name__ == "__main__":
    main()
