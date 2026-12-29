# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "pillow", "polars"]
# ///
"""Compares how two versions of beaker draw eyes in prints. PLAN.md has the questions.

beaker detect --json --device cpu photos > birds.jsonl
eyes birds.jsonl OLD                     (cargo build --release -p beaker --example eyes, with print/ of the older commit)
eyes birds.jsonl NEW                     (the same with the newer one)
uv run eyes.py sheets OLD NEW OUT        draw the sheets for the judges, and write key.csv (add `lines` for only one print)
uv run eyes.py score OUT/key.csv judge-1.csv judge-2.csv
"""

import sys
from pathlib import Path

import numpy as np
import polars as pl
from PIL import Image, ImageDraw

SEED = 2612282
PAPER = (244, 238, 226)
SIDE, ROWS = 300, 4  # Two pairs in a row


def crop(path: Path, eye: dict) -> Image.Image:
    half = max(2.6 * eye["size"], 20)
    picture = Image.open(path).convert("RGB")
    left, top = round(eye["x"] - half), round(eye["y"] - half)
    piece = Image.new("RGB", (round(2 * half),) * 2, picture.getpixel((2, 2)))
    piece.paste(picture, (-left, -top))
    return piece.resize((SIDE, SIDE), Image.LANCZOS)


def sheets(old: Path, new: Path, out: Path, prints: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    dice = np.random.default_rng(SEED)
    eyes = pl.read_csv(new / "eyes.csv").with_row_index("eye")
    assert eyes.drop("eye").equals(pl.read_csv(old / "eyes.csv")), "other eyes"
    # One eye of each bird that is alone, and all in the groups, where they are different birds.
    eyes = eyes.filter((pl.col("birds") > 1) | pl.col("picture").is_first_distinct())
    pairs = [(eye, print_) for print_ in prints for eye in eyes.to_dicts()]
    key = []
    order = dice.permutation(len(pairs))
    for start in range(0, len(pairs), 2 * ROWS):
        sheet = Image.new("RGB", (6 * SIDE + 60, ROWS * (SIDE + 26)), "white")
        draw = ImageDraw.Draw(sheet)
        for place, which in enumerate(order[start : start + 2 * ROWS]):
            eye, kind = pairs[which]
            is_new_first = bool(dice.integers(2))
            number = start + place
            x, y = (place % 2) * (3 * SIDE + 60), (place // 2) * (SIDE + 26)
            versions = [new, old] if is_new_first else [old, new]
            files = [new / f"{eye['picture']:03}-photo.png"]
            files += [
                version / f"{eye['picture']:03}-{kind}.png" for version in versions
            ]
            for k, (file, title) in enumerate(
                zip(files, (f"pair {number}: photo", "A", "B"))
            ):
                sheet.paste(crop(file, eye), (x + k * SIDE, y + 22))
                draw.text((x + k * SIDE + 6, y + 2), title, fill="black", font_size=17)
            key.append(
                {
                    "pair": number,
                    "eye": eye["eye"],
                    "birds": eye["birds"],
                    "print": kind,
                    "new": "AB"[not is_new_first],
                }
            )
        sheet.save(out / f"sheet-{start // (2 * ROWS):02}.jpg", quality=92)
    pl.DataFrame(key).write_csv(out / "key.csv")
    print(len(key), "pairs")


def score(key: Path, judges: list[Path]) -> None:
    dice = np.random.default_rng(SEED)
    key = pl.read_csv(key)
    answers = [pl.read_csv(judge) for judge in judges]
    for question in ("truer", "nicer"):
        given = [key.join(own, on="pair", how="left")[question] for own in answers]
        same = np.mean([a == b for a, b in zip(*given)])
        print(
            f"\n{question}: the judges give the same answer for {same:.0%} of the pairs\n"
        )
        print(
            "| Print | Pairs | New | Equal | Old | Share of the new one |\n|---|---|---|---|---|---|"
        )
        # 1 if a judge prefers the new version, 0 for the old one, and half for neither.
        votes = np.array(
            [
                [{new: 1.0, "=": 0.5}.get(a, 0.0) for new, a in zip(key["new"], own)]
                for own in given
            ]
        )
        for name, is_in in [
            ("One line", key["print"] == "lines"),
            ("Engraving", key["print"] == "engraving"),
            ("One line, six birds", (key["print"] == "lines") & (key["birds"] > 1)),
            (
                "Engraving, six birds",
                (key["print"] == "engraving") & (key["birds"] > 1),
            ),
        ]:
            own = votes[:, is_in.to_numpy()]
            if own.size == 0:
                continue
            means = own.mean(axis=0)
            again = means[dice.integers(len(means), size=(10_000, len(means)))].mean(
                axis=1
            )
            low, high = np.percentile(again, [2.5, 97.5])
            parts = " | ".join(f"{np.mean(own == value):.0%}" for value in (1, 0.5, 0))
            print(
                f"| {name} | {len(means)} | {parts} | {means.mean():.0%} ({low:.0%} to {high:.0%}) |"
            )


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["sheets", old, new, out, *prints]:
            sheets(Path(old), Path(new), Path(out), prints or ["lines", "engraving"])
        case ["score", key, *judges]:
            score(Path(key), [Path(judge) for judge in judges])
        case _:
            sys.exit(__doc__)
