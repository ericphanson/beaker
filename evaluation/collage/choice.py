# /// script
# requires-python = ">=3.12"
# dependencies = ["httpx", "numpy>=2", "pillow", "polars"]
# ///
"""Tests how beaker chooses one bird of each species for a collage, as described in PLAN.md.

    alias choice="uv run --with-requirements choice.py python -I choice.py"
    choice dev                  compare rules on the validation birds
    choice find TABLES SEEN     find people with several photos of one species, and write species.csv
    choice photos DIR           download the photos to DIR/photos
    choice sheets DIR OUT KEY   write OUT/sheet-01.png and so on, and which number is which bird to KEY
    choice examples DIR OUT ID...   write OUT/examples.png with these birds
    choice score DIR KEY JUDGE1 JUDGE2   compare the choices with the answers of the judges

Between `photos` and `sheets`, beaker runs in DIR:

    beaker detect --json --device cpu photos > birds.jsonl
    choose birds.jsonl cutouts > chosen.jsonl    (cargo build --release -p beaker --example choose)

choices/scored and choices/corrected have the chosen.jsonl of the test, choice-key.csv and labels/choice-judge-*.csv the answers.

`dev` reads traces.csv: what `choose --facts` measured for the 618 birds of birds.csv, and `sees`, which orders the birds of a
species as `Worth` does in beaker.

TABLES has photos.parquet of `models/species/training/table.py`. SEEN is a text file with the numbers of photos on iNaturalist that somebody has
looked at, or that another evaluation uses. KEY must not be where the judges are.
"""

import argparse
import csv
import json
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import polars as pl
from PIL import Image, ImageDraw, ImageFont, ImageOps

HERE = Path(__file__).resolve().parent
SPECIES = HERE / "species.csv"
SEED = 2612281
AGENT = {"User-Agent": "bird-photo-examples/1.0"}
LICENSES = {"cc0", "cc-by", "cc-by-nc"}
# At most this many people with the same species
SAME = 3
# The classifier never learns from people whose number has one of these values, as in `models/species/training/table.py`.
UNSEEN = 12

COLUMNS, ROWS = 3, 6
CUTOUT, PHOTO, HIGH, GAP, HEAD = 300, 270, 300, 10, 22
GROUND, PAPER, INK, FRAME = (196, 208, 203), (255, 255, 255), (30, 30, 30), (255, 210, 0)
# All birds have the same size to the eye, as in a collage, unless that would enlarge them more than twice.
UNIT, ENLARGED = 140, 2.0
# How much of the photo is shown around the box, as a fraction of its longer side
AROUND = 0.6
REPEATS = 16
APART = 5

TIMES = 10_000
WAYS = {"before": "commit f6ba460", "after": "new choice, new rules", "old_rules": "new choice, today's rules"}


# The species of the simulation, each with 3 to 6 validation birds, and how many are in one collage
MADE_UP, TOGETHER, TRIES, FEW = 12_000, 12, 4, 6


def dev() -> None:
    """How the rules, and the choices that depend on them, do on the validation birds."""
    labels = pl.concat(
        [pl.read_csv(HERE / "labels" / f"{part}.csv", infer_schema_length=None) for part in ("dev", "test")]
    )
    birds = pl.read_csv(HERE / "birds.csv", infer_schema_length=None).select("id", "source", "weight")
    birds = birds.join(labels, on="id", validate="1:1").join(pl.read_csv(HERE / "traces.csv"), on="id", validate="1:1")
    birds = birds.sort("id")
    column = lambda name: birds[name].to_numpy()

    def says(judge: int) -> np.ndarray:
        is_missing = birds[f"reason_{judge}"].is_in(["cut off", "hidden", "bad cutout"]).fill_null(False).to_numpy()
        return is_missing & (column(f"judge_{judge}") != "keep")

    missing = says(1) & says(2)
    is_bad = missing & ((column("judge_1") == "leave out") | (column("judge_2") == "leave out"))
    whole = (column("label") == "wanted") & ~says(1) & ~says(2)
    is_headless = ~column("has_head")

    def rules(largest: float = 0.95, gaps: float = 0.02, cut: float = 0.15) -> np.ndarray:
        return (column("largest") < largest) | (column("gaps") > gaps) | (column("cut") > cut) | is_headless

    old = birds["old_rules"].is_not_null().to_numpy() | is_headless
    sets = {
        "today's rules": old,
        "limits of 8d613e3": rules(0.85, 9, 0.15),
        "**new rules**": rules(),
        "without the largest piece": rules(largest=0),
        "largest piece 90%": rules(largest=0.9),
        "largest piece 97.5%": rules(largest=0.975),
        "without gaps": rules(gaps=9),
        "gaps 1%": rules(gaps=0.01),
        "gaps 4%": rules(gaps=0.04),
        "without the edge of the photo": rules(cut=9),
        "edge 7.5%": rules(cut=0.075),
        "edge 30%": rules(cut=0.3),
        "without the head": rules()
        & ~(is_headless & (column("largest") >= 0.95) & (column("gaps") <= 0.02) & (column("cut") <= 0.15)),
    }
    new = sets["**new rules**"]
    dice = np.random.default_rng(SEED)
    counts = dice.multinomial(len(birds), [1 / len(birds)] * len(birds), TIMES)

    def rate(values: np.ndarray, among: np.ndarray) -> str:
        rates = counts @ (values * among) / (counts @ among)
        low, high = 100 * np.quantile(rates, [0.025, 0.975])
        return f"{100 * (values * among).sum() / among.sum():.1f} ({low:.1f} to {high:.1f})"

    print(
        f"{missing.sum()} birds with a missing part, {is_bad.sum()} of them so that a judge left them out, {whole.sum()} whole\n"
    )
    print(
        "| Rules | Rejects birds with a missing part | of those left out | Difference from the new rules | Rejects whole birds |"
    )
    print("|---|---|---|---|---|")
    for name, rejected in sets.items():
        less = rate(rejected.astype(int) - new, missing)
        print(f"| {name} | {rate(rejected, missing)} | {rate(rejected, is_bad)} | {less} | {rate(rejected, whole)} |")

    # Made-up species of ordinary birds, drawn by their weights
    weights = column("weight") * (column("source") == "inat")
    merit = np.lexsort((birds["sees"].fill_null(0).to_numpy(), column("has_head"), column("confidence") >= 0.7))
    merit = np.argsort(merit)  # the rank of each bird: higher is better
    looks_whole = column("has_head") & ~column("is_at_edge")
    species = [
        dice.choice(len(birds), dice.integers(3, 7), replace=False, p=weights / weights.sum()) for _ in range(MADE_UP)
    ]
    has_whole = np.array([whole[one].any() for one in species])

    def chosen(rejected: np.ndarray) -> np.ndarray:
        """The first of four birds that the rules accept, or -1."""
        orders = [
            sorted(one, key=lambda bird: (looks_whole[bird], merit[bird]), reverse=True)[:TRIES] for one in species
        ]
        return np.array([next((bird for bird in order if not rejected[bird]), -1) for order in orders])

    best = np.array([one[merit[one].argmax()] for one in species])
    left = best.copy()
    for start in range(0, MADE_UP, TOGETHER):
        flawed = [k for k in range(start, start + TOGETHER) if old[best[k]]]
        left[flawed[max(0, FEW - (TOGETHER - len(flawed))) :]] = -1
    print(f"\n{MADE_UP} made-up species of 3 to 6 ordinary birds:\n")
    print(
        "| | Shown with a missing part | so that a judge left it out | Lost, of those with a whole bird |\n|---|---|---|---|"
    )
    ways = {
        "best bird, fewer than six species": best,
        f"best bird, {TOGETHER} species (f6ba460)": left,
        "new choice, today's rules": chosen(old),
        "new choice, limits of 8d613e3": chosen(sets["limits of 8d613e3"]),
        "**new choice, new rules**": chosen(new),
    }
    for name, birds_shown in ways.items():
        is_shown = birds_shown >= 0
        parts = [100 * (is_shown & what[birds_shown]).mean() for what in (missing, is_bad)]
        lost = 100 * (~is_shown & has_whole).sum() / has_whole.sum()
        print(f"| {name} | {parts[0]:.1f}% | {parts[1]:.1f}% | {lost:.1f}% |")


def order_of(rows: list, *seed: object) -> list:
    rows = list(rows)
    random.Random(" ".join(map(str, (SEED, *seed)))).shuffle(rows)
    return rows


def find(tables: Path, seen: Path, wanted: int) -> None:
    """Needs `uv run --with duckdb`. New observations change what it draws, so species.csv is the sample."""
    import duckdb

    table = duckdb.read_parquet(str(tables / "photos.parquet"))
    known = {row[0] for row in table.query("t", "select distinct observer from t").fetchall()}
    used = {row[0] for row in table.query("t", "select distinct photo from t").fetchall()}
    used |= {int(line) for line in seen.read_text().split() if line.isdigit()}
    client = httpx.Client(headers=AGENT, timeout=60)

    def ask(**query: object) -> list[dict]:
        """At most one request per second, as iNaturalist asks for."""
        query |= {"iconic_taxa": "Aves", "photos": "true", "quality_grade": "research", "order_by": "id"}
        query |= {"photo_license": ",".join(sorted(LICENSES)), "d1": "2018-01-01", "d2": "2025-12-31"}
        for wait in (1.1, 20, 60, 180):
            time.sleep(wait)
            answer = client.get("https://api.inaturalist.org/v1/observations", params=query)
            if answer.is_success:
                return [each for each in answer.json()["results"] if is_fine(each)]
        raise SystemExit("no answer")

    def is_fine(each: dict) -> bool:
        """A living bird, as far as anybody has said, and not only a feather, a nest or tracks."""
        said = {(a["controlled_attribute_id"], a["controlled_value_id"]) for a in each.get("annotations", [])}
        is_bird = (17, 19) not in said and all(value == 24 for what, value in said if what == 22)
        return is_bird and each["taxon"]["rank"] in ("species", "subspecies")

    def is_unseen(person: int) -> bool:
        return duckdb.execute("select hash(?::INT) % 100", [person]).fetchone()[0] < UNSEEN

    dice, asked, rows, per = random.Random(SEED), set(), [], Counter()
    while len(asked) < wanted:
        for one in ask(per_page=200, order="asc", id_above=dice.randrange(20_000_000, 335_000_000)):
            person = one["user"]["id"]
            kind = one["taxon"].get("min_species_taxon_id") or one["taxon"]["id"]
            is_new = person not in known and one["user"]["created_at"] >= "2018" and is_unseen(person)
            if not is_new or per[kind] == SAME:
                continue
            known.add(person)
            own = order_of(ask(per_page=100, order="desc", user_id=person, taxon_id=kind), person)
            own = [(each, photo) for each in own for photo in each["photos"] if photo["license_code"] in LICENSES]
            own = own[: dice.choice([3, 4, 5, 6])]
            if len(own) < 3 or any(photo["id"] in used for _, photo in own):
                continue
            per[kind] += 1
            name = f"{len(asked):03}"
            asked.add(name)
            for number, (each, photo) in enumerate(own, 1):
                url = photo["url"].replace("/square.", "/original.")
                rows.append((name, number, one["taxon"]["name"], each["id"], photo["license_code"], url))
    columns = ["group", "number", "species", "observation", "license", "url"]
    pl.DataFrame(rows, schema=columns, orient="row").write_csv(SPECIES)


def download(folder: Path) -> None:
    def get(row: dict) -> str | None:
        path = folder / "photos" / row["group"] / f"{row['number']}{Path(row['url']).suffix}"
        path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(3):
            if path.exists():
                return None
            try:
                path.write_bytes(client.get(row["url"]).raise_for_status().content)
            except httpx.HTTPError:
                time.sleep(2)
        return row["url"]

    rows = csv.DictReader(SPECIES.open())
    with httpx.Client(headers=AGENT, timeout=60) as client, ThreadPoolExecutor(4) as threads:
        gone = [url for url in threads.map(get, rows) if url]
    print(len(gone), "photos are gone", *gone)


def read(folder: Path) -> tuple[list[dict], dict[str, dict]]:
    """The species and the birds in the output of `choose`."""
    lines = [json.loads(line) for line in (folder / "chosen.jsonl").open()]
    species = [line for line in lines if "species" in line]
    return species, {line["id"]: line for line in lines if "id" in line}


def cell(folder: Path, bird: dict, name: str) -> Image.Image:
    """The cutout, and the part of the photo around the bird with a box."""
    picture = Image.new("RGB", (CUTOUT + PHOTO + GAP, HEAD + HIGH), PAPER)
    draw = ImageDraw.Draw(picture)
    draw.text((2, 1), name, INK, ImageFont.load_default(18))

    cutout = Image.open(folder / "cutouts" / (bird["id"] + ".png")).convert("RGBA")
    area = np.asarray(cutout.getchannel("A"), dtype=float).sum() / 255
    unit = area**0.3 * (max(cutout.size) / 2) ** 0.4
    scale = min(UNIT / unit, (CUTOUT - 8) / max(cutout.size), ENLARGED)
    size = [max(1, round(side * scale)) for side in cutout.size]
    # Hidden colors must not bleed into the edges.
    cutout = cutout.convert("RGBa").resize(size, Image.Resampling.LANCZOS).convert("RGBA")
    ground = Image.new("RGB", (CUTOUT, HIGH), GROUND)
    ground.paste(cutout, ((CUTOUT - size[0]) // 2, (HIGH - size[1]) // 2), cutout)
    picture.paste(ground, (0, HEAD))

    photo = ImageOps.exif_transpose(Image.open(folder / bird["photo"])).convert("RGB")
    left, top, right, bottom = bird["box"]
    room = AROUND * max(right - left, bottom - top)
    part = [left - room, top - room, right + room, bottom + room]
    part = [round(min(max(at, 0), side)) for at, side in zip(part, photo.size * 2)]
    small = photo.crop(part)
    scale = min(PHOTO / small.width, HIGH / small.height)
    small = small.resize([max(1, round(side * scale)) for side in small.size], Image.Resampling.LANCZOS)
    box = [(at - part[k % 2]) * scale for k, at in enumerate(bird["box"])]
    box = [max(0, box[0] - 2), max(0, box[1] - 2), min(small.width - 1, box[2] + 2), min(small.height - 1, box[3] + 2)]
    ImageDraw.Draw(small).rectangle(box, outline=FRAME, width=1)
    picture.paste(small, (CUTOUT + GAP, HEAD + (HIGH - small.height) // 2))
    return picture


def sheet(cells: list[Image.Image]) -> Image.Image:
    wide, high = cells[0].size
    rows = -(-len(cells) // COLUMNS)
    picture = Image.new("RGB", (COLUMNS * (wide + 2 * GAP), rows * (high + GAP)), PAPER)
    for k, each in enumerate(cells):
        picture.paste(each, (k % COLUMNS * (wide + 2 * GAP) + GAP, k // COLUMNS * (high + GAP)))
    return picture


def asked(species: list[dict]) -> set[str]:
    """Every bird that one of the ways chose, and those that were tried for a species without a bird."""
    birds = {one[way]["bird"] for one in species for way in WAYS}
    birds |= {bird for one in species if not one["after"]["bird"] for bird in one["tried"]}
    return birds - {None}


def sheets(folder: Path, out: Path, key: Path) -> None:
    species, birds = read(folder)
    names = order_of(sorted(bird for bird in asked(species) if birds[bird]["is_clear"]))
    each = COLUMNS * ROWS
    # The second showing of a bird goes to a place that is far enough from the first.
    dice = random.Random(SEED)
    for name in dice.sample(names[: len(names) // 2], min(REPEATS, len(names) // 4)):
        first = names.index(name) + (APART + 1) * each + REPEATS
        names.insert(dice.randrange(min(first, len(names)), len(names) + 1), name)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for start in range(0, len(names), each):
        page = names[start : start + each]
        file = f"sheet-{start // each + 1:02}.png"
        cells = [cell(folder, birds[name], str(start + k + 1)) for k, name in enumerate(page)]
        sheet(cells).save(out / file, optimize=True)
        rows += [(start + k + 1, file, name) for k, name in enumerate(page)]
    key.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows, schema=["number", "sheet", "id"], orient="row").write_csv(key)
    print(rows[-1][1], len(rows), "numbers,", len(set(names)), "birds")


def examples(folder: Path, out: Path, *names: str) -> None:
    birds = read(folder)[1]
    cells = [cell(folder, birds[name], f"Example {chr(65 + k)}") for k, name in enumerate(names)]
    out.mkdir(parents=True, exist_ok=True)
    sheet(cells).save(out / "examples.png", optimize=True)


def answers(key: Path, path: Path) -> tuple[dict[str, str], dict[str, str], list[bool]]:
    """The answers and the reasons by bird. If a bird came up twice, the first answer counts, and the third result says
    whether the second was the same."""
    given = {int(row["number"]): row for row in csv.DictReader(path.open())}
    shown = list(csv.DictReader(key.open()))
    assert sorted(given) == sorted(int(row["number"]) for row in shown), path
    said, reasons, same = {}, {}, []
    for row in shown:
        answer = given[int(row["number"])]
        assert answer["missing"] in ("yes", "a little", "no"), answer
        if row["id"] in said:
            same.append(said[row["id"]] == answer["missing"])
        said.setdefault(row["id"], answer["missing"])
        reasons.setdefault(row["id"], answer["reason"])
    return said, reasons, same


def verdict(*said: str) -> str:
    if "yes" in said and "no" not in said:
        return "missing"
    if "no" in said and "yes" not in said:
        return "whole"
    return "disputed"


def score(folder: Path, key: Path, *judges: Path, unjudged: str | None = None) -> None:
    species, _ = read(folder)
    said = [answers(key, path) for path in judges]
    is_same = [said[0][0][bird] == said[1][0][bird] for bird in said[0][0]]
    print(f"The judges gave the same answer for {np.mean(is_same):.0%} of {len(is_same)} birds.")
    for number, (_, _, same) in enumerate(said, 1):
        print(f"Judge {number} gave the same answer again for {sum(same)} of {len(same)} birds.")
    verdicts = {bird: verdict(said[0][0][bird], said[1][0][bird]) for bird in said[0][0]}
    print("Birds:", dict(Counter(verdicts.values())), "\n")
    if unjudged:
        others = {one[way]["bird"] for one in species for way in WAYS} - verdicts.keys() - {None}
        verdicts |= dict.fromkeys(others, unjudged)
        print(f"No judge saw these birds, which count as {unjudged}:", *sorted(others), "\n")

    # With fewer than six species, f6ba460 left out no bird.
    for one in species:
        one["few"] = one["before"] | {"left_out": None}
    ways = {"before": WAYS["before"], "few": "the same with fewer than six species"} | WAYS

    def shown(one: dict, way: str) -> str | None:
        return None if one[way]["left_out"] else one[way]["bird"]

    def is_lost(one: dict, way: str) -> bool:
        """Left out because of a missing part, and not because the collage found it too small or blurred."""
        return not shown(one, way) and one[way]["left_out"] not in ("too_small", "blurred")

    missing = {way: np.array([verdicts.get(shown(one, way)) == "missing" for one in species]) for way in ways}
    lost = {way: np.array([is_lost(one, way) for one in species]) for way in ways}
    judged = [{one[way]["bird"] for way in WAYS} | set(one["tried"]) for one in species]
    has_whole = np.array([any(verdicts.get(bird) == "whole" for bird in birds) for birds in judged])

    # Every species is from another person, so resampling species also resamples people.
    counts = np.random.default_rng(SEED).multinomial(len(species), [1 / len(species)] * len(species), TIMES)

    def rate(values: np.ndarray, among: np.ndarray | None = None) -> str:
        among = np.ones(len(species)) if among is None else among
        rates = counts @ (values * among) / (counts @ among)
        low, high = 100 * np.quantile(rates, [0.025, 0.975])
        return f"{100 * (values * among).sum() / among.sum():.1f} ({low:.1f} to {high:.1f})"

    print(f"{len(species)} species, {has_whole.sum()} with a whole bird. Percentages with 95% intervals:\n")
    print("| | Shown with a missing part | Lost, of those with a whole bird | Shown |\n|---|---|---|---|")
    for way, name in ways.items():
        is_shown = np.array([shown(one, way) is not None for one in species])
        print(f"| {name} | {rate(missing[way])} | {rate(lost[way], has_whole)} | {is_shown.sum()} |")
    print("\nDifferences in what is shown with a missing part:\n")
    for one, other in (("after", "before"), ("after", "few"), ("after", "old_rules"), ("old_rules", "before")):
        difference = missing[one].astype(int) - missing[other]
        print(f"- {ways[one]}, compared with {ways[other]}: {rate(difference)}")
    # A species is an error if it is shown with a missing part, or lost although it has a whole bird.
    errors = {way: missing[way] | lost[way] & has_whole for way in WAYS}
    difference = errors["after"].astype(int) - errors["old_rules"]
    print(f"- errors with the new rules, compared with today's in the same choice: {rate(difference)}")
    print("\n| Reason | " + " | ".join(WAYS.values()) + " |\n|---" + "|---" * len(WAYS) + "|")
    for reason in ("hidden", "cut off", "bad cutout"):
        numbers = [
            sum(reason in (r[1].get(shown(one, way)) for r in said) for one, bad in zip(species, missing[way]) if bad)
            for way in WAYS
        ]
        print(f"| {reason} | " + " | ".join(map(str, numbers)) + " |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("step", choices=["dev", "find", "photos", "sheets", "examples", "score"])
    parser.add_argument("args", nargs="*")
    parser.add_argument("--species", type=int, default=215, help="how many to find")
    parser.add_argument("--unjudged", choices=["whole", "missing"], help="how to count birds that no judge saw")
    options = parser.parse_args()
    paths = [Path(arg) for arg in options.args]
    match options.step:
        case "dev":
            dev()
        case "find":
            find(*paths, options.species)
        case "photos":
            download(*paths)
        case "sheets":
            sheets(*paths)
        case "examples":
            examples(*paths[:2], *options.args[2:])
        case "score":
            score(*paths, unjudged=options.unjudged)


if __name__ == "__main__":
    main()
