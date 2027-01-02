#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "pillow>=11.1"]
# ///
"""Draw all designs and backgrounds of beaker, always with the same birds.

    just look          draw everything with the current code
    just look OLD      show only what has changed since OLD, the largest changes first

OLD is a commit, or a folder with the pictures of an earlier run. Everything goes to
target/looks, or to the folder after --to: the sheets (sheet-1.jpg and so on), the birds,
and a folder with the pictures of each commit. These are kept, so only the first comparison
with a commit has to build it, which takes some minutes. Delete target/looks to start again
with new cutouts.

The sheets are only for looking, and nothing has to be updated after a change. New designs
and backgrounds appear by themselves, because the script asks beaker for them. If something
else looked wrong once, add it to the cases in `tiles`.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
# Photos in beaker-gui/examples with one bird each. Designs are drawn with all twelve and
# with the first three, and backgrounds with the first seven.
BIRDS = """red-kite killdeer-197056497 little-lorikeet madagascar-jacana puerto-rican-owl
black-headed-lapwing lesson-s-motmot boat-billed-heron brown-pelican fasciated-tiger-heron
red-capped-cardinal rock-kestrel"""
# For the cases: a small bird, two dark ones in one photo, and a photo without sky
OTHERS = "north-island-robin african-oystercatcher killdeer-197056456"
CELL = (480, 320)
SHEET = (1936, 1800)
CLEARLY = 0.001  # A tile has changed if more than this fraction of it looks different


def run(program, arguments, *more, **options):
    command = [program, *arguments.split(), *more]
    options = {"text": True, "stdout": subprocess.PIPE, **options}
    return subprocess.run(command, check=True, **options).stdout


def prepare(beaker, folder):
    """Analyzes the photos and cuts out the birds, so that this is only done once."""
    folder.mkdir()
    for name in (BIRDS + " " + OTHERS).split():
        photo = next((REPO / "beaker-gui/examples").glob(f"{name}*.webp"))
        shutil.copy(photo, folder / f"{name}.webp")

    def ask(command, *more, records=()):
        lines = "\n".join(map(json.dumps, records))
        found = run(beaker, f"{command} --json", *more, cwd=folder, input=lines)
        return [json.loads(line) for line in found.splitlines()]

    photos = sorted(path.name for path in folder.glob("*.webp"))
    photos = ask("identify -", records=ask("detect --joints", *photos))
    # A cutout is as large as its photo, so what beaker found in the photo is also true for it
    cutouts = ask("cutout -", records=photos)
    for cutout in cutouts:
        cutout["photo"] = cutout.pop("cutout")["file"]
    # A photo with many birds: a collage in which their boxes don't overlap
    plate = "collage --layout plate --size 1500x1000 --background #8fa3ad"
    single = [cutout for cutout in cutouts if len(cutout["birds"]) == 1]
    ask(f"{plate} --no-names --border 0 --shadow 0 -o many.jpg -", records=single)
    records = [*photos, *cutouts, *ask("detect --joints many.jpg")]
    records = {record["photo"]: record for record in records}
    (folder / "birds.json").write_text(json.dumps(records))


def tiles(beaker):
    """The name of each tile, and the commands that draw it, each with its birds."""
    photos = [f"{name}.webp" for name in BIRDS.split()]
    birds = {name: f"{name}_cutout.png" for name in (BIRDS + " " + OTHERS).split()}
    cutouts = [birds[name] for name in BIRDS.split()]

    def scene(background, birds):
        still = f"collage --layout scene --background {background}"
        return [
            (still, birds),
            (f"animate --seconds 8 --background {background}", birds),
        ]

    for picture in map(json.loads, run(beaker, "pictures --json").splitlines()):
        name = picture["name"]
        if "stage" in picture:
            yield f"background {name}", scene(name, cutouts[:7])
        elif picture["role"] == "background":
            yield f"background {name}", [(f"collage --background {name}", cutouts[:7])]

    designs = (
        run(beaker, "collage --help").split("--layout <")[1].split("\n\n      --")[0]
    )
    for name in re.findall(r"^ +- ([\w-]+):", designs, re.MULTILINE):
        command = f"collage --layout {name}"
        command += " --text BIRD" if name == "text" else ""
        # These two repeat a piece of a photo, which needs its background
        all_birds = photos if name in ("flower", "tiles") else cutouts
        if name != "scene":
            yield f"design {name}", [(command, all_birds), (command, all_birds[:3])]

    sizes = [birds["fasciated-tiger-heron"], birds["north-island-robin"], cutouts[2]]
    yield "case large and small birds", scene("railing", sizes)
    yield "case many birds in one photo", [("collage --layout group", ["many.jpg"])]
    yield "case many birds in a scene", scene("dunes", ["many.jpg"])
    yield "case own photo without sky", scene("killdeer-197056456.webp", cutouts[3:7])
    sitting = [birds["red-capped-cardinal"], cutouts[2], cutouts[4], cutouts[6]]
    yield "case birds on a wire", scene("clouds", sitting)
    dark = ["african-oystercatcher.webp", birds["fasciated-tiger-heron"]]
    yield "case dark birds in front of trees", scene("woods", dark)


def draw(beaker, home, records, to, tile):
    """Saves a tile, with one cell for each picture and three for each animation."""
    name, commands = tile
    cells = []
    for command, birds in commands:
        kind = "gif" if command.startswith("animate") else "png"
        file = (to / f"{name}.{kind}").resolve()
        command += f" --threads 1 --size {CELL[0]}x{CELL[1]} - -o"
        options = {
            "cwd": home,
            "env": {**os.environ, "RAYON_NUM_THREADS": "1"},
            "input": "\n".join(json.dumps(records[bird]) for bird in birds),
            "stderr": subprocess.PIPE,
        }
        try:
            run(beaker, command, file, **options)
        except subprocess.CalledProcessError as error:
            print(f"{name}: {error.stderr.strip().splitlines()[-1]}")
            cells.append(Image.new("RGB", CELL, "gray"))
            continue
        picture = Image.open(file)
        frames = getattr(picture, "n_frames", 1)
        moments = [frames // 6, frames // 2, frames * 5 // 6] if frames > 1 else [0]
        for frame in moments:
            picture.seek(frame)
            cells.append(picture.convert("RGB"))
        file.unlink()
    beside(cells).save(to / f"{name}.jpg", quality=92)


def beside(pictures, gap=0):
    width = sum(picture.width + gap for picture in pictures) - gap
    row, x = Image.new("RGB", (width, pictures[0].height), "white"), 0
    for picture in pictures:
        row.paste(picture, (x, 0))
        x += picture.width + gap
    return row


def draw_all(source, name, folder):
    """Draws all tiles with the code in `source`, and returns the folder with them."""
    # With one build folder for both versions, cargo would not notice that the source files
    # have changed, and use the program of the other version
    usual = Path(os.environ.get("CARGO_TARGET_DIR") or REPO / "target")
    target = usual if source == REPO else folder / "build"
    env = {**os.environ, "CARGO_TARGET_DIR": str(target)}
    run("cargo", "build --profile fast --bin beaker", cwd=source, env=env)
    beaker = (target / "fast/beaker").resolve()
    home, part = folder / "birds", folder / "part"
    if not (home / "birds.json").exists():
        shutil.rmtree(home, ignore_errors=True)
        prepare(beaker, home)
    records = json.loads((home / "birds.json").read_text())
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir()
    threads = int(os.environ.get("RAYON_NUM_THREADS") or os.cpu_count())
    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(partial(draw, beaker, home, records, part), tiles(beaker)))
    return part.rename(folder / name)


def changed(before, after):
    """The fraction that looks different. In small pictures, the noise of GIFs is gone."""
    before, after = (np.asarray(tile.reduce(4), int) for tile in (before, after))
    if before.shape != after.shape:
        return 1.0
    return (abs(before - after).max(axis=2) > 24).mean()


def save_sheets(title, tiles, folder):
    """Places the tiles one after the other, like words, on as many sheets as they need."""
    for old in folder.glob("sheet-*.jpg"):
        old.unlink()
    font, sheets, x, y = ImageFont.load_default(14), [], 0, 0
    for name, tile in tiles:
        if x + tile.width > SHEET[0]:
            x, y = 0, y + tile.height + 24
        if not sheets or y + tile.height > SHEET[1]:
            sheets.append(Image.new("RGB", SHEET, "white"))
            x, y = 0, 44
            title_here = f"{title} (sheet {len(sheets)})"
            ImageDraw.Draw(sheets[-1]).text((4, 3), title_here, "black", font)
        ImageDraw.Draw(sheets[-1]).text((x + 4, y - 19), name, "black", font)
        sheets[-1].paste(tile, (x, y))
        x += tile.width + 8
    if sheets:
        sheets[-1] = sheets[-1].crop((0, 0, SHEET[0], y + tile.height))
    for number, sheet in enumerate(sheets, 1):
        sheet.save(folder / f"sheet-{number}.jpg", quality=88)
    print(f"{title}: {len(sheets)} sheets in {folder}")


def main():
    about = {"description": __doc__, "formatter_class": argparse.RawTextHelpFormatter}
    parser = argparse.ArgumentParser(**about)
    parser.add_argument("old", nargs="?", help="a commit, or a folder with pictures")
    parser.add_argument("--to", type=Path, default=REPO / "target/looks")
    args = parser.parse_args()
    folder = args.to.resolve()
    folder.mkdir(parents=True, exist_ok=True)

    def commit(name):
        return run("git", "rev-parse --short=8", f"{name}^{{commit}}", cwd=REPO).strip()

    name = commit("HEAD")
    if run("git", "status --porcelain --untracked-files=no", cwd=REPO):
        name += "-changed"
        shutil.rmtree(folder / name, ignore_errors=True)
    new = folder / name
    if not new.exists():
        draw_all(REPO, name, folder)
    if not args.old:
        names = sorted(path.stem for path in new.glob("*.jpg"))
        pairs = [(name, Image.open(new / f"{name}.jpg").reduce(2)) for name in names]
        return save_sheets(f"All {len(names)} tiles of {name}", pairs, folder)

    old = Path(args.old)
    if not old.is_dir():
        old = folder / commit(args.old)
        source = folder / "source"
    if not old.exists():
        if not source.exists():
            run("git", "worktree add --quiet --force --detach", source, cwd=REPO)
        run("git", "checkout --quiet --detach", old.name, cwd=source)
        draw_all(source, old.name, folder)
    names = sorted({path.name for tiles in (old, new) for path in tiles.glob("*.jpg")})
    found = []
    for file in names:
        # A new design has an empty place before it, and one that is gone has one after it
        tiles = [
            Image.open(of / file) if (of / file).exists() else None for of in (old, new)
        ]
        empty = Image.new("RGB", next(filter(None, tiles)).size, "gray")
        before, after = (tile or empty for tile in tiles)
        share = changed(before, after)
        if share > CLEARLY:
            pair = beside([before.reduce(2), after.reduce(2)], gap=8)
            found.append((share, f"{Path(file).stem}: {share:.1%}", pair))
    found.sort(key=lambda tile: -tile[0])
    title = f"{len(found)} of {len(names)} have changed from {old.name} to {name}"
    return save_sheets(title, [tile[1:] for tile in found], folder)


if __name__ == "__main__":
    main()
