# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "opencv-python-headless", "polars"]
# ///
"""A blind labelling job: crops without names, sources or beaker's verdict.

    uv run label.py prepare FOLDER --split dev --beaker path/to/beaker
    uv run label.py read FOLDER --split dev answers-1.json answers-2.json

`prepare` lets beaker find the birds, cuts them out, and writes FOLDER/labels/<split>/page.html.
Each labeller opens the page alone, or gets the pictures and questions.json, and hands in a file of
answers. `read` reports how far two labellers agree and writes labels-<split>.parquet.
What beaker says about sharpness is dropped before anything is written.
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import polars as pl

HERE = Path(__file__).parent
SIDE = 700  # pixels of the longer side of a large bird on the screen
LARGEST = 2  # a small bird is enlarged no further, or every small bird would look soft
EACH = 90  # photos per part of each source and kind
QUESTIONS = {
    "one": {
        "sharpness": ["sharp", "a little soft", "blurred", "cannot tell"],
        "blur": ["none", "out of focus", "motion", "other or unclear"],
        "plumage": ["plain", "patterned", "cannot tell"],
        "box": ["on the head or bird", "wrong"],
    },
    "two": {
        "sharper": ["left", "right", "no difference", "not the same bird and place"]
    },
}
HELP = {
    "one": "How sharp is what the small picture shows, the head or else the whole bird, at this size? "
    "Judge blur only, not noise, light or beauty.",
    "two": "In which photo is the bird's head sharper? If there is no head, the bird.",
}


def number(*what) -> int:
    text = "|".join(["beaker-label", *map(str, what)])
    return int(hashlib.sha256(text.encode()).hexdigest()[:12], 16)


def scaled(pixels: np.ndarray, side: int) -> np.ndarray:
    scale = min(side / max(pixels.shape[:2]), LARGEST)
    how = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(pixels, None, fx=scale, fy=scale, interpolation=how)


def cut(pixels: np.ndarray, box: dict, margin: float) -> np.ndarray:
    height, width = pixels.shape[:2]
    x1, y1, x2, y2 = (box[k] for k in ("x1", "y1", "x2", "y2"))
    more = margin * max(x2 - x1, y2 - y1)
    left, top = max(int(x1 - more), 0), max(int(y1 - more), 0)
    return pixels[top : min(int(y2 + more), height), left : min(int(x2 + more), width)]


def panel(path: Path, bird: dict) -> np.ndarray:
    """The bird, and beside it the part that beaker judges."""
    pixels = cv2.imread(str(path))
    part = (bird.get("head") or bird)["bbox"]
    pictures = [
        scaled(cut(pixels, bird["bbox"], 0.1), SIDE),
        scaled(cut(pixels, part, 0.1), SIDE // 2),
    ]
    sheet = np.full((SIDE, SIDE + SIDE // 2 + 20, 3), 128, np.uint8)
    for picture, left in zip(pictures, (0, SIDE + 20)):
        height, width = picture.shape[:2]
        sheet[:height, left : left + width] = picture
    return sheet


def find_birds(beaker: str, files: list[Path], out: Path) -> dict[str, list[dict]]:
    command = [
        beaker,
        "--threads",
        "2",
        "detect",
        "--json",
        "--permissive",
        "-o",
        str(out),
    ]
    found = {}
    for i in range(0, len(files), 100):
        answer = subprocess.run(
            [*command, *map(str, files[i : i + 100])],
            capture_output=True,
            text=True,
            check=True,
        )
        for line in answer.stdout.splitlines():
            photo = json.loads(line)
            for bird in photo["birds"]:
                bird.pop("sharpness", None)
            found[photo["photo"]] = photo["birds"]
    return found


def prepare(options):
    out = options.folder / "labels" / options.split
    (out / "pictures").mkdir(parents=True, exist_ok=True)
    files = pl.read_parquet(HERE / "files.parquet").filter(
        pl.col("split") == options.split, pl.col("source").is_in(["commons", "inat"])
    )
    files = files.with_columns(
        pl.col("id").map_elements(lambda i: number("take", i), pl.Int64).alias("order")
    )
    ones = (
        files.filter(pl.col("truth").is_not_null())
        .sort("order")
        .group_by("source", "truth")
        .head(EACH)
    )
    twos = files.filter(pl.col("pair").is_not_null()).sort("order")
    paths = {
        r["id"]: options.folder / r["path"]
        for r in (*ones.rows(named=True), *twos.rows(named=True))
    }
    birds = find_birds(options.beaker, sorted(paths.values()), out)

    def birds_of(photo):
        return birds.get(str(paths[photo]), [])

    def area(bird):
        box = bird["bbox"]
        return (box["x2"] - box["x1"]) * (box["y2"] - box["y1"])

    tasks = []  # kind, photos, picture
    for photo in ones["id"]:
        if found := birds_of(photo):
            tasks.append(("one", [photo], panel(paths[photo], max(found, key=area))))
    for _, pair in twos.group_by("pair", maintain_order=True):
        left, right = pair["id"]  # in the order of a hash
        # With several birds it is not clear which two to compare.
        if len(birds_of(left)) == len(birds_of(right)) == 1:
            both = [panel(paths[p], birds_of(p)[0]) for p in (left, right)]
            tasks.append(
                (
                    "two",
                    [left, right],
                    np.hstack([both[0], np.zeros((SIDE, 20, 3), np.uint8), both[1]]),
                )
            )
    # One in ten is asked twice, to see how far a labeller agrees with himself.
    again = sorted(tasks, key=lambda t: number("again", *t[1]))[: len(tasks) // 10]
    key = []
    for repeat, (kind, photos, picture) in [(0, t) for t in tasks] + [
        (1, t) for t in again
    ]:
        name = f"{number('name', repeat, *photos):012x}"
        cv2.imwrite(
            str(out / "pictures" / f"{name}.jpg"),
            picture,
            [cv2.IMWRITE_JPEG_QUALITY, 95],
        )
        key.append({"name": name, "kind": kind, "repeat": repeat, "photos": photos})
    key.sort(key=lambda k: (k["kind"], k["name"]))
    pl.DataFrame(key).write_parquet(out / "key.parquet")
    shown = [{"name": k["name"], "kind": k["kind"]} for k in key]
    job = {"help": HELP, "questions": QUESTIONS, "pictures": shown}
    (out / "questions.json").write_text(json.dumps(job, indent=1))
    (out / "page.html").write_text(PAGE.replace("JOB", json.dumps(job)))
    print(pl.DataFrame(key).group_by("kind", "repeat").len().sort("kind", "repeat"))
    print(
        f"{len(ones)} photos and {len(twos) // 2} pairs were chosen; the rest has no or several birds"
    )


PAGE = """<!doctype html><meta charset="utf-8"><title>How sharp?</title>
<style>body{font:16px sans-serif;background:#808080;margin:12px}img{max-width:100%;display:block}
button{font-size:16px;margin:3px;padding:6px 12px}.on{background:#fc0}</style>
<p id="help"></p><img id="picture"><div id="questions"></div>
<p><button onclick="go(-1)">Back</button><button onclick="go(1)">Next</button>
<button onclick="save()">Save the answers</button> <span id="at"></span></p>
<script>
const job=JOB, store="answers"+location.pathname, $=i=>document.getElementById(i)
const answers=JSON.parse(localStorage[store]||"{}")
let i=Math.max(0,job.pictures.findIndex(p=>!answers[p.name]))
function show(){const p=job.pictures[i];$("help").textContent=job.help[p.kind]
 $("picture").src="pictures/"+p.name+".jpg";$("at").textContent=(i+1)+" of "+job.pictures.length
 $("questions").replaceChildren(...Object.entries(job.questions[p.kind]).map(([q,choices])=>{
  const row=document.createElement("div");row.append(q+": ",...choices.map(c=>{
   const b=document.createElement("button");b.textContent=c
   b.className=(answers[p.name]||{})[q]===c?"on":""
   b.onclick=()=>{(answers[p.name]??={})[q]=c;localStorage[store]=JSON.stringify(answers);show()}
   return b}));return row}))}
function go(d){i=Math.min(job.pictures.length-1,Math.max(0,i+d));show()}
function save(){const a=document.createElement("a");a.download="answers.json"
 a.href=URL.createObjectURL(new Blob([JSON.stringify(answers)]));a.click()}
show()</script>"""


def kappa(a: list, b: list) -> float:
    """Cohen's: agreement beyond chance."""
    a, b = np.array(a), np.array(b)
    chance = sum(np.mean(a == v) * np.mean(b == v) for v in set(a) | set(b))
    return (np.mean(a == b) - chance) / (1 - chance)


def read(options):
    out = options.folder / "labels" / options.split
    key = pl.read_parquet(out / "key.parquet")
    given = [json.loads(path.read_text()) for path in options.answers]
    rows = []
    for task in key.iter_rows(named=True):
        for question in QUESTIONS[task["kind"]]:
            answers = [g.get(task["name"], {}).get(question) for g in given]
            rows.append(task | {"question": question, "answers": answers})
    table = pl.DataFrame(rows)
    for (question,), asked in table.filter(pl.col("repeat") == 0).group_by("question"):
        a, b = zip(*[r[:2] for r in asked["answers"] if None not in r[:2]])
        print(
            f"{question}: {len(a)} answered by both, {np.mean(np.array(a) == b):.0%} the same, kappa {kappa(a, b):.2f}"
        )
    twice = table.filter(pl.col("repeat") == 1).join(
        table.filter(pl.col("repeat") == 0), on=["photos", "question"], suffix="_first"
    )
    for i in range(len(given)):
        same = [
            x[i] == y[i]
            for x, y in twice.select("answers", "answers_first").rows()
            if x[i] and y[i]
        ]
        print(f"labeller {i + 1} with himself: {np.mean(same):.0%} of {len(same)}")
    table.drop("name").write_parquet(HERE / f"labels-{options.split}.parquet")


def main():
    arguments = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    arguments.add_argument("step", choices=["prepare", "read"])
    arguments.add_argument("folder", type=Path)
    arguments.add_argument("answers", type=Path, nargs="*")
    arguments.add_argument(
        "--split", required=True, choices=["dev", "test1", "test2", "test3"]
    )
    arguments.add_argument("--beaker", default="beaker")
    options = arguments.parse_args()
    {"prepare": prepare, "read": read}[options.step](options)


if __name__ == "__main__":
    main()
