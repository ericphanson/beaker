# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "pyarrow", "scipy"]
# ///
"""Run beaker on the photos of a part, and compare what it says with the labels.

    uv run models/detector/evaluation/score.py run --data DIR --part dev --program BEAKER NAME [--rules RULES]
    uv run models/detector/evaluation/score.py run ... all                   what variants.txt lists for the part
    uv run models/detector/evaluation/score.py same --data DIR --part dev NAME NAME      do they say the same?
    uv run models/detector/evaluation/score.py show --data DIR --part dev NAME[:LOOK] ... [--open] [--csv FILE]
    uv run models/detector/evaluation/score.py show ... all                  the comparisons of PLAN.md

DIR is the folder of fetch.py. `run` looks in three ways: `plain`, `tiles` (--small-birds) and `close`
(--close-ups), or in `both` ways at once, and keeps the answers in DIR/runs/NAME/PART. RULES, such as tiles=2,overlap=0, are for a
program built with variants.patch. The program with its own rules needs none.

`show` compares any number of variants, photo by photo, with the first. The interval behind a number
holds in 95% of the draws when whole groups are drawn again. `LOOK` is plain unless told. A sealed part is
shown only with --open, which writes a line into OPENED.md.

Besides labels.parquet, `show` uses judged.csv, the answers of the judges as sheets.py collects them.
PLAN.md defines the measures.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import date
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
KINDS = ("bird", "head", "eye", "beak")
LOOKS = {
    "plain": [],
    "tiles": ["--small-birds"],
    "close": ["--close-ups"],
    "both": ["--small-birds", "--close-ups"],
}
SAME = 0.5  # IoU of a reported and a labelled bird
SURE = 0.7  # confidence below which beaker calls a bird doubtful
TILED = 1036  # pixels of the longer side: smaller photos get no tiles
NOT_ALL_BOXED = {
    "iberbirds"
}  # though it says so: development photos have flocks without boxes
DRAWS = 2000

# Running ------------------------------------------------------------------------------------------------


def photos_of(part: str) -> pd.DataFrame:
    files = pd.read_parquet(HERE / "files.parquet")
    if part not in set(files.split):
        sys.exit(f"there is no part {part}")
    return files[files.split == part].reset_index(drop=True)


def path_of(data: Path, source: str, key: str) -> Path:
    suffix = "png" if source == "iberbirds" else "jpg"
    return data / "photos" / source / f"{key}.{suffix}"


def listed(part: str) -> list[tuple[str, str, list[str]]]:
    """The names, rules and looks in variants.txt; for a sealed part, those that its opening needs."""
    found, known = [], {"-": ""}
    for line in (HERE / "variants.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            name, rules, looks, *sealed = line.split()
            # A list of rules may begin with the name of another one.
            rules = ",".join(known.get(rule, rule) for rule in rules.split(","))
            known[name] = rules
            if part == "dev" or sealed:
                found.append((name, rules, looks.split(",")))
    return found


def run(args: argparse.Namespace) -> None:
    if args.name == "all":
        if not args.answers:
            sys.exit("without --answers this takes days")
        for name, rules, looks in listed(args.part):
            one = {"name": name, "rules": rules, "looks": looks}
            run(argparse.Namespace(**vars(args) | one))
        return
    files = photos_of(args.part)
    if args.sample:
        files = files.sample(args.sample, random_state=0)
    paths = [str(path_of(args.data, *p)) for p in zip(files.source, files.id)]
    folder = args.data / "runs" / args.name / args.part
    folder.mkdir(parents=True, exist_ok=True)
    environment = {"HOME": str(Path.home()), "PATH": "/usr/bin:/bin"}
    for keep in ("LD_LIBRARY_PATH", "ONNX_MODEL_CACHE_DIR"):
        if keep in args.environment:
            environment[keep] = args.environment[keep]
    environment |= {"BEAKER_RULES": args.rules} if args.rules else {}
    environment |= {"BEAKER_ANSWERS": str(args.answers)} if args.answers else {}
    for look in args.looks:
        done = folder / f"{look}.jsonl"
        if done.exists() and not args.again:
            continue
        with tempfile.TemporaryDirectory() as crops:
            command = [
                *("nice", str(args.program), "detect", "--json", "--quiet"),
                *("--device", args.device, "--threads", str(args.threads)),
                *(*options(args.program, look, crops), *paths),
            ]
            with done.with_suffix(".part").open("wb") as out:
                result = subprocess.run(
                    command, stdout=out, env=environment, check=False
                )
        lines = done.with_suffix(".part").read_text().splitlines()
        answers = [json.loads(line) for line in lines]
        failed = sum("error" in answer for answer in answers)
        if len(answers) != len(paths) or result.returncode > 1:
            sys.exit(f"{look}: {len(answers)} answers for {len(paths)} photos")
        done.with_suffix(".part").rename(done)
        about = {
            "program": hashlib.sha256(args.program.read_bytes()).hexdigest()[:16],
            "commit": args.commit or git("rev-parse", "HEAD"),
            "rules": args.rules,
            "device": args.device,
            "date": str(date.today()),
        }
        done.with_suffix(".about.json").write_text(json.dumps(about, indent=1))
        print(f"{args.name} {args.part} {look}: {len(paths)} photos, {failed} failed")


def options(program: Path, look: str, crops: str) -> list[str]:
    """How to look. Before `--close-ups`, beaker looked again at what it cropped, as the program of
    variants.patch does."""
    command = [str(program), "detect", "--help"]
    help = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    if "--close-ups" in help:
        return LOOKS[look]
    old = {"--close-ups": "--crop=all"}
    return ["--output-dir", crops, *(old.get(name, name) for name in LOOKS[look])]


def git(*command: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(HERE), *command], capture_output=True, text=True, check=False
    )
    return done.stdout.strip()


# Boxes --------------------------------------------------------------------------------------------------


def boxes_of(boxes) -> np.ndarray:
    return np.asarray(boxes, float).reshape(-1, 4)


def shared(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    return np.prod(np.clip(high - low, 0, None), axis=2)


def area(a: np.ndarray) -> np.ndarray:
    return np.prod(np.clip(a[:, 2:] - a[:, :2], 0, None), axis=1)


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    both = shared(a, b)
    return both / np.maximum(area(a)[:, None] + area(b)[None] - both, 1e-9)


def share_inside(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The share of each `a` that lies in each `b`; of a point, 0 or 1."""
    x, y = (a[:, 0] + a[:, 2]) / 2, (a[:, 1] + a[:, 3]) / 2
    inside = (
        (x[:, None] >= b[None, :, 0])
        & (x[:, None] <= b[None, :, 2])
        & (y[:, None] >= b[None, :, 1])
        & (y[:, None] <= b[None, :, 3])
    )
    size = area(a)[:, None]
    return np.where(size > 0, shared(a, b) / np.maximum(size, 1e-9), inside)


def pair(fit: np.ndarray) -> list[tuple[int, int]]:
    """As many pairs as possible whose fit is above 0, and among those the best fits."""
    if not fit.size:
        return []
    value = np.where(fit > 0, 1000 + fit, 0)
    return [
        (int(i), int(j))
        for i, j in zip(*linear_sum_assignment(-value), strict=True)
        if fit[i, j] > 0
    ]


# Truth and answers --------------------------------------------------------------------------------------


@dataclass
class Truth:
    """What people say about a photo."""

    birds: np.ndarray  # boxes
    skip: np.ndarray  # neither missed nor wrong
    parts: list[tuple[int, int, np.ndarray]]  # kind, index of the bird, box
    birds_complete: bool
    parts_complete: bool
    photo: dict  # attributes for the subgroups
    unboxed: int = 0  # birds that every variant misses, as judges counted them
    contents: str = ""  # of a photo without birds: living, likeness or neither
    contested: list[dict] = field(default_factory=list)  # judged parts
    pairs: list[dict] = field(default_factory=list)  # judged pairs of bird boxes


def truths(files: pd.DataFrame, labels: pd.DataFrame, judged: pd.DataFrame) -> dict:
    by_photo = dict(tuple(labels[labels.id.isin(files.id)].groupby("id")))
    asked = dict(tuple(judged[judged.id.isin(files.id)].groupby("id")))
    found = {}
    for p in files.to_dict("records"):
        rows = by_photo.get(p["id"])
        birds, skip, number, parts = [], [], {}, []
        if rows is not None:
            for r in rows[rows.kind == 0].itertuples():
                number[r.bird] = len(birds)
                birds.append((r.x0, r.y0, r.x1, r.y1))
                skip.append(bool(r.skip))
            parts = [
                (int(r.kind), number[r.bird], np.array([r.x0, r.y0, r.x1, r.y1], float))
                for r in rows[rows.kind > 0].itertuples()
            ]
        truth = Truth(
            boxes_of(birds),
            np.array(skip, bool),
            parts,
            bool(p["birds_complete"]) and p["source"] not in NOT_ALL_BOXED,
            bool(p["parts_complete"]),
            p,
        )
        if p["id"] in asked:
            correct(truth, asked[p["id"]])
        found[p["id"]] = truth
    return found


def correct(truth: Truth, judged: pd.DataFrame) -> None:
    """Add what the judges said. judged.csv has the columns id, question, boxes, answer and more."""
    for r in judged.to_dict("records"):
        boxes, answer = boxes_of(json.loads(r["boxes"])), str(r["answer"])
        if r["question"] == "owner":
            # The part comes first, then the birds A, B, C…
            truth.contested.append(
                {
                    "kind": KINDS.index(r["kind"]),
                    "part": boxes[0],
                    "birds": boxes[1:],
                    "answer": answer,
                }
            )
        elif r["question"] == "pair":
            truth.pairs.append({"boxes": boxes, "answer": answer})
        elif r["question"] == "photo" and truth.photo["count"] == 0:
            living = answer == "living" or r["more"] in ("1", "2", "3")
            truth.contents = "living" if living else answer
            truth.birds_complete &= not living
        elif r["question"] == "photo":
            if answer in ("likeness", "neither") and len(truth.birds):
                truth.skip[:] = True
            if r["more"] in ("1", "2", "3"):
                truth.birds_complete = False
        elif r["question"] == "extra" and answer == "living":
            # A bird without a label, unless the box only shows a piece of a labeled one.
            if (
                share_inside(boxes, truth.birds).max(initial=0) < 0.5
                and iou(boxes, truth.birds).max(initial=0) < 0.3
            ):
                truth.birds_complete = False
        elif r["question"] == "whole" and answer != "unsure":
            told = json.loads(answer)  # numbers of boxes, from 1
            left_out = {n - 1 for n in (*told["wrong"], *told["extra"])}
            keep = [i for i in range(len(boxes)) if i not in left_out]
            truth.birds = boxes[keep]
            truth.skip = np.array([i + 1 in told["unsure"] for i in keep], bool)
            truth.unboxed, truth.birds_complete = int(told["missing"]), True


@dataclass
class Answer:
    """What beaker says about a photo."""

    birds: np.ndarray
    parts: list[tuple[int, int, np.ndarray]]  # kind, index of the bird, box
    confidence: np.ndarray | None = None


def corners(found: dict) -> list[float]:
    return [found["bbox"][k] for k in ("x1", "y1", "x2", "y2")]


def answers(path: Path) -> dict[str, Answer]:
    found = {}
    for line in path.read_text().splitlines():
        report = json.loads(line)
        if "error" in report:
            raise SystemExit(f"{path}: {report['error']}")
        parts = []
        for i, bird in enumerate(report["birds"]):
            some = [(1, bird.get("head")), *((2, eye) for eye in bird.get("eyes", []))]
            for kind, part in (*some, (3, bird.get("beak"))):
                if part:
                    parts.append((kind, i, np.array(corners(part), float)))
        birds = boxes_of([corners(bird) for bird in report["birds"]])
        confidence = np.array([bird["confidence"] for bird in report["birds"]], float)
        found[Path(report["photo"]).stem] = Answer(birds, parts, confidence)
    return found


# Comparing ----------------------------------------------------------------------------------------------


def size_of(boxes: np.ndarray, photo: dict) -> tuple[np.ndarray, np.ndarray]:
    """The square root of the share of the photo, and the longer side in pixels."""
    share = np.sqrt(area(boxes) / (photo["width"] * photo["height"]))
    return share, (boxes[:, 2:] - boxes[:, :2]).max(axis=1, initial=0)


def center(box: np.ndarray) -> np.ndarray:
    return (box[:2] + box[2:]) / 2


def part_fit(kind: int, label: np.ndarray, said: np.ndarray, head: float) -> float:
    """How well a reported part fits a labelled one; 0 if it is another one. `head` is the head's length."""

    def holds(box, point):
        return bool((point >= box[:2]).all() and (point <= box[2:]).all())

    away = float(np.linalg.norm(center(label) - center(said)))
    if kind == 1:
        right = holds(said, center(label)) and holds(label, center(said))
    else:
        right = holds(said, center(label)) or away <= {2: 0.1, 3: 0.25}[kind] * head
    return 1 / (1 + away) if right else 0


def compare(truth: Truth, answer: Answer) -> dict[str, list[dict]]:
    """One row per labelled bird, reported bird, labelled part, reported part, and photo."""
    rows = defaultdict(list)
    photo, birds, said = truth.photo, truth.birds, answer.birds
    overlap = iou(birds, said)
    fits = np.where(overlap >= SAME, overlap, 0)
    counted = np.flatnonzero(~truth.skip)
    owner = {}  # number of the labelled bird for each reported one
    for i, j in pair(fits[counted]):
        owner[j] = int(counted[i])
    ignored = {
        j
        for j in range(len(said))
        if j not in owner and (fits[truth.skip, j] > 0).any()
    }
    found = set(owner.values())
    double, piece = np.zeros(len(birds), int), np.zeros(len(birds), int)
    inside = share_inside(said, birds)
    sizes, lengths = size_of(said, photo)
    for j in range(len(said)):
        verdict = "right" if j in owner else "ignored" if j in ignored else "false"
        if verdict == "false" and len(counted):
            best = int(counted[np.argmax(overlap[counted, j])])
            within = int(counted[np.argmax(inside[j, counted])])
            two = judged_as(truth, said, j, {"two"})
            if fits[best, j] > 0 and best in found and not two:
                double[best] += 1
                verdict = "double"
            elif inside[j, within] >= 0.5 and not two:
                piece[within] += 1
                verdict = "piece"
            elif two and not truth.birds_complete:
                verdict = "ignored"
        rows["said"].append(
            {
                "size": sizes[j],
                "length": lengths[j],
                "right": verdict == "right",
                "false": verdict in ("false", "double", "piece"),
                "counts": truth.birds_complete and verdict != "ignored",
                "sure": answer.confidence is None or answer.confidence[j] >= SURE,
            }
        )
    sizes, lengths = size_of(birds, photo)
    others = iou(birds, birds) - np.eye(len(birds))
    seen = min(photo["width"] * photo["height"], 1e12) ** 0.5
    for i in counted:
        rows["birds"].append(
            {
                "size": sizes[i],
                "length": lengths[i],
                "missed": i not in found,
                "double": double[i],
                "piece": piece[i],
                "twice": i in found and double[i] + piece[i] > 0,
                "crowded": others[i].max(initial=0) > 0.3,
                # Roughly how much a close-up enlarges it, as beaker reckons.
                "gain": seen / max(1.25 * lengths[i], 1),
            }
        )
    rows["birds"] += [
        {
            "size": np.nan,
            "length": np.nan,
            "missed": True,
            "double": 0,
            "piece": 0,
            "twice": False,
        }
    ] * truth.unboxed

    parts(rows, truth, answer, owner)
    contested(rows, truth, answer)
    for p in truth.pairs:
        there = [match(box, said, 0.7) for box in p["boxes"]]
        rows["pairs"].append(
            {
                "answer": p["answer"],
                "both": None not in there and there[0] != there[1],
            }
        )
    heads = boxes_of([box for kind, _, box in answer.parts if kind == 1])
    rows["photos"].append(
        {
            "birds": len(birds) + truth.unboxed,
            "empty": photo["count"] == 0 and truth.contents != "living",
            "likeness": truth.contents == "likeness",
            "reported": len(said) > 0,
            "sure": any(row["sure"] for row in rows["said"]),
            "said": len(said),
            "heads twice": int((np.triu(iou(heads, heads), 1) > 0.5).sum()),
        }
    )
    return rows


def match(box: np.ndarray, others: np.ndarray, least: float = SAME) -> int | None:
    if not len(others):
        return None
    overlap = iou(boxes_of(box), others)[0]
    return int(overlap.argmax()) if overlap.max() >= least else None


def judged_as(truth: Truth, said: np.ndarray, j: int, wanted: set[str]) -> bool:
    """Whether the judges gave one of these answers to a pair of this reported box and another one."""
    for p in truth.pairs:
        there = [match(box, said, 0.7) for box in p["boxes"]]
        if j in there and there[0] != there[1] and p["answer"] in wanted:
            return True
    return False


def parts(rows: dict, truth: Truth, answer: Answer, owner: dict[int, int]) -> None:
    if not truth.parts_complete:
        return
    sizes, lengths = size_of(truth.birds, truth.photo)
    seen = (truth.photo["width"] * truth.photo["height"]) ** 0.5
    head_of = {bird: box for kind, bird, box in truth.parts if kind == 1}
    judged = {b for b in head_of if not truth.skip[b]}

    def about(bird: int) -> dict:
        return {
            "size": sizes[bird],
            "length": lengths[bird],
            "gain": seen / max(1.25 * lengths[bird], 1),
        }

    given = defaultdict(int)  # right parts of a kind that a labelled bird got
    for kind in (1, 2, 3):
        labels = [(b, box) for k, b, box in truth.parts if k == kind and b in judged]
        said = [(j, box) for k, j, box in answer.parts if k == kind]
        fit = np.zeros((len(labels), len(said)))
        for i, (bird, box) in enumerate(labels):
            head = float((head_of[bird][2:] - head_of[bird][:2]).max())
            for j, (holder, other) in enumerate(said):
                # Its own bird first, if two reported parts fit.
                own = 1 + (owner.get(holder) == bird)
                fit[i, j] = own * part_fit(kind, box, other, head)
        pairs = dict(pair(fit))
        for i, (bird, box) in enumerate(labels):
            holder = owner.get(said[pairs[i]][0]) if i in pairs else None
            given[bird, kind] += holder == bird
            inside = share_inside(boxes_of(box), truth.birds[~truth.skip])[0]
            rows["parts"].append(
                about(bird)
                | {
                    "kind": kind,
                    "found": i in pairs,
                    "owned": holder == bird,
                    "contested": (inside >= 0.5).sum() > 1,
                }
            )
        right = set(pairs.values())
        for j, (holder, _) in enumerate(said):
            bird = owner.get(holder)
            if j in right or bird in judged:
                size = about(bird) if bird is not None else {}
                rows["given"].append(size | {"kind": kind, "right": j in right})
    count = defaultdict(int)
    for k, b, _ in truth.parts:
        count[b, k] += 1
    for holder, bird in owner.items():
        if bird not in judged:
            continue
        eyes = sum(k == 2 and j == holder for k, j, _ in answer.parts)
        rows["found"].append(
            about(bird) | {"eyes": count[bird, 2], "said eyes": min(eyes, 2)}
        )
    for bird in judged:
        rows["headed"].append(
            about(bird)
            | {
                "eyes": count[bird, 2],
                "right eye": given[bird, 2] > 0,
                "right head": given[bird, 1] > 0,
            }
        )


def contested(rows: dict, truth: Truth, answer: Answer) -> None:
    """Parts in the boxes of several birds, whose owner the judges named."""
    for c in truth.contested:
        said = [(j, box) for k, j, box in answer.parts if k == c["kind"]]
        at = match(c["part"], boxes_of([box for _, box in said]))
        letters = "ABCDEFGH"[: len(c["birds"])]
        named = [x for x in letters if x in c["answer"] and c["answer"].isupper()]
        holder = None
        if at is not None:
            box = answer.birds[said[at][0]]
            overlap = iou(boxes_of(box), c["birds"])[0]
            if overlap.max(initial=0) >= SAME:
                holder = letters[int(overlap.argmax())]
        size, length = size_of(boxes_of(c["birds"][0]), truth.photo)
        rows["judged"].append(
            {
                "size": size[0],
                "length": length[0],
                "kind": c["kind"],
                "answer": c["answer"],
                "found": at is not None,
                "owned": holder in named,
                "known": bool(named),
                "contested": bool(named),
            }
        )


# Measures -----------------------------------------------------------------------------------------------

Rows = dict[str, pd.DataFrame]


@dataclass
class Measure:
    """A share: `top` and `bottom` give one number per row of a table, and `value` a number from their sums."""

    name: str
    top: tuple[str, object]
    bottom: tuple[str, object]
    scale: float = 100
    f1: bool = False


def of_kind(kind: int, column: str):
    return lambda t: (t.kind == kind) & t[column].astype(bool)


ONE_BIRD = ("same", "piece", "group")  # one of the two boxes is an error

MEASURES = [
    Measure("birds missed, %", ("birds", "missed"), ("birds", None)),
    Measure(
        "birds of size 10% or more missed, %",
        ("birds", lambda t: t.missed & (t["size"] >= 0.1)),
        ("birds", lambda t: t["size"] >= 0.1),
    ),
    Measure(
        "birds below size 5% missed, %",
        ("birds", lambda t: t.missed & (t["size"] < 0.05)),
        ("birds", lambda t: t["size"] < 0.05),
    ),
    Measure(
        "crowded birds missed, %",
        ("birds", lambda t: t.missed & t.crowded.eq(True)),
        ("birds", lambda t: t.crowded.eq(True)),
    ),
    Measure(
        "false birds per 100 photos",
        ("said", lambda t: t["false"] & t.counts),
        ("photos", lambda t: t.birds_complete),
    ),
    Measure(
        "false birds per 100 photos, the doubtful left out",
        ("said", lambda t: t["false"] & t.counts & t.sure),
        ("photos", lambda t: t.birds_complete),
    ),
    Measure(
        "birds, F1",
        ("said", lambda t: t.right & t.counts),
        (
            "said+birds",
            (lambda t: t.counts, lambda t: t.birds_complete),
        ),
        f1=True,
    ),
    Measure(
        "photos without birds that get one, %",
        ("photos", lambda t: t.empty_photo & t.reported),
        ("photos", lambda t: t.empty_photo),
    ),
    Measure(
        "the same, likenesses left out, %",
        ("photos", lambda t: t.empty_photo & t.reported & ~t.likeness),
        ("photos", lambda t: t.empty_photo & ~t.likeness),
    ),
    Measure(
        "photos without birds that get a sure one, %",
        ("photos", lambda t: t.empty_photo & t.sure),
        ("photos", lambda t: t.empty_photo),
    ),
    Measure(
        "sure birds that are wrong, %",
        ("said", lambda t: t["false"] & t.counts & t.sure),
        ("said", lambda t: t.counts & t.sure),
    ),
    Measure(
        "doubtful birds that are wrong, %",
        ("said", lambda t: t["false"] & t.counts & ~t.sure),
        ("said", lambda t: t.counts & ~t.sure),
    ),
    Measure("doubles per 100 birds", ("birds", "double"), ("birds", None)),
    Measure("pieces per 100 birds", ("birds", "piece"), ("birds", None)),
    Measure(
        "doubles and pieces per 100 birds of size 20% or more",
        ("birds", lambda t: (t.double + t.piece) * (t["size"] >= 0.2)),
        ("birds", lambda t: t["size"] >= 0.2),
    ),
    Measure(
        "birds of size 20% or more reported twice, %",
        ("birds", lambda t: t.twice & (t["size"] >= 0.2)),
        ("birds", lambda t: t["size"] >= 0.2),
    ),
    *(
        m
        for kind, name in ((1, "heads"), (2, "eyes"), (3, "beaks"))
        for m in (
            Measure(
                f"reported {name} wrong, %",
                ("given", lambda t, k=kind: (t.kind == k) & ~t.right),
                ("given", lambda t, k=kind: t.kind == k),
            ),
            Measure(
                f"{name} missed, %",
                ("parts", lambda t, k=kind: (t.kind == k) & ~t.found),
                ("parts", lambda t, k=kind: t.kind == k),
            ),
            Measure(
                f"{name}, F1",
                ("given", of_kind(kind, "right")),
                (
                    "given+parts",
                    (lambda t, k=kind: t.kind == k, lambda t, k=kind: t.kind == k),
                ),
                f1=True,
            ),
        )
    ),
    Measure(
        "birds with one visible eye that get two, %",
        ("found", lambda t: (t.eyes == 1) & (t["said eyes"] == 2)),
        ("found", lambda t: t.eyes == 1),
    ),
    Measure(
        "birds with two visible eyes that get fewer, %",
        ("found", lambda t: (t.eyes == 2) & (t["said eyes"] < 2)),
        ("found", lambda t: t.eyes == 2),
    ),
    Measure(
        "birds that get their right head, %",
        ("headed", "right head"),
        ("headed", None),
    ),
    Measure(
        "birds with a visible eye that get a right one, %",
        ("headed", lambda t: (t.eyes > 0) & t["right eye"]),
        ("headed", lambda t: t.eyes > 0),
    ),
    Measure(
        "the same, where a close-up gains 1.3 times, %",
        ("headed", lambda t: (t.eyes > 0) & t["right eye"] & (t.gain >= 1.3)),
        ("headed", lambda t: (t.eyes > 0) & (t.gain >= 1.3)),
    ),
    Measure(
        "birds that get their right head, where a close-up gains 1.3 times, %",
        ("headed", lambda t: t["right head"] & (t.gain >= 1.3)),
        ("headed", lambda t: t.gain >= 1.3),
    ),
    *(
        m
        for kinds, name in (((1,), "heads"), ((2, 3), "eyes and beaks"))
        for m in (
            Measure(
                f"contested {name} given to the wrong bird, %",
                (
                    "contested",
                    lambda t, k=kinds: t.kind.isin(k) & t.found & ~t.owned,
                ),
                ("contested", lambda t, k=kinds: t.kind.isin(k) & t.found),
            ),
            Measure(
                f"contested {name} with the right bird, %",
                ("contested", lambda t, k=kinds: t.kind.isin(k) & t.owned),
                ("contested", lambda t, k=kinds: t.kind.isin(k)),
            ),
        )
    ),
    Measure(
        "heads reported twice per 100 photos",
        ("photos", "heads twice"),
        ("photos", None),
    ),
    Measure(
        "judged pairs of one bird, both reported, %",
        ("pairs", lambda t: t.both & t.answer.isin(ONE_BIRD)),
        ("pairs", lambda t: t.answer.isin(ONE_BIRD)),
    ),
    Measure(
        "judged pairs of two birds, both reported, %",
        ("pairs", lambda t: t.both & (t.answer == "two")),
        ("pairs", lambda t: t.answer == "two"),
    ),
]

SIZES = (0, 0.05, 0.1, 0.2, 0.4, 9)
LENGTHS = (0, 200, 400, 10**6)


def subgroups(files: pd.DataFrame) -> dict[str, object]:
    """Names, and which rows belong. Rows have the photo's columns, and `size` and `length` of a bird."""
    groups = {"all": lambda t: np.ones(len(t), bool)}
    for source in sorted(set(files.source)):
        groups[source] = lambda t, s=source: t.source == s
    for low, high in pairwise(SIZES):
        name = f"size {low:.0%} to {high:.0%}" if high < 1 else f"size over {low:.0%}"
        groups[name] = lambda t, a=low, b=high: (t["size"] >= a) & (t["size"] < b)
    for low, high in pairwise(LENGTHS):
        name = f"{low} to {high} pixels" if high < 10**6 else f"over {low} pixels"
        groups[name] = lambda t, a=low, b=high: (t.length >= a) & (t.length < b)
    groups["photos with birds"] = lambda t: t["count"] != 0
    groups["photos that get tiles"] = lambda t: t.longest >= TILED
    groups["one bird"] = lambda t: t["count"].isin([-1, 1])
    groups["2 to 4 birds"] = lambda t: t["count"].between(2, 4)
    groups["5 or more birds"] = lambda t: t["count"] >= 5
    groups["dark (light below 60)"] = lambda t: t.light < 60
    groups["no colour"] = lambda t: t.grey
    return groups


TABLES = ("birds", "said", "parts", "given", "found", "headed", "photos", "pairs")


def tables(truth: dict[str, Truth], answer: dict[str, Answer]) -> Rows:
    """The rows of `compare` for all photos, with the number of the photo and its attributes."""
    all_rows = defaultdict(list)
    order = list(truth)
    for number, key in enumerate(order):
        for name, rows in compare(truth[key], answer[key]).items():
            all_rows[name] += [{"photo": number} | row for row in rows]
    about = pd.DataFrame([truth[key].photo for key in order])
    about["birds_complete"] = [truth[key].birds_complete for key in order]
    about["longest"] = about[["width", "height"]].max(axis=1)
    about = about[["source", "count", "light", "grey", "birds_complete", "longest"]]
    found = {}
    for name in (*TABLES, "judged"):
        table = pd.DataFrame(all_rows[name])
        if len(table):
            table = table.join(about, on="photo")
            for column in ("size", "length", "gain"):
                if column not in table:
                    table[column] = np.nan
        found[name] = table
    if len(found["photos"]):
        found["photos"] = found["photos"].rename(columns={"empty": "empty_photo"})
    known = [t[t.contested] for t in (found["parts"], found["judged"]) if len(t)]
    found["contested"] = pd.concat(known) if known else pd.DataFrame()
    return found


def per_photo(rows: Rows, name: str, what, mask, photos: int) -> np.ndarray:
    table = rows[name]
    if not len(table):
        return np.zeros(photos)
    values = 1.0
    if callable(what):
        values = np.asarray(what(table), float)
    elif what:
        values = table[what].to_numpy(float)
    values = values * np.asarray(mask(table), float)
    return np.bincount(table.photo, np.broadcast_to(values, len(table)), photos)


def sums(rows: Rows, m: Measure, mask, photos: int) -> np.ndarray:
    top = per_photo(rows, *m.top, mask, photos)
    if not m.f1:
        return np.stack([top, per_photo(rows, *m.bottom, mask, photos)], 1)
    # 2 right / (reported + labelled)
    (said, labelled), (a, b) = m.bottom[0].split("+"), m.bottom[1]
    bottom = per_photo(rows, said, a, mask, photos)
    bottom += per_photo(rows, labelled, b, mask, photos)
    return np.stack([2 * top, bottom], 1)


# Tables with the same rows for every variant, so that a row of one can be compared with that of another.
FIXED = ("birds", "parts", "headed", "photos", "pairs", "contested")


def rows_with(rows: Rows, m: Measure, mask) -> np.ndarray:
    """Which rows count for `top`."""
    table, what = rows[m.top[0]], m.top[1]
    values = what(table) if callable(what) else table[what]
    return np.asarray(values, float) * np.asarray(mask(table), float) > 0


def draws(files: pd.DataFrame, seed: int = 0) -> np.ndarray:
    """How often each group is drawn, `DRAWS` times. As many groups of each source as there are."""
    random = np.random.default_rng(seed)
    groups = files.drop_duplicates("group")
    weights = np.zeros((DRAWS, len(groups)), np.float32)
    for source in sorted(set(groups.source)):
        at = np.flatnonzero(groups.source == source)
        weights[:, at] = random.multinomial(len(at), np.ones(len(at)) / len(at), DRAWS)
    return weights


def show_table(
    files: pd.DataFrame, variants: dict[str, Rows], wanted: str
) -> pd.DataFrame:
    """Each measure in each subgroup: the variants, and how they differ from the first."""
    photos = len(files)
    codes = pd.Index(files.drop_duplicates("group").group).get_indexer(files.group)
    weights = draws(files)
    result = []
    for name, mask in subgroups(files).items():
        if wanted == "all" and name != "all":
            continue
        for m in MEASURES:
            first = None
            for variant, rows in variants.items():
                table = sums(rows, m, mask, photos)
                by_group = np.stack(
                    [np.bincount(codes, table[:, i], weights.shape[1]) for i in (0, 1)],
                    1,
                )
                top, bottom = by_group.sum(0)
                if bottom == 0:
                    continue
                again = weights @ by_group
                with np.errstate(divide="ignore", invalid="ignore"):
                    drawn = m.scale * again[:, 0] / again[:, 1]
                value = m.scale * top / bottom
                low, high = np.nanpercentile(drawn, [2.5, 97.5])
                row = {
                    "subgroup": name,
                    "measure": m.name,
                    "variant": variant,
                    "value": value,
                    "n": bottom / (2 if m.f1 else 1),
                    "low": low,
                    "high": high,
                }
                there = rows_with(rows, m, mask) if m.top[0] in FIXED else None
                if first is None:
                    first = value, drawn, there
                else:
                    if there is not None:
                        row["only first"] = int((first[2] & ~there).sum())
                        row["only this"] = int((there & ~first[2]).sum())
                    change = drawn - first[1]
                    row["change"] = value - first[0]
                    keys = ("change low", "change high", "99% low", "99% high")
                    ends = np.nanpercentile(change, [2.5, 97.5, 0.5, 99.5])
                    row |= dict(zip(keys, ends, strict=True))
                result.append(row)
    return pd.DataFrame(result)


def comparisons(part: str) -> list[list[str]]:
    """What is compared with the first of each list: the looks, the repaired rules with those of beaker
    0.7, and each changed rule with the rules that it is a change of."""
    runs = [(name, look) for name, _, looks in listed(part) for look in looks]
    runs = [run for run in runs if run[0] != "looks" and run[1] != "both"]
    lists = [
        [f"{name}:{look}" for look in ("plain", "tiles", "close")]
        for name in ("base", "new")
    ]
    for first in ("base", "new"):
        for look in ("plain", "tiles", "close"):
            changed = [n for n, at in runs if at == look and n != "base"]
            if first == "new":
                changed = [n for n in changed if n.startswith("new-")]
            else:
                changed = [n for n in changed if not n.startswith("new-")]
            lists.append([f"{first}:{look}", *(f"{name}:{look}" for name in changed)])
    return lists


def told(table: pd.DataFrame) -> pd.DataFrame:
    """All photos, and the subgroups of 100 or more where a rule makes a difference, at 99%."""
    if "change" not in table:
        return table
    differs = (table["99% low"] > 0) | (table["99% high"] < 0)
    return table[(table.subgroup == "all") | (differs & (table.n >= 100))]


def rows_of(job: tuple[Path, dict[str, Truth]]) -> Rows:
    path, truth = job
    return tables(truth, answers(path))


def show(args: argparse.Namespace) -> None:
    sealed = args.part != "dev"
    if sealed and not args.open:
        sys.exit(
            f"{args.part} is sealed. To open it, once and for all rules, use --open"
        )
    files = photos_of(args.part)
    labels = pd.read_parquet(HERE / "labels.parquet")
    columns = ["id", "question", "kind", "boxes", "answer", "more"]
    judged = pd.DataFrame(columns=columns)
    if args.judged.exists():
        judged = pd.read_csv(args.judged, dtype=str, keep_default_na=False)
    lists = comparisons(args.part) if args.names == ["all"] else [args.names]
    paths = {}
    for name in dict.fromkeys(name for names in lists for name in names):
        variant, _, look = name.partition(":")
        path = args.data / "runs" / variant / args.part / f"{look or 'plain'}.jsonl"
        if not path.exists():
            sys.exit(f"{path} is not there; make it with `score.py run`")
        paths[name] = path
    if sealed:
        note_opening(args)
    truth = truths(files, labels, judged)
    with ProcessPoolExecutor(args.processes) as pool:
        jobs = [(path, truth) for path in paths.values()]
        rows = dict(zip(paths, pool.map(rows_of, jobs), strict=True))
        jobs = [(files, {n: rows[n] for n in names}, args.subgroups) for names in lists]
        found = list(pool.map(show_table, *zip(*jobs, strict=True)))
    if args.csv:
        for names, table in zip(lists, found, strict=True):
            table.insert(0, "first", names[0])
        kept = [
            table if {n.partition(":")[0] for n in names} == {"new"} else told(table)
            for names, table in zip(lists, found, strict=True)
        ]
        table = pd.concat(kept).round(2).drop_duplicates()
        if args.csv.suffix == ".parquet":
            numbers = table.select_dtypes("number").columns
            table = table.astype(dict.fromkeys(numbers, "float32"))
            table.to_parquet(args.csv, compression="zstd", index=False)
        else:
            table.to_csv(args.csv, index=False)
    print("\n".join(as_text(table) for table in found))


def same(args: argparse.Namespace) -> None:
    """How far two runs differ, on the photos that both saw. Prints numbers of photos and boxes only."""
    for look in LOOKS:
        paths = [
            args.data / "runs" / name / args.part / f"{look}.jsonl"
            for name in args.names
        ]
        if not all(path.exists() for path in paths):
            continue
        first, second = map(answers, paths)
        photos = sorted(set(first) & set(second))
        birds = parts_ = least = 0
        for key in photos:
            a, b = first[key], second[key]
            birds += len(a.birds) != len(b.birds)
            if len(a.birds) != len(b.birds) or not len(a.birds):
                continue
            fit = iou(a.birds, b.birds)
            order = fit.argmax(1)
            least += int((fit.max(1) < 0.95).any())
            of = [
                sorted((k, i) for k, i, _ in a.parts),
                sorted((k, int(np.flatnonzero(order == i)[0])) for k, i, _ in b.parts
                       if (order == i).any()),
            ]  # fmt: skip
            parts_ += of[0] != of[1]
        print(
            f"{look}: {len(photos)} photos; another number of birds in {birds}, a bird's box "
            f"below IoU 0.95 in {least}, other parts in {parts_}"
        )


def as_text(table: pd.DataFrame) -> str:
    lines = []
    for (subgroup, measure), rows in table.groupby(["subgroup", "measure"], sort=False):
        lines.append(f"\n{measure} | {subgroup} | n = {rows.n.iloc[0]:.0f}")
        for r in rows.to_dict("records"):
            line = f"  {r['variant']:28s} {r['value']:6.1f} [{r['low']:.1f}, {r['high']:.1f}]"
            if pd.notna(r.get("change")):
                line += f"   {r['change']:+.1f} [{r['change low']:+.1f}, {r['change high']:+.1f}]"
            if pd.notna(r.get("only this")):
                line += f"   {r['only this']:.0f} more, {r['only first']:.0f} fewer"
            lines.append(line)
    return "\n".join(lines)


def note_opening(args: argparse.Namespace) -> None:
    commits = (
        git("rev-parse", "--short", "HEAD"),
        git(*("log", "-1", "--format=%h", "--", str(HERE / "PLAN.md"))),
    )
    line = f"| {date.today()} | {args.part} | {commits[0]} | {commits[1]} | {', '.join(args.names)} | |\n"
    path = args.opened or HERE / "OPENED.md"
    if line not in path.read_text():
        with path.open("a") as f:
            f.write(line)


def main() -> None:
    import os

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("run")
    make.add_argument("name")
    make.add_argument("--program", type=Path, required=True)
    make.add_argument("--rules", default="")
    make.add_argument(
        "--looks", nargs="+", choices=LOOKS, default=["plain", "tiles", "close"]
    )
    make.add_argument(
        "--answers", type=Path, help="the network's answers, for variants.patch"
    )
    make.add_argument("--commit", help="of the program, if this is no clone")
    make.add_argument("--device", default="cpu")
    make.add_argument("--threads", type=int, default=4)
    make.add_argument(
        "--sample", type=int, help="only this many photos, drawn at random"
    )
    make.add_argument(
        "--again", action="store_true", help="replace answers that are there"
    )
    make.set_defaults(environment=dict(os.environ))
    tell = commands.add_parser("show")
    tell.add_argument("names", nargs="+", metavar="NAME[:LOOK]")
    tell.add_argument("--subgroups", choices=("all", "each"), default="all")
    tell.add_argument("--csv", type=Path, help="or .parquet, for all the numbers")
    tell.add_argument("--judged", type=Path, default=HERE / "judged.csv")
    tell.add_argument("--processes", type=int, default=3)
    tell.add_argument("--open", action="store_true", help="open a sealed part")
    tell.add_argument("--opened", type=Path, help=argparse.SUPPRESS)
    differ = commands.add_parser("same")
    differ.add_argument("names", nargs=2, metavar="NAME")
    for command in (make, tell, differ):
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--part", required=True)
    args = parser.parse_args()
    {"run": run, "show": show, "same": same}[args.command](args)


if __name__ == "__main__":
    main()
