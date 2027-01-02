# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "opencv-python-headless", "pandas", "polars", "pyarrow", "scipy", "httpx", "pillow", "onnx"]
# ///
"""Score two detectors by the criteria of ../PLAN-small.md. The definitions are in its section "How the test is run".

    uv run models/detector/evaluation/small/test.py --records DIR --tables DIR --part dev|test [--open] [--out results.csv]

DIR/now-SET.jsonl and DIR/small-SET.jsonl are the records of `beaker detect --json` for the present and the small detector.
The sets are test2 (or dev), flocks, one, nonbirds, coco-nobird, cub, pose, series, collage and cutout. The records of
`identify` are ident-{label,now,small}-test2.jsonl and those of `collage` ring-{now,small}-collage/. The tables hold the
labels that aren't in the repository: test.parquet, the boxes of the sets of 2026, pose-labels.parquet, and the table that
cutout/score.py measured. A sealed part is only shown with --open; add a line to OPENED.md first.
"""

import argparse
import csv
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(HERE.parent), str(ROOT / "archive" / "detector_v2")]
import score  # noqa: E402

DRAWS = 2000
NAMES = ("now", "small")
LEFT_OUT = HERE / "left-out-series.csv"


def read(path: Path) -> dict[str, dict]:
    return {Path(r["photo"]).stem: r for r in map(json.loads, path.open())}


def box(found: dict) -> list[float]:
    return [found["bbox"][k] for k in ("x1", "y1", "x2", "y2")]


def birds_of(record: dict) -> np.ndarray:
    return score.boxes_of([box(b) for b in record.get("birds", [])])


class Rows:
    """The results: a criterion, what is measured, both detectors, and the difference with its interval."""

    def __init__(self):
        self.rows = []

    def add(self, name, what, n, values, change, low, high, least=None, worst=None):
        """`least` limits the estimate of the change and `worst` its interval, both in the direction that is bad."""
        said = ""
        if least is not None:
            sign = 1 if least < 0 or (worst is not None and worst < 0) else -1
            end = low if sign > 0 else high
            good = sign * change >= sign * least
            sure = worst is None or sign * end > sign * worst
            said = "passes" if good and sure else "undecided" if good else "fails"
        row = [
            name,
            what,
            n,
            *(round(v, 2) for v in (*values, change, low, high)),
            said,
        ]
        self.rows.append(row)
        a, b = values
        print(
            f"{name:3s} {what:58s} n={n:<6} {a:6.1f} {b:6.1f}  {change:+.1f} [{low:+.1f}, {high:+.1f}]  {said}",
            flush=True,
        )

    def share(
        self, name, what, tops, bottoms, groups, *limits, scale=100, weights=None
    ):
        """Sums of `tops` over sums of `bottoms` for both detectors; a row for each photo or bird."""
        codes, names = pd.factorize(np.asarray(groups, str))
        if weights is None:
            rng = np.random.default_rng(0)
            weights = rng.multinomial(
                len(names), np.full(len(names), 1 / len(names)), DRAWS
            ).astype(np.float32)
        values, drawn = [], []
        for top, bottom in zip(tops, bottoms, strict=True):
            t, b = (
                np.bincount(codes, np.asarray(v, float), weights.shape[1])
                for v in (top, bottom)
            )
            values.append(scale * t.sum() / b.sum())
            drawn.append(scale * (weights @ t) / np.maximum(weights @ b, 1e-9))
        low, high = np.percentile(drawn[1] - drawn[0], [2.5, 97.5])
        n = int(np.asarray(bottoms[0], float).sum())
        self.add(name, what, n, values, values[1] - values[0], low, high, *limits)

    def save(self, path: Path):
        with path.open("w", newline="") as file:
            out = csv.writer(file, lineterminator="\n")
            out.writerow(
                "criterion,measure,n,present,small,change,low,high,result".split(",")
            )
            out.writerows(self.rows)


# Birds, heads, eyes and beaks -----------------------------------------------------------------------------


def labeled(out: Rows, records: Path, part: str, judged: Path) -> None:
    """B1, B3, F1, F2, P1 and P2 on the photos of ../score.py, with its measures."""
    files = score.photos_of(part)
    labels = pd.read_parquet(score.HERE / "labels.parquet")
    truth = score.truths(
        files, labels, pd.read_csv(judged, dtype=str, keep_default_na=False)
    )
    runs = [score.answers(records / f"{name}-{part}.jsonl") for name in NAMES]
    rows = [score.tables(truth, run) for run in runs]
    drawn = score.draws(files)
    codes = pd.Index(files.drop_duplicates("group").group).get_indexer(files.group)
    known = {m.name: m for m in score.MEASURES}
    groups = score.subgroups(files)

    def measure(name, what, of, *limits, mask=groups["all"], turn=False):
        values, change = [], []
        for one in rows:
            top, bottom = score.sums(one, known[of], mask, len(files)).T
            top = bottom - top if turn else top
            by = [np.bincount(codes, v, drawn.shape[1]) for v in (top, bottom)]
            values.append(100 * by[0].sum() / by[1].sum())
            change.append(100 * (drawn @ by[0]) / (drawn @ by[1]))
        low, high = np.nanpercentile(change[1] - change[0], [2.5, 97.5])
        n = int(by[1].sum())
        out.add(name, what, n, values, values[1] - values[0], low, high, *limits)

    small = lambda t: t["size"] < 0.1  # noqa: E731
    measure("B1", f"{part}: birds found, %", "birds missed, %", -2, -4, turn=True)
    of = "birds of size 10% or more missed, %"
    measure("", "  of these, 10% of the photo or larger", of, turn=True)
    what = f"{part}: birds under 10% of the photo found, %"
    measure("B3", what, "birds missed, %", -2, -5, mask=small, turn=True)
    of = "photos without birds that get one, %"
    measure("F1", f"{part}: photos without birds with a box, %", of, 1, 5)
    of = "false birds per 100 photos"
    measure("F2", f"{part}: false and double birds per 100 photos", of, 1, 4)
    of = "birds that get their right head, %"
    measure("P1", f"{part}: heads right, %", of, -1, -3)
    of = "birds with a visible eye that get a right one, %"
    measure("P2", f"{part}: eyes right, %", of, -2, -5)
    measure("P2", f"{part}: beaks right, %", "beaks missed, %", -2, -5, turn=True)
    # The size of the boxes
    fits, photos = [[], []], []
    for number, (key, t) in enumerate(truth.items()):
        counted = np.flatnonzero(~t.skip)
        photos += [number] * len(counted)
        for run, fit in zip(runs, fits, strict=True):
            said = run[key].birds
            overlap = score.iou(t.birds[counted], said)
            own = dict(score.pair(np.where(overlap >= score.SAME, overlap, 0)))
            for i, bird in enumerate(counted):
                if i not in own:
                    fit.append(np.nan)
                    continue
                a, b = (x[2:] - x[:2] for x in (t.birds[bird], said[own[i]]))
                fit.append(float((abs(b / np.maximum(a, 1e-9) - 1) <= 0.2).all()))
    fits, group = np.array(fits), files.group.to_numpy()[photos]
    every, both = np.ones(fits.shape), np.isfinite(fits).all(0)
    what = f"{part}: box size within 20%, % of all birds"
    out.share("P1", what, np.nan_to_num(fits), every, group, -1, -3)
    what = "  the same, % of the birds that both find"
    out.share("", what, fits[:, both], every[:, both], group[both])


# The sets of 2026 -----------------------------------------------------------------------------------------


def of_2026(tables: Path, names: tuple[str, ...]) -> dict[str, dict]:
    """The labels by photo: birds of at least 24 pixels, and what counts neither as found nor as false."""
    found = {}
    for name in names:
        manifest = pd.read_csv(tables / f"{name}-MANIFEST.csv")
        boxes = dict(
            tuple(pd.read_parquet(tables / f"{name}-boxes.parquet").groupby("item_id"))
        )
        for r in manifest.itertuples():
            rows = boxes.get(r.item_id)
            photo = {"who": r.observer_id, "birds": np.zeros((0, 4))}
            photo |= {"skip": np.zeros((0, 4)), "size": (r.width, r.height)}
            if rows is not None:
                at = rows[["x0", "y0", "x1", "y1"]].to_numpy(float)
                bird = rows["class"].isin(["bird", "context_bird"]).to_numpy()
                bird = bird & (rows.px.to_numpy() >= 24)
                other = ~rows["class"].isin(["nonbird"]).to_numpy() & ~bird
                photo |= {"birds": at[bird], "skip": at[other]}
            found[r.item_id] = photo
    return found


def in_shares(record: dict) -> np.ndarray:
    size = np.array([record["width"], record["height"]] * 2, float)
    return birds_of(record) / size


def flocks(out: Rows, records: Path, tables: Path) -> None:
    truth = {k: t for k, t in of_2026(tables, ("F1", "F2")).items() if len(t["birds"])}
    runs = [read(records / f"{name}-flocks.jsonl") for name in NAMES]
    shares, hits = [[], []], [[], []]
    for key, t in truth.items():
        for k, run in enumerate(runs):
            fit = score.iou(t["birds"], in_shares(run[key]))
            hit = np.zeros(len(t["birds"]))
            hit[[i for i, _ in score.pair(np.where(fit >= score.SAME, fit, 0))]] = 1
            shares[k].append(hit.mean())
            hits[k].append(hit)
    who = [t["who"] for t in truth.values()]
    ones = np.ones((2, len(who)))
    out.share("B2", "flocks: birds found, mean per photo, %", shares, ones, who, -2, -4)
    hits = [np.concatenate(h) for h in hits]
    size = np.sqrt(np.concatenate([score.area(t["birds"]) for t in truth.values()]))
    who = np.repeat(who, [len(t["birds"]) for t in truth.values()])
    ones = np.ones((2, len(who)))
    out.share("", "  the same, all birds together", hits, ones, who)
    small = size < 0.1
    some = [h[small] for h in hits]
    what = "flocks: birds under 10% of the photo found, %"
    out.share("B3", what, some, ones[:, small], who[small], -2, -5)


def one_bird(out: Rows, records: Path, tables: Path) -> None:
    truth = of_2026(tables, ("ONE",))
    runs = [read(records / f"{name}-one.jsonl") for name in NAMES]
    false, found = [[], []], [[], []]
    for key, t in truth.items():
        for k, run in enumerate(runs):
            said = in_shares(run[key])
            fit = score.iou(t["birds"], said)
            pairs = score.pair(np.where(fit >= score.SAME, fit, 0))
            free = [j for j in range(len(said)) if j not in {j for _, j in pairs}]
            inside = score.share_inside(said, t["skip"])
            near = score.iou(said, t["skip"])
            wrong = [
                j
                for j in free
                if inside[j].max(initial=0) <= 0.5 and near[j].max(initial=0) < 0.5
            ]
            false[k].append(len(wrong))
            found[k].append(len(pairs))
    who, ones = [t["who"] for t in truth.values()], np.ones((2, len(truth)))
    what = "photos of one bird: false and double birds per 100 photos"
    out.share("F2", what, false, ones, who, 1, 4)
    birds = [[len(t["birds"]) for t in truth.values()]] * 2
    out.share("", "  birds found, %", found, birds, who)


# Photos without birds, and directions ---------------------------------------------------------------------


def without(out: Rows, records: Path) -> None:
    for name, what in (("nonbirds", "other animals"), ("coco-nobird", "COCO")):
        runs = [read(records / f"{one}-{name}.jsonl") for one in NAMES]
        hits = [[bool(run[k].get("birds")) for k in runs[0]] for run in runs]
        ones, what = np.ones((2, len(runs[0]))), f"{what}: photos with a box, %"
        out.share("F1", what, hits, ones, list(runs[0]), 0.5, 1)


def directions(out: Rows, records: Path, tables: Path) -> None:
    table = pd.read_parquet(tables / "test.parquet")
    table = table[table.source == "cub"]
    runs = [read(records / f"{name}-cub.jsonl") for name in NAMES]
    rng = np.random.default_rng(0)
    for kind, what, limit in ((1, "head", 4), (0, "body", 3)):
        off, ids = [[], []], []
        for r in table.itertuples():
            at = np.flatnonzero((r.classes == kind) & np.isfinite(r.orient))
            if not len(at):
                continue
            ids.append(r.id)
            for k, run in enumerate(runs):
                birds = run[r.id].get("birds", [])
                said = birds[0] if birds and kind == 0 else None
                if birds and kind == 1:
                    said = birds[0].get("head")
                angle = said and said.get("angle_degrees")
                if angle is None:
                    off[k].append(np.nan)
                    continue
                # The label of a body points from the crown to the tail, and beaker says the opposite (docs/guide/json.md).
                gap = np.radians(angle + 180 * (kind == 0)) - r.orient[at[0]]
                off[k].append(abs(np.degrees(np.arctan2(np.sin(gap), np.cos(gap)))))
        off = np.array(off)
        middle = np.nanmedian(off, 1)
        picks = rng.integers(0, off.shape[1], (500, off.shape[1]))
        drawn = np.nanmedian(off[1][picks], 1) - np.nanmedian(off[0][picks], 1)
        name = f"CUB: median error of the {what}'s direction, degrees"
        ends = np.percentile(drawn, [2.5, 97.5])
        out.add("P3", name, off.shape[1], middle, middle[1] - middle[0], *ends)
        out.rows[-1][-1] = "passes" if middle[1] <= limit else "fails"
        print(f"      at most {limit} degrees: {out.rows[-1][-1]}")
        ones = np.ones(off.shape)
        wrong = ~(off <= 30)
        out.share("P3", f"CUB: {what} over 30° off or missing, %", wrong, ones, ids, 1)
        told, wrong = np.isfinite(off), off > 30
        out.share("", "  over 30° off, of the reported ones", wrong, told, ids)


def scenes(out: Rows, records: Path, tables: Path) -> None:
    from heads import name_of

    labels = pd.read_parquet(tables / "pose-labels.parquet")
    labels = labels[(labels.split == "test") & (labels.part == "R")]
    runs = [read(records / f"{name}-pose.jsonl") for name in NAMES]
    ones = np.ones((2, len(labels)))
    who = labels.observer.astype(str)
    second = labels.habitat_alt.fillna("").where(
        labels.habitat_alt.fillna("") != "", labels.habitat
    )
    for task in ("pose", "habitat"):
        said, shown = [], []
        for run in runs:
            records_ = [run[item] for item in labels.item]
            if task == "pose":
                told = [(r.get("birds") or [{}])[0].get("pose") for r in records_]
            else:
                told = [r.get("habitat") for r in records_]
            names = np.array([t["name"] if t else "-" for t in told])
            if task == "pose":
                right = names == labels.perch.map(name_of).to_numpy()
            else:
                right = names == labels.habitat.map(name_of).to_numpy()
                right |= names == second.map(name_of).to_numpy()
            shown.append(names != "-")
            said.append(right & shown[-1])
        what = f"{task}: shown and right, %"
        out.share("P4", what, said, ones, who, -3, -6)
        out.share("", "  right, of those shown, %", said, shown, who)


# What the commands decide ---------------------------------------------------------------------------------


def culling(out: Rows, records: Path, beaker: Path) -> None:
    files = pd.read_parquet(ROOT / "evaluation/series/files.parquet").set_index("id")
    files = files[files.source.isin(["commons", "archive"]) & files.kept.notna()]
    out_ = set(pd.read_csv(LEFT_OUT).who)
    files = files[~files.who.isin(out_)]
    files["one"] = np.where(files.source == "archive", files.series, files.set)
    found = {}
    for name in NAMES:
        rows = read(records / f"{name}-series.jsonl")
        given = ""
        for key, f in files.iterrows():
            row = rows[key] | {"photo": f"{f.source}/{f.one}/{key}.jpg"}
            given += json.dumps(row) + "\n"
        command = [str(beaker), "cull", "--json", "--quiet", "--gap", "100000000"]
        with tempfile.TemporaryDirectory() as folder:
            # `cull` needs only the records, but the photos have to exist; empty files are enough.
            for line in given.splitlines():
                photo = Path(folder) / json.loads(line)["photo"]
                photo.parent.mkdir(parents=True, exist_ok=True)
                photo.touch()
            lines = Path(folder) / "series.jsonl"
            lines.write_text(given)
            told = subprocess.run(
                [*command, str(lines)], capture_output=True, text=True
            )
        rows = list(map(json.loads, told.stdout.splitlines()))
        found[name] = {Path(r["photo"]).stem: r["cull"] for r in rows}
        assert set(found[name]) == set(files.index), told.stderr[-300:]
    # As in evaluation/series/score.py: beaker starts another series where the focal length changes, whatever the detector
    # finds, and each series with a kept and another shot counts once.
    made = {name: [found[name][key]["series"] for key in files.index] for name in NAMES}
    assert made[NAMES[0]] == made[NAMES[1]]
    wins, tries, who, source = defaultdict(list), [], [], []
    for (one, _), some in files.groupby(
        ["one", pd.Series(made[NAMES[0]], files.index)]
    ):
        kept, other = some.index[some.kept == True], some.index[some.kept == False]  # noqa: E712
        if not len(kept) or not len(other):
            continue
        for name in NAMES:
            order = found[name]
            pairs = [order[a]["rank"] < order[b]["rank"] for a in kept for b in other]
            wins[name].append(np.mean(pairs))
        tries.append(1)
        source.append(some.source.iloc[0])
        who.append(one if source[-1] == "archive" else some.who.iloc[0])
    wins, tries = np.array([wins[n] for n in NAMES]), np.array([tries, tries])
    what = "cull: marked or finished shots above others, %"
    out.share("D1", what, wins, tries, who, -1, -3)
    for name in ("commons", "archive"):
        mask = np.array(source) == name
        some = np.array(who)[mask]
        out.share("", f"  {name}", wins[:, mask], tries[:, mask], some)


def collages(out: Rows, records: Path) -> None:
    sys.path.insert(0, str(ROOT / "evaluation/collage"))
    import polars as pl

    # score.py there has the same name as ours.
    ours = sys.modules.pop("score")
    import score as theirs

    sys.modules["score"] = ours
    plan = json.loads((records / "collage-plan.json").read_text())
    missed = json.loads((records / "collage-missed.json").read_text())
    left = {name: {} for name in NAMES}
    for one in plan:
        for name in NAMES:
            rows = read(records / f"ring-{name}-collage" / f"{one['k']:03d}.jsonl")
            for bird in one["tested"]:
                gone = bird in missed[name]
                left[name][bird] = gone or bool(rows[bird]["collage"].get("left_out"))
    birds = pl.read_csv(theirs.HERE / "birds.csv", infer_schema_length=None)
    labels = [
        pl.read_csv(theirs.LABELS / f"{part}.csv", infer_schema_length=None)
        for part in ("dev", "test")
    ]
    birds = birds.join(pl.concat(labels, how="vertical_relaxed"), on="id").sort("id")
    sample = theirs.Sample(birds)
    wrong = [
        sample.corrections(np.array([left[name][i] for i in birds["id"]]))
        for name in NAMES
    ]
    values, change = [100 - w[0] for w in wrong], wrong[0] - wrong[1]
    low, high = np.percentile(change[1:], [2.5, 97.5])
    what = "collage: birds left out or kept as people did, %"
    out.add("D2", what, len(birds), values, change[0], low, high, -2, -5)
    print(
        "      birds that the detector misses:", {k: len(v) for k, v in missed.items()}
    )


def cutouts(out: Rows, tables: Path) -> None:
    """From the tables of cutout/score.py measure."""
    import polars as pl

    files = pl.read_parquet(ROOT / "models/cutout/evaluation/files.parquet")
    rejected = [
        pl.read_csv(p).filter(pl.col("rejected"))["id"].to_list()
        for p in (ROOT / "models/cutout/evaluation/checks").glob("dev*.csv")
    ]
    rejected = sum(rejected, [])
    frames = []
    for name in NAMES:
        facts = pl.read_parquet(tables / f"cutout-{name}.parquet")
        facts = facts.join(files.select("id", "group", "source"), on="id")
        facts = facts.filter(~pl.col("id").is_in(rejected)).sort("id")
        spoiled = facts.select(
            (pl.col("lost") > 0.1)
            | (pl.col("stray").fill_null(0) > 0.1)
            | (pl.col("gone") > 0)
        )
        frames.append((facts, spoiled.to_series().fill_null(True).to_numpy()))
    assert frames[0][0]["id"].to_list() == frames[1][0]["id"].to_list()
    hits, who = [f[1] for f in frames], frames[0][0]["group"].to_list()
    what = "cutout: spoiled cutouts, %"
    out.share("D3", what, hits, np.ones((2, len(who))), who, 1, 2.5)


def species(out: Rows, records: Path) -> None:
    runs = {
        name: read(records / f"ident-{name}-test2.jsonl") for name in ("label", *NAMES)
    }
    group = pd.read_parquet(score.HERE / "files.parquet").set_index("id").group
    same, who = [[], []], []

    def best(bird: dict) -> str:
        return bird["species"]["guesses"][0]["scientific"]

    for key, record in runs["label"].items():
        truth = {b["tag"]: best(b) for b in record["birds"]}
        others = [{b["tag"]: best(b) for b in runs[n][key]["birds"]} for n in NAMES]
        for tag, name in truth.items():
            for k, other in enumerate(others):
                same[k].append(other[tag] == name)
            who.append(group[key])
    what = "identify: same species as with the labeled box, %"
    out.share("D4", what, same, np.ones((2, len(who))), who, -1, -3)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--tables", type=Path)
    parser.add_argument("--part", choices=["dev", "test"], required=True)
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--judged", type=Path, default=score.HERE / "judged.csv")
    parser.add_argument("--beaker", type=Path, default=Path("beaker"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.part == "test" and not args.open:
        sys.exit("test2 is sealed. To open it, once and for all, use --open")
    out = Rows()
    print(f"{'':62s} {'':8s} present small  change")
    labeled(out, args.records, "dev" if args.part == "dev" else "test2", args.judged)
    if args.part == "test":
        flocks(out, args.records, args.tables)
        without(out, args.records)
        one_bird(out, args.records, args.tables)
        directions(out, args.records, args.tables)
        scenes(out, args.records, args.tables)
        culling(out, args.records, args.beaker)
        collages(out, args.records)
        cutouts(out, args.tables)
        species(out, args.records)
    if args.out:
        out.save(args.out)


if __name__ == "__main__":
    main()
