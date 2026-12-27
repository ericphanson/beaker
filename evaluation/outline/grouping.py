# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "opencv-python-headless"]
# ///
"""Question A of PLAN.md: which way to split a series hides the fewest poses for the length of the list?

    alias grouping="uv run --with-requirements grouping.py python -I grouping.py"
    grouping birds PRIVATE --part dev --out LIST     the birds that need a mask, for masks.py
    grouping dev PRIVATE                             every rule and setting on the dev sequences, and the choice
    grouping test PRIVATE --open                     the frozen settings on the test sequences, once; the outlines of
                                                     BiRefNet, whose masks come later, with --only BiRefNet
    grouping check PRIVATE                           counts in the report of the author's other app, and geometry shuffled between shots
    grouping people SERIES [--looks FILE]            the frozen geometry on pairs of shots by other people; with FILE from
                                                     look.py --photos also the embedding, on the dev part
    grouping limits PRIVATE --series SERIES          afterwards: other limits for the same pose

PRIVATE holds `user-pose-sequences/v1` in pose/, its poses split into poses-dev.json and poses-test.json, what look.py found in
look-<part>.npz, and the masks in masks-a/. SERIES holds the data of ../series, with its runs. Only counts and rates are
printed and saved, in results/.
"""

import argparse
import base64
import csv
import json
from collections import defaultdict
from datetime import datetime
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
TODAY = 2.0  # seconds, `series::GAP`
OTHER_VIEW = 2.0
PAUSES = (
    0,
    0.5,
    1,
    2,
    3,
    5,
    10,
    20,
    30,
    60,
    120,
)  # for time alone; the first makes no series
POSE_PAUSES = 2, 5, 10, 30, 60  # for the rules that look at the pose
STEPS = 100  # thresholds tried for each rule
SIDE = 96  # of an outline
DRAWS = 10_000
KEEPS = 2, 3
OUTLINES = "outline, macOS", "outline, BiRefNet"
# How far two shots of one pose may differ: place of the head in the bird's box, direction of body and head, log of the
# aspect ratio. Rounded from the best setting on dev.
LIMITS = np.array([0.2, np.radians(28), np.radians(38), np.log(1.38)])
FROZEN_PAUSE = 30
WORTH = 2 / 3  # of the poses that time alone hides
CANDIDATES = "geometry", "embedding"
LEVEL = 97.5  # of the candidates' intervals, because there are two


# ── What is known of each shot ───────────────────────────────


class Sequence:
    """The judged shots of a sequence in which beaker finds a bird, by time"""

    def __init__(self, unit: str, entry: dict, rows: list[dict], seen: dict):
        def time(row):
            return datetime.fromisoformat(row["capture_time"]).timestamp()

        everything = sorted(rows, key=lambda r: (time(r), r["original_filename"]))
        judged = [r for r in everything if r["uuid"] in entry["poses"]]
        self.unit, self.missed = unit, sum(r["uuid"] not in seen for r in judged)
        mine = [r for r in judged if r["uuid"] in seen]
        self.names = [r["uuid"] for r in mine]
        self.pose = [entry["poses"][name] for name in self.names]
        self.alike = [set(group) for group in entry["alike"]]
        self.rank = [seen[n]["rank"] + (i,) for i, n in enumerate(self.names)]
        self.everything = [
            (r["uuid"], time(r), float(r["focal_mm"])) for r in everything
        ]
        # For each measure, how similar every two shots are; NaN if it is not known
        self.similar: dict[str, np.ndarray] = {}

    def series(self, pause: float) -> list[list[int]]:
        """As `group` in series.rs, over all photos of the sequence. Gives places in `names`."""
        found, last = [], None
        where = {name: i for i, name in enumerate(self.names)}
        for name, time, focal in self.everything:
            goes_on = last and pause and time - last[0] <= pause
            if not (
                goes_on and max(focal, last[1]) <= OTHER_VIEW * min(focal, last[1])
            ):
                found.append([])
            last = time, focal
            if name in where:
                found[-1].append(where[name])
        return [series for series in found if series]

    def groups(
        self, pause: float, measure: str = "", least: float = 0
    ) -> list[list[int]]:
        if not measure:
            return self.series(pause)
        return [
            [series[i] for i in group]
            for series in self.series(pause)
            for group in linked(self.similar[measure][np.ix_(series, series)], least)
        ]

    def score(self, groups: list[list[int]], keep: int = 1) -> tuple[int, int]:
        """(poses hidden, places). Each group shows the shot or shots that `cull` ranks first."""
        shown = [
            i for g in groups for i in sorted(g, key=lambda i: self.rank[i])[:keep]
        ]
        poses = {self.pose[i] for i in shown}
        for group in self.alike:
            if any(self.names[i] in group for i in shown):
                poses |= {p for p, name in zip(self.pose, self.names) if name in group}
        return len(set(self.pose) - poses), len(shown)


def linked(similar: np.ndarray, least: float) -> list[list[int]]:
    """Groups in which every two are similar enough, or it is not known; the most similar are joined first"""
    count = len(similar)
    unknown = np.isnan(similar)
    worst = np.where(unknown, np.inf, similar)  # least similar pair between two groups
    worst[~unknown & (similar < least)] = -np.inf
    np.fill_diagonal(worst, -np.inf)
    members = [[i] for i in range(count)]
    while count > 1:
        # What nobody knows anything about is joined last.
        order = np.where(np.isposinf(worst), -1e9, worst)
        i, j = sorted(np.unravel_index(np.argmax(order), order.shape))
        if not order[i, j] > -np.inf:
            break
        members[i] += members[j]
        members[j] = []
        worst[i] = worst[:, i] = np.minimum(worst[i], worst[j])
        worst[j] = worst[:, j] = -np.inf
        worst[i, i] = -np.inf
    return [sorted(m) for m in members if m]


def load(private: Path, part: str) -> tuple[list[Sequence], dict]:
    with (private / "pose/MANIFEST.csv").open() as f:
        units = defaultdict(list)
        for row in csv.DictReader(f):
            units[row["unit"]].append(row)
    poses = json.loads((private / f"poses-{part}.json").read_text())
    look = dict(np.load(private / f"look-{part}.npz"))
    found = np.flatnonzero(look["whole_found"])
    seen = {
        str(look["uuid"][i]): {
            "at": i,
            "rank": (bool(look["whole_headless"][i]), float(look["whole_edge"][i])),
        }
        for i in found
    }
    return [Sequence(u, e, units[u], seen) for u, e in poses.items()], (
        look | {"seen": seen}
    )


# ── How similar two shots are ────────────────────────────────


def turned(a, b):
    """Radians between two directions"""
    return np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)


def geometry(look: dict, a: str, i, b: str, j) -> np.ndarray:
    """The four differences between look `a` of shots `i` and look `b` of shots `j`, one per column"""

    def facts(which, k):
        box, head = look[f"{which}_box"][k], look[f"{which}_head"][k]
        size = box[..., 2:] - box[..., :2]
        place = ((head[..., :2] + head[..., 2:]) / 2 - box[..., :2]) / size
        angles = look[f"{which}_angle"][k], look[f"{which}_head_angle"][k]
        return place, *angles, np.log(size[..., 0] / size[..., 1])

    one, other = facts(a, i), facts(b, j)
    return np.stack(
        [
            np.linalg.norm(one[0] - other[0], axis=-1),
            turned(one[1], other[1]),
            turned(one[2], other[2]),
            np.abs(one[3] - other[3]),
        ],
        -1,
    )


def scales(look: dict) -> np.ndarray:
    """How much each number of the geometry differs, as a median, between two looks at the same photo. Where the
    cut-out is the whole photo, both looks are one."""
    both = look["whole_found"] & look["close_found"]
    both = np.flatnonzero(both & (look["whole_box"] != look["close_box"]).any(1))
    return np.nanmedian(geometry(look, "whole", both, "close", both), 0)


def cosines(vectors: np.ndarray) -> np.ndarray:
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    return unit @ unit.T


def fitted(look: dict) -> dict:
    """What the measures take from the dev photos, none of it from labels"""
    found = {"scales": scales(look)}
    for which in ("whole", "close"):
        for name in ("vector", "head_vector"):
            found[f"{which}_{name}"] = np.nanmean(look[f"{which}_{name}"], 0)
    return found


def measure_all(sequences: list[Sequence], look: dict, private: Path, fit: dict):
    mac, ours = mac_outlines(private), {}
    for s in sequences:
        at = np.array([look["seen"][name]["at"] for name in s.names], int)
        for which, suffix in (("whole", ""), ("close", ", close-up")):
            apart = geometry(look, which, at[:, None], which, at[None]) / fit["scales"]
            with np.errstate(invalid="ignore"):
                s.similar["geometry" + suffix] = -np.sqrt(np.nanmean(apart**2, -1))
            apart = np.nanmean(
                (geometry(look, which, at[:, None], which, at[None]) / LIMITS) ** 2, -1
            )
            s.similar["frozen geometry" + suffix] = -4 * apart
            made = {}
            for name in ("vector", "head_vector"):
                vectors = look[f"{which}_{name}"][at]
                made[name, "as it is"] = cosines(vectors)
                made[name, "less the mean"] = cosines(vectors - fit[f"{which}_{name}"])
            for how in ("as it is", "less the mean"):
                bird, head = made["vector", how], made["head_vector", how]
                s.similar[f"embedding, bird, {how}{suffix}"] = bird
                s.similar[f"embedding, head, {how}{suffix}"] = head
                either = np.where(np.isnan(head), bird, (bird + head) / 2)
                s.similar[f"embedding, both, {how}{suffix}"] = either
        small = look["whole_thumbnail"].reshape(len(look["uuid"]), -1)[at]
        s.similar["thumbnail"] = cosines(small - small.mean(1, keepdims=True))
        for name in s.names:
            ours[name] = own_outline(private / f"masks-a/{name}.npz")
        s.similar["outline, macOS"] = overlaps([mac.get(name) for name in s.names])
        s.similar["outline, BiRefNet"] = overlaps([ours[name] for name in s.names])


def overlaps(outlines: list) -> np.ndarray:
    out = np.full((len(outlines),) * 2, np.nan)
    for i, j in combinations(range(len(outlines)), 2):
        a, b = outlines[i], outlines[j]
        if a is not None and b is not None:
            out[i, j] = out[j, i] = (a & b).sum() / max((a | b).sum(), 1)
    return out


def mac_reading(row: dict) -> dict | None:
    """What the author's other app proposes to use: the first of three crops in which macOS finds a subject"""
    if not row.get("size") or row.get("error"):
        return None
    floor = 1024 * (max(row["size"]) / 5184) ** 2
    for way in ("pad2", "pad1.25", "whole"):
        one = row["whole"] if way == "whole" else row["crops"].get(way, {})
        enough = (one.get("pixelsPhotoRim") or 0) >= floor
        if one.get("blurRatioPhotoRim") is not None and enough:
            return one
    return None


def mac_outlines(private: Path) -> dict:
    found = {}
    for line in (private / "pose/readings.jsonl").open():
        row = json.loads(line)
        if one := mac_reading(row):
            bits = np.frombuffer(base64.b64decode(one["outline"]), np.uint8)
            outline = np.unpackbits(bits).reshape(SIDE, SIDE).astype(bool)
            found[row["uuid"]] = outline
    return found


def own_outline(path: Path) -> np.ndarray | None:
    """The mask, cut to its bounds and scaled into the middle of a square of 96 x 96 without changing its shape"""
    if not path.exists():
        return None
    made = np.load(path)
    _, _, w, h = made["view"]
    inside = (made["opacity"] >= 128).astype(np.float32)
    if not inside.any():
        return None
    rows, columns = np.flatnonzero(inside.any(1)), np.flatnonzero(inside.any(0))
    cut = inside[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
    # The model sees the view as a square.
    height, width = cut.shape[0] * h, cut.shape[1] * w
    size = np.maximum(np.rint(np.array([width, height]) / max(width, height) * SIDE), 1)
    size = tuple(size.astype(int).tolist())
    small = cv2.resize(cut, size, interpolation=cv2.INTER_AREA) >= 0.5
    out = np.zeros((SIDE, SIDE), bool)
    y, x = (SIDE - size[1]) // 2, (SIDE - size[0]) // 2
    out[y : y + size[1], x : x + size[0]] = small
    return out


# ── Settings, and what they do ───────────────────────────────


class Setting:
    def __init__(self, rule: str, measure: str, pause: float, least: float = 0, keep=1):
        self.rule, self.measure, self.pause = rule, measure, pause
        self.least, self.keep = least, keep

    def counts(self, sequences) -> np.ndarray:
        """(poses hidden, places) of each sequence"""
        return np.array(
            [
                s.score(s.groups(self.pause, self.measure, self.least), self.keep)
                for s in sequences
            ]
        )

    def __str__(self):
        name = self.measure or f"best {self.keep} of each series"
        limit = f" ≥ {self.least:.3g}" if self.measure else ""
        return f"{name}{limit}, pause {self.pause:g} s"


def time_line(sequences) -> np.ndarray:
    """Time alone at each pause: pauses x sequences x (hidden, places)"""
    return np.array([Setting("time", "", p).counts(sequences) for p in PAUSES])


def at_length(line: np.ndarray, places: float) -> float:
    """Poses that time alone hides in a list of this length. `line`: pauses x (hidden, places)"""
    order = np.argsort(line[:, 1], kind="stable")
    return float(np.interp(places, line[order, 1], line[order, 0]))


def thresholds(sequences, measure: str) -> np.ndarray:
    """Values between which the groups change, spread evenly over the pairs"""
    values = np.concatenate(
        [s.similar[measure][np.triu_indices(len(s.names), 1)] for s in sequences]
    )
    values = values[np.isfinite(values)]
    if not len(values):
        return values
    return np.unique(np.quantile(values, np.linspace(0, 1, STEPS + 1)))


def rule_of(measure: str) -> str:
    kind = measure.split(",")[0]
    base = measure if kind == "outline" else kind
    return base + (", close-up" if measure.endswith("close-up") else "")


def settings(sequences) -> list[Setting]:
    out = [Setting("time", "", p) for p in PAUSES]
    out += [Setting("keep", "", p, keep=k) for p in PAUSES[1:] for k in KEEPS]
    for measure in sequences[0].similar:
        if measure.startswith("frozen"):
            continue
        found = thresholds(sequences, measure)
        if rule_of(measure) in OUTLINES:
            found = np.union1d(np.round(np.arange(0.3, 0.96, 0.01), 2), found[:0])
        out += [
            Setting(rule_of(measure), measure, pause, float(least))
            for pause in POSE_PAUSES
            for least in found
        ]
    return out


def choose(scored: list, length: float) -> dict:
    """For each rule its best setting by the plan"""
    best = {}
    for setting, counts in scored:
        hidden, places = counts.sum(0)
        if places > length or setting.rule == "time":
            continue
        key = hidden, places, setting.pause
        if setting.rule not in best or key < best[setting.rule][0]:
            best[setting.rule] = key, setting, counts
    return {rule: value[1:] for rule, value in best.items()}


def interval(values: np.ndarray, level: float = 95) -> tuple[float, float]:
    low, high = np.percentile(values, [50 - level / 2, 50 + level / 2])
    return float(low), float(high)


def compared(line: np.ndarray, counts: np.ndarray) -> dict:
    """A rule beside time alone at the same length, with intervals over sequences"""
    rng = np.random.default_rng(0)
    n = counts.shape[0]
    hidden, places = counts.sum(0)
    time = at_length(line.sum(1), places)
    drawn = np.empty((DRAWS, 4))
    for k in range(DRAWS):
        some = rng.integers(n, size=n)
        mine = counts[some].sum(0)
        other = at_length(line[:, some].sum(1), mine[1])
        drawn[k] = *mine, other, other - mine[0]
    return {
        "hidden": int(hidden), "hidden_95": interval(drawn[:, 0]),
        "places": int(places), "places_95": interval(drawn[:, 1]),
        "time_hides": time, "time_hides_95": interval(drawn[:, 2]),
        "fewer": time - hidden, "fewer_95": interval(drawn[:, 3]),
        "fewer_wide": interval(drawn[:, 3], LEVEL),
        "share": hidden / time if time else np.nan,
    }  # fmt: skip


def print_table(rows: list[tuple[str, dict]]):
    print(
        "| Rule | Poses hidden | Places | Time alone at this length hides | Fewer | Fewer, share |"
    )
    print("|---|---|---|---|---|---|")
    for name, r in rows:

        def span(key, digits=0):
            low, high = r[f"{key}_95"]
            return f"{r[key]:.{digits}f} ({low:.{digits}f} to {high:.{digits}f})"

        less = f"{1 - r['share']:.0%}" if np.isfinite(r["share"]) else "–"
        print(
            f"| {name} | {span('hidden')} | {span('places')} | {span('time_hides', 1)} | {span('fewer', 1)} | {less} |"
        )


def about(sequences):
    shots = sum(len(s.names) for s in sequences)
    poses = sum(len(set(s.pose)) for s in sequences)
    print(f"{len(sequences)} sequences, {shots} judged shots with a bird, {poses} poses; "
          f"{sum(s.missed for s in sequences)} judged shots without a bird left out")  # fmt: skip


def save(path: Path, scored: list):
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow("rule measure pause threshold keep hidden places".split())
        for s, counts in scored:
            limit = f"{s.least:.4g}" if s.measure else ""
            row = s.rule, s.measure, f"{s.pause:g}", limit, s.keep
            out.writerow([*row, *counts.sum(0)])


def dev(options):
    sequences, look = load(options.private, "dev")
    about(sequences)
    fit = fitted(look)
    print(
        "scales of the geometry (place, body, head, log aspect):",
        fit["scales"].round(4).tolist(),
    )
    measure_all(sequences, look, options.private, fit)
    np.savez(options.private / "fit.npz", **fit)
    scored = [(s, s.counts(sequences)) for s in settings(sequences)]
    save(HERE / "results/grouping-dev.csv", scored)
    line = time_line(sequences)
    print("\nTime alone:")
    for pause, counts in zip(PAUSES, line):
        print(
            f"  {pause:g} s: {counts[:, 0].sum()} hidden, {counts[:, 1].sum()} places"
        )
    today = line[PAUSES.index(TODAY)]
    length = today[:, 1].sum()
    best = choose(scored, length)
    rows = [("today", compared(line, today))]
    rows += [(f"{rule}: {s}", compared(line, c)) for rule, (s, c) in best.items()]
    print(f"\nThe best of each rule in a list of at most {length} places:\n")
    print_table(rows)
    print("\nFor FROZEN:")
    for rule, (s, _) in best.items():
        print(f"    {rule!r}: ({s.measure!r}, {s.pause:g}, {s.least!r}),")


def frozen() -> dict[str, Setting]:
    """What PLAN.md froze, by name"""
    both = "embedding, both, as it is"
    found = {
        "today": Setting("time", "", TODAY),
        "geometry": Setting("geometry", "frozen geometry", FROZEN_PAUSE, -1),
        "embedding": Setting("embedding", both, FROZEN_PAUSE, 0.935),
        "geometry, pause 2 s": Setting("geometry", "frozen geometry", TODAY, -1),
        "embedding, pause 2 s": Setting("embedding", both, TODAY, 0.935),
        "best 2 of each series, 10 s": Setting("keep", "", 10, keep=2),
        "thumbnail": Setting("thumbnail", "thumbnail", 30, 0.48),
        "geometry, close-up": Setting(
            "geometry, close-up", "frozen geometry, close-up", FROZEN_PAUSE, -1
        ),
        "embedding, close-up": Setting(
            "embedding, close-up", "embedding, both, less the mean, close-up", 10, 0.67
        ),
    }
    for rule in OUTLINES:  # the best setting on dev is the same for both
        found[f"{rule}, 0.50, 5 s"] = Setting(rule, rule, 5, 0.50)
    for rule in OUTLINES:
        for pause in (2, 60):
            for least in (0.60, 0.75):
                name = f"{rule}, {least:.2f}, {pause} s"
                found[name] = Setting(rule, rule, pause, least)
    return found


def test(options):
    if not options.open:
        raise SystemExit("the test sequences are sealed. --open shows them, once")
    fit = dict(np.load(options.private / "fit.npz"))
    parts = {}
    for part in ("dev", "test"):
        sequences, look = load(options.private, part)
        about(sequences)
        measure_all(sequences, look, options.private, fit)
        parts[part] = sequences
    wanted = {
        name: s
        for name, s in frozen().items()
        if ("BiRefNet" in name) == (options.only == "BiRefNet")
    }
    saved = []
    for part, sequences in (*parts.items(), ("both", parts["dev"] + parts["test"])):
        line = time_line(sequences)
        counts = {name: s.counts(sequences) for name, s in wanted.items()}
        rows = [(name, compared(line, c)) for name, c in counts.items()]
        print(f"\n## {part}\n")
        print_table(rows)
        for name, r in rows:
            low, high = r["fewer_wide"]
            ends = [
                f"{v:.2f}"
                for key in ("hidden_95", "places_95", "fewer_95", "fewer_wide")
                for v in r[key]
            ]
            numbers = (
                r["hidden"],
                r["places"],
                f"{r['time_hides']:.2f}",
                f"{r['fewer']:.2f}",
            )
            saved.append([part, name, *numbers, *ends])
            if name in CANDIDATES:
                enough = r["hidden"] <= WORTH * r["time_hides"]
                says = (
                    "worth building"
                    if enough and low > 0
                    else "not shown"
                    if r["fewer"] > 0
                    else "fails"
                )
                print(
                    f"\n{name}: {LEVEL}% interval of the difference {low:.1f} to {high:.1f}, {says}"
                )
        if set(CANDIDATES) <= set(counts):
            apart = counts["geometry"] - counts["embedding"]
            rng = np.random.default_rng(1)
            drawn = [
                apart[rng.integers(len(apart), size=len(apart))].sum(0)
                for _ in range(DRAWS)
            ]
            for k, what in enumerate(("poses hidden", "places")):
                low, high = interval(np.array(drawn)[:, k])
                print(
                    f"geometry less embedding, {what}: {apart[:, k].sum()} ({low:.0f} to {high:.0f})"
                )
        for pause, c in zip(PAUSES, line):
            saved.append([part, f"time alone, {pause:g} s", *c.sum(0)])
    name = "test-birefnet" if options.only else "test"
    with (HERE / f"results/grouping-{name}.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            "part rule hidden places time_hides fewer hidden_low hidden_high places_low places_high "
            "fewer_low fewer_high fewer_wide_low fewer_wide_high".split()
        )
        out.writerows(saved)


def check(options):
    """Do these counts agree with those in the report of the author's other app, and does the gain need the right shots?"""
    published = {
        ("dev", 0.60): (16, 216),
        ("dev", 0.75): (7, 273),
        ("test", 0.60): (10, 112),
        ("test", 0.75): (5, 149),
    }
    with (options.private / "pose/MANIFEST.csv").open() as f:
        rows = {row["uuid"]: row for row in csv.DictReader(f)}
    outlines, blur = mac_outlines(options.private), {}
    for line in (options.private / "pose/readings.jsonl").open():
        row = json.loads(line)
        if row["uuid"] in outlines:
            blur[row["uuid"]] = mac_reading(row)["blurRatioPhotoRim"]

    def time(name):
        return datetime.fromisoformat(rows[name]["capture_time"]).timestamp()

    def apart(a, b):
        other = any(
            rows[a][k] != rows[b][k]
            for k in ("focal_mm", "photo_width", "photo_height")
        )
        return other or abs(time(a) - time(b)) > 60

    for (part, least), (hidden_, places_) in published.items():
        hidden = places = 0
        for entry in json.loads(
            (options.private / f"poses-{part}.json").read_text()
        ).values():
            pose = entry["poses"]
            names = sorted((n for n in pose if n in outlines), key=time)
            similar = overlaps([outlines[n] for n in names])
            for i, j in combinations(range(len(names)), 2):
                if apart(names[i], names[j]):
                    similar[i, j] = similar[j, i] = -1
            groups = (
                [[names[i] for i in g] for g in linked(similar, least)] if names else []
            )
            tops = {min(g, key=lambda n: (blur[n], time(n))) for g in groups}
            shown = {pose[n] for n in tops | (pose.keys() - set(names))}
            for group in entry["alike"]:
                if tops & set(group):
                    shown |= {p for n, p in pose.items() if n in group}
            hidden += len(set(pose.values()) - shown)
            places += len(groups) + len(pose) - len(names)
        print(
            f"{part}, overlap {least}: {hidden} hidden, {places} places; published {hidden_}, {places_}"
        )

    print(
        "\nGeometry and embedding shuffled between the shots of a sequence, mean of 200:"
    )
    fit = dict(np.load(options.private / "fit.npz"))
    rng = np.random.default_rng(0)
    for part in ("dev", "test"):
        sequences, look = load(options.private, part)
        measure_all(sequences, look, options.private, fit)
        curve = time_line(sequences).sum(1)
        for name in CANDIDATES:
            setting = frozen()[name]
            right = [s.similar[setting.measure] for s in sequences]
            drawn = []
            for _ in range(200):
                for s, similar in zip(sequences, right):
                    order = rng.permutation(len(similar))
                    s.similar[setting.measure] = similar[np.ix_(order, order)]
                drawn.append(setting.counts(sequences).sum(0))
            for s, similar in zip(sequences, right):
                s.similar[setting.measure] = similar
            hidden, places = np.mean(drawn, 0)
            time_hides = at_length(curve, places)
            print(
                f"{part}, {name}: {hidden:.1f} hidden, {places:.1f} places; time alone {time_hides:.1f}"
            )


# ── Other people's photos ────────────────────────────────────


def facts_of(row: dict) -> dict:
    """What the geometry needs, of the bird that `cull` judges the photo by"""
    nothing = {
        "box": [np.nan] * 4,
        "head": [np.nan] * 4,
        "angle": np.nan,
        "head_angle": np.nan,
    }

    def rank(bird):
        s = bird["sharpness"]
        return s["part"] != "head", s["pixels"] / s["resolved"] if s[
            "resolved"
        ] else np.inf

    def corners(found):
        return [found["bbox"][k] for k in ("x1", "y1", "x2", "y2")]

    birds = [b for b in row.get("birds") or [] if b.get("sharpness")]
    found = {
        "taken": datetime.fromisoformat(row["taken"]),
        "focal": row.get("focal_mm"),
        "birds": len(birds),
    }
    if not birds:
        return found | nothing
    best = min(birds, key=rank)
    head = best.get("head")
    return found | {
        "box": corners(best),
        "angle": np.radians(best.get("angle_degrees", np.nan)),
        "head": corners(head) if head else [np.nan] * 4,
        "head_angle": np.radians(head.get("angle_degrees", np.nan)) if head else np.nan,
    }


def pairs_of_people(series: Path) -> list[dict]:
    """A row for each judge who could tell, so that each counts half where they differ"""
    rows = []
    for part in ("dev", "test-1", "test-2"):
        seen = {}
        for source in ("flickr", "pairs"):
            with (series / f"runs/facts-2/{part}/{source}-detect.jsonl").open() as f:
                seen |= {Path(r["photo"]).stem: r for r in map(json.loads, f)}
        with (HERE.parent / f"series/labels/labels-{part}.csv").open(newline="") as f:
            labels = [
                r
                for r in csv.DictReader(f)
                if r["kind"] == "two" and r["repeat"] == "0"
            ]
        for label in labels:
            if label["control"] or not label["stratum"].startswith(("flickr", "pairs")):
                continue
            names = label["shots"].split()
            two = [facts_of(seen[name]) for name in names]
            for judge in "12":
                if label[f"bird_{judge}"] == "yes" and label[f"one_{judge}"] in (
                    "yes",
                    "no",
                ):
                    row = {
                        "part": part,
                        "who": label["who"],
                        "weight": float(label["weight"] or 1) / 2,
                    }
                    rows.append(
                        row
                        | {
                            "one": label[f"one_{judge}"] == "yes",
                            "two": two,
                            "names": names,
                        }
                    )
    return rows


def people(options):
    rows = pairs_of_people(options.private)
    first, second = ([row["two"][k] for row in rows] for k in (0, 1))
    keys = "box", "head", "angle", "head_angle"
    look = {
        f"{w}_{k}": np.array([t[k] for t in two], float)
        for w, two in (("a", first), ("b", second))
        for k in keys
    }
    every = np.arange(len(rows))
    with np.errstate(all="ignore"):
        apart = 4 * np.nanmean(
            (geometry(look, "a", every, "b", every) / LIMITS) ** 2, -1
        )
    same = ~(apart > 1)  # also if nothing is known
    seconds = np.array(
        [abs((b["taken"] - a["taken"]).total_seconds()) for a, b in zip(first, second)]
    )
    zoom = np.array(
        [
            not (a["focal"] and b["focal"])
            or max(a["focal"], b["focal"]) <= OTHER_VIEW * min(a["focal"], b["focal"])
            for a, b in zip(first, second)
        ]
    )
    rules = {f"time alone, {p} s": zoom & (seconds <= p) for p in (2, 1, 3, 5, 10, 30)}
    rules |= {
        f"geometry, pause {p} s": rules[f"time alone, {p} s"] & same
        for p in (2, 5, 10, 30)
    }
    if options.looks:
        looks = dict(np.load(options.looks))
        at = {str(name): i for i, name in enumerate(looks["uuid"])}
        near = []
        for row in rows:
            two = [at.get(name) for name in row["names"]]
            both = [
                cosines(looks[f"whole_{k}"][two])[0, 1] if None not in two else np.nan
                for k in ("vector", "head_vector")
            ]
            near.append(both[0] if np.isnan(both[1]) else sum(both) / 2)
        near = ~(np.array(near) < 0.935)
        rules |= {
            f"embedding, pause {p} s": rules[f"time alone, {p} s"] & near
            for p in (2, 5, 10, 30)
        }
    several = np.array([max(a["birds"], b["birds"]) > 1 for a, b in zip(first, second)])
    part = np.array([row["part"] for row in rows])
    groups = {"all": every >= 0, "one bird": ~several, "several birds": several}
    groups |= {p: part == p for p in ("dev", "test-1", "test-2")}
    one = np.array([row["one"] for row in rows])
    weight = np.array([row["weight"] for row in rows])
    who = np.array([row["who"] for row in rows])
    saved = []
    for group, mask in groups.items():
        _, person = np.unique(who[mask], return_inverse=True)
        count = person.max() + 1
        draws = np.random.default_rng(0).multinomial(
            count, np.full(count, 1 / count), DRAWS
        )

        def sums(values):
            return np.bincount(person, values[mask] * weight[mask], count)

        print(f"\n## {group}: {mask.sum() / 2:.0f} pairs, {count} people\n")
        print(
            "| Rule | Wrongly joined | less today's | Wrongly cut | less today's |\n|---|---|---|---|---|"
        )
        today = None
        for name, joined in rules.items():
            if name.startswith("embedding") and group != "dev":
                continue
            shares = []
            for top, bottom in ((joined & ~one, joined), (~joined & one, one)):
                top, bottom = sums(top), sums(bottom)
                with np.errstate(all="ignore"):
                    shares.append(
                        (top.sum() / bottom.sum(), draws @ top / (draws @ bottom))
                    )
            today = today or shares
            cells = []
            for (value, drawn), (value_0, drawn_0) in zip(shares, today):
                low, high = np.nanpercentile(drawn, [2.5, 97.5])
                less = np.nanpercentile(drawn - drawn_0, [2.5, 97.5])
                cells += [f"{value:.1%} ({low:.1%} to {high:.1%})"]
                cells += [
                    f"{100 * (value - value_0):+.1f} ({100 * less[0]:.1f} to {100 * less[1]:.1f})"
                ]
                saved.append(
                    [
                        group,
                        name,
                        len(cells) // 2,
                        *(
                            f"{v:.4f}"
                            for v in (value, low, high, value - value_0, *less)
                        ),
                    ]
                )
            print(f"| {name} | " + " | ".join(cells) + " |")
    with (HERE / "results/grouping-people.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            "group rule measure value low high less_today less_low less_high".split()
        )
        out.writerows(
            [
                [g, n, ("", "wrongly joined", "wrongly cut")[k], *rest]
                for g, n, k, *rest in saved
            ]
        )


def limits(options):
    """Afterwards: what if the limit for the same pose were looser, or only photos of one bird were split? Decides nothing"""
    parts = {}
    for part in ("dev", "test"):
        parts[part], look = load(options.private, part)
        measure_all(parts[part], look, options.private, dict(np.load(options.private / "fit.npz")))  # fmt: skip
    rows = pairs_of_people(options.series)
    first, second = ([row["two"][k] for row in rows] for k in (0, 1))
    look = {
        f"{w}_{k}": np.array([t[k] for t in two], float)
        for w, two in (("a", first), ("b", second))
        for k in ("box", "head", "angle", "head_angle")
    }
    every = np.arange(len(rows))
    with np.errstate(all="ignore"):
        apart = (geometry(look, "a", every, "b", every) / LIMITS) ** 2
        apart = 4 * np.nanmean(apart, -1)
    near = np.array(
        [
            abs((b["taken"] - a["taken"]).total_seconds()) <= TODAY
            and (
                not (a["focal"] and b["focal"])
                or max(a["focal"], b["focal"])
                <= OTHER_VIEW * min(a["focal"], b["focal"])
            )
            for a, b in zip(first, second)
        ]
    )
    several = np.array([max(a["birds"], b["birds"]) > 1 for a, b in zip(first, second)])
    one = np.array([row["one"] for row in rows])
    weight = np.array([row["weight"] for row in rows])

    def shares(joined):
        wrong = weight[joined & ~one].sum() / weight[joined].sum()
        return f"{wrong:.1%} | {weight[~joined & one].sum() / weight[one].sum():.1%}"

    print(
        "| Limit of the sum, pause 2 s | dev: hidden, places | test: hidden, places | wrongly joined | wrongly cut | "
        "wrongly joined, several birds stay together | wrongly cut |\n"
        + "|---" * 7
        + "|"
    )
    for limit in (0.5, 1, 1.5, 2, 3, 4, 6, 9, 16, np.inf):
        cells = []
        for sequences in parts.values():
            counts = Setting("", "frozen geometry", TODAY, -limit).counts(sequences)
            cells.append("{}, {}".format(*counts.sum(0)))
        same = ~(apart > limit)
        cells += [shares(near & same), shares(near & (same | several))]
        print(f"| {limit:g} | " + " | ".join(cells) + " |")

    print(
        "\nShots ordered by √s/e, the detail across the head, instead of e:\n\n| Rule | dev | test |\n|---|---|---|"
    )
    for part, sequences in parts.items():
        look = load(options.private, part)[1]
        size = look["whole_head"][:, 2:] - look["whole_head"][:, :2]
        side = np.sqrt(np.sqrt(size.prod(1)))
        for s in sequences:
            for i, name in enumerate(s.names):
                headless, edge, last = s.rank[i]
                at = look["seen"][name]["at"]
                s.rank[i] = headless, edge if headless else edge / side[at], last
    for name in ("today", *CANDIDATES, *(f"{c}, pause 2 s" for c in CANDIDATES)):
        counts = [frozen()[name].counts(q).sum(0) for q in parts.values()]
        cells = " | ".join("{}, {}".format(*c) for c in counts)
        print(f"| {name} | {cells} |")


def birds(options):
    """What needs a mask"""
    with (options.private / "pose/MANIFEST.csv").open() as f:
        path = {r["uuid"]: r["relative_path"] for r in csv.DictReader(f)}
    look = np.load(options.private / f"look-{options.part}.npz")
    with options.out.open("w") as out:
        for i in np.flatnonzero(look["whole_found"]):
            name = str(look["uuid"][i])
            photo = str(options.private / "pose" / path[name])
            row = {"id": name, "photo": photo, "box": look["whole_box"][i].tolist()}
            out.write(json.dumps(row) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    steps = {f.__name__: f for f in (birds, dev, test, check, people, limits)}
    parser.add_argument("step", choices=steps)
    parser.add_argument("private", type=Path, metavar="PRIVATE or SERIES")
    parser.add_argument("--part", choices=["dev", "test"], default="dev")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--open", action="store_true", help="score the test sequences")
    parser.add_argument("--looks", type=Path, help="look.py's file for the dev photos")
    parser.add_argument("--series", type=Path, help="SERIES, for the step `limits`")
    parser.add_argument("--only", choices=["BiRefNet"], help="score nothing else")
    options = parser.parse_args()
    steps[options.step](options)


if __name__ == "__main__":
    main()
