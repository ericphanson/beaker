"""Score the pose and habitat outputs of a finished model against the labels.

    python score.py DATA test|birds|photos --model MODEL.onnx --answers answers.npz

`answers.npz` comes from `answers.py`, and the classes and thresholds are read from the model file. `test` is the test half
of the labeled photos. `birds` and `photos` are the small sets in `birds.csv` and `photos.csv`, whose labels are in
`labels/`. The 95% confidence intervals come from 10,000 resamples of the photographers.

`test` also writes `confusion.csv`: how many photos with each label got each answer (`none` if none was shown), and how
many of these answers count as right. `tools/plots.py` makes the confusion matrices from it.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "archive" / "detector_v2"))
from heads import name_of  # noqa: E402

SURE, SAME, SAMPLES = 0.5, 0.5, 10_000


class Rule:
    """What the program shows, given the probabilities."""

    def __init__(self, model: Path):
        props = onnx.load(model, load_external_data=False).metadata_props
        facts = {p.key.removeprefix("beaker."): p.value for p in props}
        self.classes, self.least = {}, {}
        for task in ("pose", "habitat"):
            if task not in facts:
                continue
            names = self.classes[task] = facts[task].split(",")
            hidden = facts[f"{task}_hidden"].split(",")
            least = np.full(len(names), float(facts[f"{task}_threshold"]))
            for k, name in enumerate(names):
                least[k] = float(facts.get(f"{task}_{name}_threshold", least[k]))
                if name in hidden:
                    least[k] = np.inf
            self.least[task] = least

    def table(self, task: str, p: np.ndarray, found: np.ndarray) -> pd.DataFrame:
        best = p.argmax(1)
        sure = p[np.arange(len(p)), best]
        return pd.DataFrame(
            {
                "answer": np.array(self.classes[task])[best],
                "p": sure,
                "found": found,
                "shown": found & (sure >= self.least[task][best]),
            }
        )


class Shares:
    """Shares of rows, with intervals that resample whole photographers."""

    def __init__(self, photographers):
        codes, _ = pd.factorize(np.asarray(photographers))
        self.codes, n = codes, codes.max() + 1
        draws = np.random.default_rng(0).integers(0, n, (SAMPLES, n))
        self.draws = np.stack([np.bincount(d, minlength=n) for d in draws])

    def __call__(self, hit, among) -> str:
        hit, among = np.asarray(hit, bool), np.asarray(among, bool)
        if not among.any():
            return "- (0)"
        n = self.draws.shape[1]
        top = np.bincount(self.codes, hit & among, n)
        bottom = np.bincount(self.codes, among, n)
        shares = (self.draws @ top) / np.maximum(self.draws @ bottom, 1e-9)
        low, high = np.percentile(shares, [2.5, 97.5])
        share = (hit & among).sum() / among.sum()
        return f"{share:.1%} [{low:.1%}, {high:.1%}] ({among.sum()})"


def summary(name: str, rows: pd.DataFrame) -> None:
    """`rows` has answer, shown, found, right, photographer and label."""
    share, every = Shares(rows.photographer), np.ones(len(rows), bool)
    print(f"\n{name}: {len(rows)} rows, {rows.photographer.nunique()} photographers")
    print("  a bird found      ", share(rows.found, every))
    print("  best answer right ", share(rows.right & rows.found, every))
    print("  shown             ", share(rows.shown, every))
    print("  right if shown    ", share(rows.right, rows.shown))
    if "first" in rows:
        print("  ... first choice  ", share(rows["first"], rows.shown))
    if "flying" in set(rows.answer) | set(rows.label):
        called = rows.shown & (rows.answer == "flying")
        flying = rows.label == "flying"
        print("  flying, precision ", share(flying, called))
        print("  flying, recall    ", share(called, flying))


def by(name: str, rows: pd.DataFrame, key) -> None:
    share = Shares(rows.photographer)
    print(f"\n{name}: shown; right if shown")
    for value, some in rows.groupby(key, sort=False, observed=True):
        here = rows.index.isin(some.index)
        shown, right = share(rows.shown, here), share(rows.right, here & rows.shown)
        print(f"  {value!s:16} {shown}; {right}")


def calibration(rows: pd.DataFrame) -> None:
    rows = rows[rows.found]
    bins = pd.cut(rows.p, [0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1])
    table = rows.groupby(bins, observed=True).agg(
        photos=("p", "size"), said=("p", "mean"), right=("right", "mean")
    )
    gap = (table.photos * (table.said - table.right).abs()).sum() / len(rows)
    print(f"\ncalibration, mean gap {gap:.1%}\n{table.round(3).to_string()}")


def confusion(rows: pd.DataFrame) -> None:
    some = rows[rows.shown]
    print("\nshown answers (columns) by label (rows)")
    print(pd.crosstab(some.label, some.answer).to_string())


def counts(task: str, rows: pd.DataFrame) -> pd.DataFrame:
    """The number of photos for each label and answer, for `confusion.csv`."""
    rows = rows.assign(
        task=task,
        answer=rows.answer.where(rows.shown, "none"),
        right=rows.right & rows.shown,
    )
    groups = rows.groupby(["task", "label", "answer"], as_index=False)
    return groups.agg(photos=("right", "size"), right=("right", "sum"))


def main_bird(answers) -> tuple[np.ndarray, np.ndarray]:
    """The query of the most confident bird of each photo, and whether beaker reports it."""
    best = answers["scores"].argmax(1)
    return best, answers["scores"].max(1) >= SURE


def in_order(answers, names) -> dict[str, np.ndarray]:
    at = pd.Series(np.arange(len(answers["photo"])), answers["photo"]).loc[list(names)]
    return {k: answers[k][at] for k in answers.files if k != "photo"}


def with_habitat(rows: pd.DataFrame, first, second) -> pd.DataFrame:
    """An answer is right if it is the first or second choice of the labeler."""
    second = second.fillna("").where(second.fillna("") != "", first)
    rows = rows.assign(label=first.map(name_of))
    rows["first"] = rows.answer == rows.label
    rows["right"] = rows["first"] | (rows.answer == second.map(name_of))
    return rows


def size_of(boxes: np.ndarray) -> pd.Series:
    """The longer side of the box, in parts of the photo's sides."""
    longer = (boxes[:, 2:] - boxes[:, :2]).max(1)
    return pd.cut(
        pd.Series(longer),
        [0, 0.1, 0.2, 0.4, 1.01],
        labels=["below 10%", "10 to 20%", "20 to 40%", "above 40%"],
        right=False,
    )


def score_test(data: Path, rule: Rule, file) -> None:
    labels = pd.read_parquet(data / "meta" / "test.parquet")
    answers = in_order(file, labels.item)
    best, found = main_bird(answers)
    every = np.arange(len(labels))
    count = pd.Series((answers["scores"] >= SURE).sum(1))
    kinds = {"size of the bird": size_of(answers["boxes"][every, best])}
    kinds["birds found"] = count.clip(upper=2).map({0: "none", 1: "one", 2: "several"})
    tables = []
    for task in rule.classes:
        p = answers[task][every, best] if task == "pose" else answers[task]
        rows = rule.table(task, p, found).assign(photographer=labels.photographer)
        if task == "pose":
            rows["label"] = labels.perch.map(name_of)
            rows["right"] = rows.answer == rows.label
        else:
            rows = with_habitat(rows, labels.habitat, labels.habitat_alt)
        random = labels.part == "R"
        some = rows[random].reset_index(drop=True)
        print(f"\n=== {task} ===")
        summary("Part R", some)
        by("by label", some, "label")
        by("by answer", some, "answer")
        for name, kind in kinds.items():
            by(name, some, kind[random].reset_index(drop=True))
        sure = pd.cut(some.p, [0, 0.5, 0.7, 0.9, 1])
        by("probability", some, sure.cat.remove_unused_categories())
        calibration(some)
        confusion(some)
        tables.append(counts(task, some))
        for part in ("S", "C"):
            summary(f"Part {part}", rows[labels.part == part].reset_index(drop=True))
        rows.assign(item=labels.item, part=labels.part).to_csv(
            data / f"scored-test-{task}.csv", index=False
        )
    pd.concat(tables).to_csv(HERE / "confusion.csv", index=False)


def overlap(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    low, high = np.maximum(box[:2], others[:, :2]), np.minimum(box[2:], others[:, 2:])
    both = np.clip(high - low, 0, None).prod(1)
    areas = (others[:, 2:] - others[:, :2]).prod(1)
    return both / (areas + (box[2:] - box[:2]).prod() - both)


def score_birds(data: Path, rule: Rule, file) -> None:
    birds = pd.read_csv(HERE / "birds.csv", dtype={"photo": str})
    birds = birds.merge(pd.read_csv(HERE / "labels" / "birds-a.csv"), on="item")
    print(f"{birds.pose.isna().sum()} of {len(birds)} birds have no visible pose")
    birds = birds[birds.pose.notna()].reset_index(drop=True)
    birds[["pose", "pose_alt"]] = birds[["pose", "pose_alt"]].map(name_of)
    answers = in_order(file, birds.photo)
    p, found = np.zeros((len(birds), len(rule.classes["pose"]))), []
    for i, box in enumerate(birds[["x0", "y0", "x1", "y1"]].to_numpy()):
        scores = answers["scores"][i] * (overlap(box, answers["boxes"][i]) > SAME)
        p[i] = answers["pose"][i, scores.argmax()]
        found.append(scores.max() >= SURE)
    rows = rule.table("pose", p, np.array(found))
    rows = rows.assign(photographer=birds.photographer, label=birds.pose)
    rows["right"] = rows.answer == rows.label
    summary("Several birds in a photo", rows)
    either = rows.assign(right=rows.right | (rows.answer == birds.pose_alt))
    summary("The same, with the labeler's second choice", either)
    by("by label", rows, "label")
    by("size of the bird", rows, size_of(birds[["x0", "y0", "x1", "y1"]].to_numpy()))
    confusion(rows)
    rows.assign(item=birds.item).to_csv(data / "scored-birds.csv", index=False)


def score_photos(data: Path, rule: Rule, file) -> None:
    photos = pd.read_csv(HERE / "photos.csv")
    photos = photos.merge(pd.read_csv(HERE / "labels" / "photos-a.csv"), on="item")
    photos[["pose", "pose_alt"]] = photos[["pose", "pose_alt"]].map(name_of)
    answers = in_order(file, photos.file.map(lambda name: Path(name).stem))
    best, found = main_bird(answers)
    labels = pd.read_parquet(data / "meta" / "labels.parquet")
    dev = labels[labels.split == "calibration"].observer_id.dropna().astype(int)
    cc0 = photos.set == "cc0"
    by_dev = cc0 & photos.photographer.isin(dev.astype(str))
    print(f"{by_dev.sum()} CC0 photos are by photographers of the development half")
    sets = {
        "CC0": cc0,
        "CC0, other photographers": cc0 & ~by_dev,
        "VOC 2012": photos.set == "voc",
        "Wikimedia Commons": photos.set == "commons",
        "VOC 2012 and Wikimedia Commons": ~cc0,
    }
    for name, here in sets.items():
        here = here.to_numpy()
        some = photos[here].reset_index(drop=True)
        p = answers["pose"][np.arange(len(photos)), best][here]
        rows = rule.table("pose", p, found[here])
        rows = rows.assign(photographer=some.photographer, label=some.pose)
        rows["right"] = rows.answer == rows.label
        rows["second"] = rows.right | (rows.answer == some.pose_alt)
        rows = rows[rows.label.notna()].reset_index(drop=True)
        print(f"\n=== {name}: {len(some)} photos, {len(rows)} with a visible pose ===")
        summary("Pose", rows)
        summary("Pose, or the second choice", rows.assign(right=rows.second))
        confusion(rows)
        if "habitat" in rule.classes:
            rows = rule.table("habitat", answers["habitat"][here], found[here])
            rows = rows.assign(photographer=some.photographer)
            rows = with_habitat(rows, some.habitat, some.habitat_alt)
            summary("Habitat", rows)
            confusion(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("data", type=Path)
    parser.add_argument("set", choices=("test", "birds", "photos"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--answers", type=Path, required=True)
    args = parser.parse_args()
    score = {"test": score_test, "birds": score_birds, "photos": score_photos}[args.set]
    score(args.data, Rule(args.model), np.load(args.answers))


if __name__ == "__main__":
    main()
