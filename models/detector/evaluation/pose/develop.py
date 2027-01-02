"""Compare features, heads and training data for pose and habitat on the development half, by cross-validation.

    python develop.py DATA inputs|heads|curve|pool [--task pose|habitat]

DATA has `meta/dev.parquet` and the files of `archive/detector_v2/features.py` in `features/`. Five folds, split by photographer;
the strength of the regularization is chosen inside each training fold. Numbers are for the random part R.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[4] / "archive" / "detector_v2"))
from heads import HIDDEN, best_strength, fit, folds  # noqa: E402
from train_heads import (  # noqa: E402
    CLASSES,
    SURE,
    VIEWS,
    Labels,
    Pool,
    row_weights,
    training_set,
)

ALL = "b3+b6+b9+b12+map"


class Task:
    """Scores the probabilities of one task."""

    def __init__(self, name: str, y: np.ndarray):
        self.name, self.y = name, y
        self.shown = np.array([c not in HIDDEN for c in CLASSES[name]])
        # Shown on this share of the photos when precisions are compared.
        self.cover = 0.88 if name == "pose" else 0.72

    def __call__(self, p: np.ndarray, found: np.ndarray, rows: np.ndarray) -> dict:
        """`p` has the probabilities, `found` where there is a bird; both of all photos."""
        p, y, found = p[rows], self.y[rows], found[rows]
        best = p.argmax(1)
        right = y[np.arange(len(y)), best] > 0
        sure = np.where(found & self.shown[best], p.max(1), 0)
        order = np.argsort(-sure, kind="stable")
        some = order[: round(self.cover * len(p))]
        result = {
            "right": 100 * (right & found).mean(),
            "loss": -(y * np.log(p + 1e-9)).sum(1)[found].mean(),
            f"right of {self.cover:.0%} shown": 100 * right[some].mean(),
        }
        precision = np.cumsum(right[order]) / np.arange(1, len(p) + 1)
        for bar in (0.92, 0.94) if self.name == "pose" else (0.85, 0.87):
            enough = (precision >= bar) & (sure[order] > 0)
            share = (enough.nonzero()[0].max(initial=-1) + 1) / len(p)
            result[f"shown at {bar:.0%}"] = 100 * share
        if self.name == "pose":
            flying, called = y[:, 0] > 0, found & (best == 0)
            result["flight precision"] = 100 * flying[called].mean()
            result["flight recall"] = 100 * called[flying].mean()
        return result


def lowest(right: np.ndarray, sure: np.ndarray, bar: float) -> float:
    """The lowest threshold at which this share of the answers above it is right."""
    order = np.argsort(-sure, kind="stable")
    precision = np.cumsum(right[order]) / np.arange(1, len(order) + 1)
    enough = np.flatnonzero((precision >= bar) & (sure[order] > 0))
    return float(sure[order][enough.max()]) if len(enough) else 1.0


class Study(Labels):
    """The labeled photos in five folds that share no photographer."""

    def __init__(self, data: Path, task: str):
        super().__init__(data, task)
        self.scores = Task(task, self.y)
        self.fold = folds(self.groups, 5)
        self.random = (self.table.part == "R").to_numpy()
        self.found = self.views["whole"].score[self.rows] >= SURE
        self.lines: list[dict] = []

    def cross(self, inputs: str, hidden: int = 0, views=VIEWS[:1], share=1.0):
        """Out-of-fold probabilities with the labels alone."""
        p = np.zeros_like(self.y)
        for k in range(5):
            use = self.fold != k
            if share < 1:
                names = np.unique(self.groups[use])
                chosen = np.random.default_rng(k).permutation(names)
                use &= np.isin(self.groups, chosen[: round(share * len(names))])
            take = {view: use & self.usable(view) for view in views}
            x = np.concatenate([self.x(inputs, v)[t] for v, t in take.items()])
            y = np.concatenate([self.y[t] for t in take.values()])
            groups = np.concatenate([self.groups[t] for t in take.values()])
            weights = np.full(len(x), 1 / len(views), np.float32)
            strength = best_strength(x, y, groups, weights, hidden)
            [head] = fit(x, y, weights, (strength,), hidden)
            test = self.fold == k
            p[test] = head(self.x(inputs)[test])
        return p

    def with_pool(self, pool: Pool, inputs: str, weights, strengths, hidden: int = 0):
        """Out-of-fold probabilities for every weight of the pool and strength of the regularization, and the teacher's.

        The photographers of a fold are neither among the labels nor in the pool that its head learns from, and its
        labels do not reach the pool through the teacher of the poses either.
        """
        p = {(w, s): np.zeros_like(self.y) for w in weights for s in strengths}
        teacher = np.zeros_like(self.y)
        for k in range(5):
            test = self.fold == k
            x, y, labeled, own = training_set(
                self, pool, inputs, ~test, away=self.groups[test]
            )
            if own is not None:
                teacher[test] = own[test]
            for w in weights:
                rows = slice(None) if w else slice(labeled)
                each = row_weights(len(x), labeled, w)
                heads = fit(x[rows], y[rows], each[rows], strengths, hidden)
                for s, head in zip(strengths, heads, strict=True):
                    p[w, s][test] = head(self.x(inputs)[test])
        return p, teacher

    def thresholds(self, p: np.ndarray) -> dict[str, float]:
        """The rule of PLAN.md, on part R."""
        rows = self.random & self.found
        p, y = p[rows], self.y[rows]
        best = p.argmax(1)
        right = y[np.arange(len(y)), best] > 0
        sure = np.where(self.scores.shown[best], p.max(1), 0)
        if self.task == "habitat":
            return {"threshold": lowest(right, sure, 0.87)}
        flying = best == 0
        flight = lowest(right[flying], sure[flying], 0.96)
        rest = lowest(right, np.where(flying & (sure < flight), 0, sure), 0.94)
        return {"threshold": rest, "flight_threshold": max(flight, rest)}

    def report(self, name: str, p: np.ndarray, start: float) -> None:
        scores = self.scores(p, self.found, self.random)
        if not self.lines:
            print("| " + " | ".join(["", *scores, "s"]) + " |")
        self.lines.append({"name": name, **scores})
        values = (f"{v:.3f}" if k == "loss" else f"{v:.1f}" for k, v in scores.items())
        print(
            f"| {name} | {' | '.join(values)} | {time.time() - start:.0f} |", flush=True
        )


INPUTS = {
    "pose": [
        "q",
        "q0+q1+q2+q3+q",
        "box:map",
        "box:b12",
        "box:b9+b12",
        f"box:{ALL}",
        f"ring:{ALL}",
        f"box+ring:{ALL}",
        "box+ring:b9+b12+map",
        "box+ring:b6+b9+b12",
        "box+ring:b9",
        f"box+below+above+beside:{ALL}",
        "box+below+above+beside:b9+b12",
        f"box+ring+below:{ALL}",
        f"q,box+ring:{ALL}",
        f"q0+q1+q2+q3+q,box+ring:{ALL}",
        f"box+ring+outside:{ALL}",
        f"q,box+below+above+beside+outside:{ALL}",
    ],
    "habitat": [
        "outside:map",
        "outside:b12",
        "outside:b9",
        "outside:b9+b12",
        "outside:b6+b9+b12",
        f"outside:{ALL}",
        f"all:{ALL}",
        f"top+middle+bottom:{ALL}",
        f"outside+ring:{ALL}",
        f"outside+top+middle+bottom:{ALL}",
    ],
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("data", type=Path)
    parser.add_argument("what", choices=("inputs", "heads", "curve", "pool"))
    parser.add_argument("--task", choices=("pose", "habitat"), default="pose")
    parser.add_argument("--inputs", nargs="*")
    parser.add_argument("--hidden", type=int, default=0)
    pool = parser.add_argument_group("pool")
    pool.add_argument(
        "--weights",
        type=float,
        nargs="*",
        default=[0, 0.03, 0.1, 0.3, 1],
        help="how much a photo of the pool counts, against 1 for a labeled one",
    )
    pool.add_argument(
        "--strengths",
        type=float,
        nargs="*",
        default=[1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2],
        help="of the regularization",
    )
    pool.add_argument("--keep", type=Path, help="store the out-of-fold answers here")
    args = parser.parse_args()
    study = Study(args.data, args.task)
    found = study.found[study.random].mean()
    print(f"{study.random.sum()} photos of part R, a bird found in {found:.1%}")
    more = Pool(args.data, study) if args.what == "pool" else None
    layer = f", MLP {args.hidden}" if args.hidden else ""
    for inputs in args.inputs or INPUTS[args.task]:
        start = time.time()
        if args.what == "inputs":
            study.report(inputs + layer, study.cross(inputs, args.hidden), start)
        elif args.what == "heads":
            for views in (VIEWS[:1], VIEWS[:2], VIEWS):
                p = study.cross(inputs, args.hidden, views)
                study.report(f"{inputs}{layer}, {'+'.join(views)}", p, start)
        elif args.what == "curve":
            for share in (0.125, 0.25, 0.5, 1.0):
                p = study.cross(inputs, args.hidden, share=share)
                study.report(f"{inputs}{layer}, {share:.1%} of the labels", p, start)
        else:
            found, teacher = study.with_pool(
                more, inputs, args.weights, args.strengths, args.hidden
            )
            if teacher.any():
                study.report("the teacher, on BioCLIP 2", teacher, start)
            for (w, s), p in found.items():
                name = f"{inputs}{layer}, pool x {w:g}, strength {s:g}"
                study.report(name, p, start)
            if len(found) == 1:
                [p] = found.values()
                print("thresholds:", study.thresholds(p))
            if args.keep:
                name = f"{args.task} {inputs} {args.hidden}.npz"
                kept = {f"{w:g} {s:g}": p for (w, s), p in found.items()}
                np.savez(args.keep / name, teacher=teacher, **kept)


if __name__ == "__main__":
    main()
