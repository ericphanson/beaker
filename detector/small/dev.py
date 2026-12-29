"""What a detector finds on the development photos: birds at an equal number of false boxes, parts and directions.

    python dev.py --data DIR [--dfine D-FINE] NAME=FILE[@SIDE] ...

FILE is a checkpoint of the small or the present detector, or an ONNX file of either. The photos are those that
`evaluation/detector/small/teachers.py fetch` downloads. The first detector sets the number of false boxes per photo at a
score of 0.5, or --false does. Training calls `summary`.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(HERE.parent),
    str(HERE.parents[1] / "evaluation" / "detector" / "small"),
]
import metrics  # noqa: E402
import teachers  # noqa: E402
from data import BIRD, CLASSES, Labels  # noqa: E402
from teachers import distinct  # noqa: E402
from val2 import photos as second  # noqa: E402

LEAST, FALSE = 0.05, 0.142
RATES, MOST = np.geomspace(0.05, 0.3, 8), 5
MEAN, STD = np.float32([0.485, 0.456, 0.406]), np.float32([0.229, 0.224, 0.225])


class Network:
    """The small detector in PyTorch: a batch of RGB photos (bytes) to boxes, scores, directions and poses."""

    def __init__(self, model, side: int):
        self.model, self.side = model, side

    def __call__(self, photos: np.ndarray) -> tuple[np.ndarray, ...]:
        import torch

        batch = torch.from_numpy(photos).cuda().permute(0, 3, 1, 2).float() / 255
        with torch.inference_mode(), torch.autocast("cuda", torch.float16):
            out = self.model(batch.to(memory_format=torch.channels_last))
        found = (
            out["pred_boxes"],
            out["pred_logits"].float().sigmoid(),
            out["pred_direction"],
            out["pred_pose"].float().softmax(-1),
        )
        return tuple(v.float().cpu().numpy() for v in found)


class Present:
    """The present detector in PyTorch, which has no poses."""

    def __init__(self, path: str, side: int):
        from model import load

        self.model, self.side = load(Path(path)).cuda().eval(), side

    def __call__(self, photos: np.ndarray) -> tuple[np.ndarray, ...]:
        import torch
        from model import normalise

        with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
            out = self.model(
                normalise(torch.from_numpy(photos).cuda().permute(0, 3, 1, 2))
            )
        found = [
            out["pred_boxes"],
            out["pred_logits"].float().sigmoid(),
            out["pred_orient"],
        ]
        return *(v.float().cpu().numpy() for v in found), np.zeros(
            (len(photos), found[0].shape[1], 6), np.float32
        )


class Onnx:
    def __init__(self, path: str, side: int):
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 4
        wanted = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.session = onnxruntime.InferenceSession(
            path,
            options,
            providers=[p for p in wanted if p in onnxruntime.get_available_providers()],
        )
        self.side = self.session.get_inputs()[0].shape[-1]

    def __call__(self, photos: np.ndarray) -> tuple[np.ndarray, ...]:
        answers = []
        for photo in photos:
            photo = ((photo.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[
                None
            ]
            answers.append(
                self.session.run(
                    ["boxes", "logits", "directions", "pose"],
                    {self.session.get_inputs()[0].name: photo},
                )
            )
        boxes, logits, turned, pose = (
            np.concatenate(v) for v in zip(*answers, strict=True)
        )
        return boxes, 1 / (1 + np.exp(-logits)), turned, pose


class Photos:
    def __init__(self, folder: Path, ids: list[str], side: int):
        self.folder, self.ids, self.side = folder, ids, side

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, k: int):
        cv2.setNumThreads(1)
        photo = cv2.imread(
            str(self.folder / f"{self.ids[k]}.jpg"),
            cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
        )[..., ::-1]
        height, width = photo.shape[:2]
        method = cv2.INTER_AREA if max(height, width) > self.side else cv2.INTER_LINEAR
        return (
            self.ids[k],
            width,
            height,
            cv2.resize(photo, (self.side, self.side), interpolation=method),
        )


def predict(
    network, folder: Path, ids: list[str], workers: int = 4, batch: int = 16
) -> pd.DataFrame:
    """One row for each object: photo, class, box in shares of the photo, score, direction (radians) and pose."""
    from torch.utils.data import DataLoader

    rows = []
    for some in DataLoader(
        Photos(folder, ids, network.side), batch, num_workers=workers, collate_fn=list
    ):
        boxes, scores, turned, poses = network(np.stack([s[3] for s in some]))
        for (key, width, height, _), b, s, o, p in zip(
            some, boxes, scores, turned, poses, strict=True
        ):
            b = np.concatenate(
                [b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1
            ).clip(0, 1)
            angles = np.arctan2(
                o[:, 1] * height, o[:, 0] * width
            )  # the photo was squeezed into a square
            other = s[:, len(CLASSES) :].max(1, initial=0)  # people, animals, things
            for kind in range(len(CLASSES)):
                good = np.flatnonzero(s[:, kind] >= LEAST)
                good = good[distinct(b[good], s[good, kind], 0.7)]
                rows += [
                    (
                        key,
                        kind,
                        *b[k],
                        s[k, kind],
                        other[k],
                        angles[k],
                        int(p[k].argmax()),
                        p[k].max(),
                        width,
                        height,
                    )
                    for k in good
                ]
    return pd.DataFrame(
        rows,
        columns=[
            "id",
            "kind",
            "x0",
            "y0",
            "x1",
            "y1",
            "score",
            "other",
            "angle",
            "pose",
            "pose_chance",
            "width",
            "height",
        ],
    )


def birds(
    found: pd.DataFrame,
    chosen: list[dict],
    false: float,
    threshold: float | None = None,
) -> tuple[dict, pd.DataFrame]:
    """The birds found at `false` false boxes per photo, and all birds with the score at which each is found."""
    seen, wrong = teachers.results(chosen, found[found.kind == BIRD])
    if threshold is None:
        ranked = np.sort(wrong.score.to_numpy())[::-1]
        threshold = ranked[
            min(round(false * sum(p["whole"] for p in chosen)), len(ranked) - 1)
        ]
    seen["hit"] = seen.score > threshold
    own = ~seen.set.str.startswith("pack ") & (seen.set != "flocks")
    groups = {
        "small": own & (seen["size"] < 0.1),
        "large": own & (seen["size"] >= 0.1),
        "flocks": seen.set == "flocks",
        "under 5%": seen["size"] < 0.05,
        "5-10%": seen["size"].between(0.05, 0.1),
        "10-20%": seen["size"].between(0.1, 0.2),
        "over 20%": seen["size"] > 0.2,
        "all": seen.score >= 0,
    }
    line = {
        name: round(100 * seen.hit[mask].mean(), 1) for name, mask in groups.items()
    }
    line = {
        "choice": round((line["small"] + line["large"] + line["flocks"]) / 3, 1)
    } | line
    for name in ("pack nonbirds", "oi-no-bird"):
        empty = {
            p["id"]
            for p in chosen
            if p["set"] == name and not len(p["birds"]) + len(p["skip"])
        }
        some = wrong[wrong.id.isin(empty) & (wrong.score > threshold)]
        line[f"false {name}"] = round(100 * some.id.nunique() / max(1, len(empty)), 1)
    return line | {"threshold": round(float(threshold), 3)}, seen


def false_rate(found: pd.DataFrame, chosen: list[dict], most: int | None = None):
    """False boxes per photo with a score of 0.5 or more, at most `most` of them in a photo."""
    _, wrong = teachers.results(chosen, found[found.kind == BIRD])
    many = wrong[wrong.score >= 0.5].groupby("id").size()
    return float(many.clip(upper=most).sum() / sum(p["whole"] for p in chosen))


def levels(found: pd.DataFrame, chosen: list[dict]) -> dict:
    """The mean share of birds found (%) at eight rates from 0.05 to 0.3 false boxes per photo, like in compare.py. No more
    than five of them count in a photo. A single rate is a noisier measure, because it depends on a few photos."""
    seen, wrong = teachers.results(chosen, found[found.kind == BIRD])
    wrong = wrong.sort_values("score", ascending=False)
    wrong = np.append(wrong.score[wrong.groupby("id").cumcount() < MOST], 0.0)
    many = (RATES * sum(p["whole"] for p in chosen)).astype(int)
    limits = wrong[np.minimum(many, len(wrong) - 1)]
    share = (seen.score.to_numpy()[:, None] > limits).mean(1)
    own = ~seen.set.str.startswith("pack ") & (seen.set != "flocks")
    groups = {"dev": own, "flocks": seen.set == "flocks"}
    if seen.set.str.startswith("val2").all():
        # Everyday photos and those from nature count the same.
        groups = {name: seen.set == name for name in ("val2 everyday", "val2 nature")}
    line = {name: 100 * float(share[mask].mean()) for name, mask in groups.items()}
    if "dev" not in line:
        line["val2"] = sum(line.values()) / len(line)
    return {name: round(value, 2) for name, value in line.items()}


def differences(
    first: pd.DataFrame,
    second: pd.DataFrame,
    chosen: list[dict],
    false: float,
    most: int | None = None,
) -> dict:
    """How many more birds (in points) `second` finds than `first`, each at `false` false boxes per photo, with 95%
    intervals from drawing photographers and places again. The threshold is chosen again in each draw. With `most`, no
    more false boxes than that count in a photo, because five photos of flowers have half of them all."""
    files = pd.read_parquet(teachers.HERE.parent / "files.parquet")
    group = dict(zip(files.id, files.source + files.group.astype(str), strict=True))
    order = {p["id"]: k for k, p in enumerate(chosen)}
    owner = pd.factorize(pd.Series([group.get(p["id"], p["id"]) for p in chosen]))[0]
    whole = np.array([p["whole"] for p in chosen], float)
    tables = []
    for found in (first, second):
        seen, wrong = teachers.results(chosen, found[found.kind == BIRD])
        wrong = wrong.sort_values("score", ascending=False)
        if most:
            wrong = wrong[wrong.groupby("id").cumcount() < most]
        own = ~seen.set.str.startswith("pack ") & (seen.set != "flocks")
        masks = {
            "all": seen.score >= 0,
            "dev": own,
            "dev, 10% or larger": own & (seen["size"] >= 0.1),
            "flocks": seen.set == "flocks",
        }
        tables.append(
            (
                seen.id.map(order).to_numpy(),
                seen.score.to_numpy(),
                wrong.id.map(order).to_numpy(),
                np.append(wrong.score.to_numpy(), 0.0),
                {name: mask.to_numpy() for name, mask in masks.items()},
            )
        )
    rng, draws = np.random.default_rng(0), []
    for draw in range(1001):
        times = np.ones(owner.max() + 1)
        if draw:
            times = np.bincount(
                rng.integers(0, len(times), len(times)), None, len(times)
            )
        weight = times[owner]
        line = []
        for photo, score, bad, falls, masks in tables:
            many = np.searchsorted(np.cumsum(weight[bad]), false * (weight @ whole))
            hit = score > falls[min(many, len(falls) - 1)]
            line.append(
                [
                    100 * np.average(hit[m], weights=weight[photo[m]])
                    for m in masks.values()
                ]
            )
        draws.append(np.subtract(line[1], line[0]))
    low, high = np.percentile(draws[1:], [2.5, 97.5], axis=0)
    return {
        name: f"{d:+.1f} [{a:+.1f}, {b:+.1f}]"
        for name, d, a, b in zip(tables[0][4], draws[0], low, high, strict=True)
    }


def parts(found: pd.DataFrame, data: Path) -> dict:
    """Heads, eyes, beaks and directions on the validation photos of CUB, as ../metrics.py defines them."""
    pack = pd.read_parquet(data / "train-parts.parquet")
    pack, by_photo = (
        pack[(pack.split == "dev") & (pack.source == "cub")],
        dict(tuple(found.groupby("id"))),
    )
    photos = []
    for r in pack.itertuples():
        mine = by_photo.get(r.id, found[:0])
        labels = Labels(r.boxes, r.classes, r.orient, r.ignore, r.ignore_classes)
        boxes = mine[["x0", "y0", "x1", "y1"]].to_numpy() * [
            r.width,
            r.height,
            r.width,
            r.height,
        ]
        photos.append(
            {
                "boxes": boxes,
                "scores": mine.score.to_numpy(),
                "classes": mine.kind.to_numpy(),
                "angles": mine.angle.to_numpy(),
                "labels": labels,
                "width": r.width,
                "height": r.height,
            }
        )
    levels = [metrics.best_threshold(photos, kind) for kind in range(4)]
    said = metrics.parts_report(photos, levels)
    names = {
        "heads": "head AP50",
        "eyes": "eye within 0.1 head",
        "beaks": "beak within 0.1 head",
        "body error": "body direction, median error in degrees",
        "head error": "head direction, median error in degrees",
        "body within 30": "body direction within 30 degrees",
        "head within 30": "head direction within 30 degrees",
    }
    return {short: round(float(said[name]), 3) for short, name in names.items()}


def summary(
    network,
    data: Path,
    workers: int = 8,
    false: float = FALSE,
    save: Path | None = None,
) -> tuple[dict, dict]:
    """What the network finds on the first validation set, and its levels on both. `save` is for the boxes on the second."""
    chosen, more = teachers.photos(data), second(data / "val2")
    found, other = (
        predict(network, folder / "photos", [p["id"] for p in photos], workers)
        for folder, photos in ((data, chosen), (data / "val2", more))
    )
    if save:
        other.to_parquet(save)
    line = birds(found, chosen, false)[0] | parts(found, data)
    return line, levels(found, chosen) | levels(other, more)


def opened(path: str, dfine: Path):
    path, _, side = path.partition("@")
    if path.endswith(".onnx"):
        return Onnx(path, 0)
    import torch

    state = torch.load(path, map_location="cpu", weights_only=False)["ema"]
    if "net.decoder.up" not in state:
        return Present(path, int(side or 576))
    from network import build, load

    model = build(dfine)
    load(model, state)
    return Network(model.cuda().eval(), int(side or 640))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("detectors", nargs="+", metavar="NAME=FILE[@SIDE]")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--dfine", type=Path)
    parser.add_argument(
        "--false",
        type=float,
        nargs=2,
        help="false boxes per photo: all, and with at most 5 in a photo",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--levels",
        action="store_true",
        help="only the mean recall at eight rates of false boxes, on both validation sets",
    )
    args = parser.parse_args()
    data = args.data.resolve()
    if args.levels:
        for detector in args.detectors:
            name, path = detector.split("=", 1)
            network = opened(path, args.dfine and args.dfine.resolve())
            save = data / f"val2-{name}.parquet"
            line = summary(network, data, args.workers, save=save)
            print(name, json.dumps(line), flush=True)
        return
    chosen, lines, first = teachers.photos(data), {}, None
    false = tuple(args.false) if args.false else None
    for detector in args.detectors:
        name, path = detector.split("=", 1)
        saved = data / f"dev-{name}.parquet"
        if not saved.exists():
            network = opened(path, args.dfine and args.dfine.resolve())
            predict(
                network, data / "photos", [p["id"] for p in chosen], args.workers
            ).to_parquet(saved)
        found = pd.read_parquet(saved)
        if false is None:
            false = false_rate(found, chosen), false_rate(found, chosen, 5)
            print("false boxes per photo: %.4f, with at most 5 a photo %.4f" % false)
        lines[name] = birds(found, chosen, false[0])[0] | parts(found, data)
        print(name, json.dumps(lines[name]), flush=True)
        if first is None:
            first = found
        else:
            for title, rate, most in (
                ("more than the first:", false[0], None),
                ("at most 5 a photo:  ", false[1], 5),
            ):
                print("   ", title, differences(first, found, chosen, rate, most))
    print(pd.DataFrame(lines).to_string())


if __name__ == "__main__":
    main()
