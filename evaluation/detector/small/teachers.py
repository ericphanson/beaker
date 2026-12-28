"""Compare detectors as teachers: which one finds most birds on development photos at an equal number of false boxes?

    python teachers.py fetch --data DIR        photos: the detector's validation split, and `dev` of evaluation/detector
    python teachers.py run --data DIR --checkpoint final.pth --dfine D-FINE NAME...
    python teachers.py show --data DIR NAME...

`fetch` reads signed links from the environment (PACK and EVAL, see tools/bunny.py). It never writes a photo of a sealed
part. D-FINE is a clone of https://github.com/Peterande/D-FINE with its checkpoints in it.
"""

import argparse
import os
import sys
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PART = 1_048_576_000
LEAST = 0.05
BINS = [0, 0.05, 0.1, 0.2, 2]
# The part of a photo that each look covers: left, top, right, bottom.
WHOLE = [(0.0, 0.0, 1.0, 1.0)]
QUARTERS = [(x, y, x + 0.6, y + 0.6) for y in (0.0, 0.4) for x in (0.0, 0.4)]


def ranged(url: str, start: int, size: int) -> bytes:
    request = urllib.request.Request(
        url, headers={"Range": f"bytes={start}-{start + size - 1}"}
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=60) as answer:
                return answer.read()
        except OSError:
            if attempt == 3:
                raise
    raise AssertionError


def packed(url: str, offset: int, size: int) -> bytes:
    """A photo of the packed training set, which is stored in parts of the same size."""
    data = b""
    while size:
        part, start = divmod(offset, PART)
        some = min(size, PART - start)
        data += ranged(f"{url}/train/train.bin.{part:02d}", start, some)
        offset, size = offset + some, size - some
    return data


def fetch(args) -> None:
    pack = pd.read_parquet(args.data / "train-parts.parquet")
    pack = pack[pack.split == "dev"]
    (args.data / "photos").mkdir(exist_ok=True)

    def one(r) -> None:
        path = args.data / "photos" / f"{r.id}.jpg"
        if not path.exists():
            path.write_bytes(packed(os.environ["PACK"], r.offset, r.size))

    with ThreadPoolExecutor(32) as pool:
        list(pool.map(one, pack.itertuples()))
    files = pd.read_parquet(HERE.parent / "files.parquet")
    wanted = set(files[files.split == "dev"].id)
    link = f"{os.environ['EVAL']}/detector-photos.tar"
    with (
        urllib.request.urlopen(link) as stream,
        tarfile.open(fileobj=stream, mode="r|") as tar,
    ):
        for member in tar:
            key = Path(member.name).stem
            if member.isfile() and "/photos/" in member.name and key in wanted:
                path = args.data / "photos" / f"{key}.jpg"
                path.write_bytes(tar.extractfile(member).read())


def photos(data: Path) -> list[dict]:
    """All development photos: boxes of birds in shares of the photo, and what the labels leave open."""
    found = []
    pack = pd.read_parquet(data / "train-parts.parquet")
    for r in pack[pack.split == "dev"].itertuples():
        size = np.array([r.width, r.height] * 2, float)
        boxes = np.reshape(r.boxes, (-1, 4)) / size
        ignore = np.reshape(r.ignore, (-1, 4)) / size
        is_bird = np.asarray(r.classes, int) == 0
        of_birds = np.isin(
            np.asarray(r.ignore_classes, int), (0, -1)
        )  # -1 stands for all classes
        found.append(
            {
                "id": r.id,
                "set": f"pack {r.source}",
                "birds": boxes[is_bird],
                "skip": ignore[of_birds],
                "whole": True,
            }
        )
    files = pd.read_parquet(HERE.parent / "files.parquet")
    labels = pd.read_parquet(HERE.parent / "labels.parquet")
    labels = dict(tuple(labels[labels.kind == 0].groupby("id")))
    for r in files[files.split == "dev"].itertuples():
        if r.source == "commons":  # only the number of birds
            continue
        rows, size = labels.get(r.id), np.array([r.width, r.height] * 2, float)
        boxes = (
            np.zeros((0, 4))
            if rows is None
            else rows[["x0", "y0", "x1", "y1"]].to_numpy(float) / size
        )
        skip = (
            np.zeros(len(boxes), bool) if rows is None else rows["skip"].to_numpy(bool)
        )
        whole = bool(r.birds_complete) and r.source != "iberbirds"
        found.append(
            {
                "id": r.id,
                "set": r.source,
                "birds": boxes[~skip],
                "skip": boxes[skip],
                "whole": whole,
            }
        )
    flocks = data / "flockdev.parquet"
    if flocks.exists():
        for key, rows in pd.read_parquet(flocks).groupby("item_id"):
            boxes, sure = (
                rows[["x0", "y0", "x1", "y1"]].to_numpy(float),
                rows["class"].to_numpy() == "bird",
            )
            found.append(
                {
                    "id": key,
                    "set": "flocks",
                    "birds": boxes[sure],
                    "skip": boxes[~sure],
                    "whole": True,
                }
            )
    return [p for p in found if (data / "photos" / f"{p['id']}.jpg").exists()]


def shared(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    low, high = (
        np.maximum(a[:, None, :2], b[None, :, :2]),
        np.minimum(a[:, None, 2:], b[None, :, 2:]),
    )
    return (high - low).clip(0).prod(-1)


def area(a: np.ndarray) -> np.ndarray:
    return (a[:, 2:] - a[:, :2]).clip(0).prod(-1)


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    both = shared(a, b)
    return both / np.maximum(area(a)[:, None] + area(b)[None] - both, 1e-12)


def distinct(boxes: np.ndarray, scores: np.ndarray, most: float) -> np.ndarray:
    kept: list[int] = []
    fit = iou(boxes, boxes)
    for k in np.argsort(-scores):
        if all(fit[k, j] <= most for j in kept):
            kept.append(k)
    return np.array(kept, int)


# --- the detectors -----------------------------------------------------------------------------------------------------


def network(name: str, args, every: bool = False):
    """A function from a batch of RGB photos (0 to 1) to bird scores (or, with `every`, those of all classes) and boxes
    (cx, cy, w, h), and its input size."""
    import torch

    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
    kind, _, side = name.partition("@")
    side = int(side or 0)
    if (
        kind == "ecdet-s"
    ):  # https://github.com/Intellindust-AI-Lab/EdgeCrafter, under Apache 2.0 until August 2026
        clone = args.dfine.parent / "EdgeCrafter" / "ecdetseg"
        sys.path.insert(0, str(clone))
        os.chdir(clone)
        from engine.core import YAMLConfig

        cfg = YAMLConfig("configs/ecdet/ecdet_s.yml", eval_spatial_size=[side, side])
        state = torch.load(
            "ecdet_s_o3652coco.pth", map_location="cpu", weights_only=False
        )
        state = state["ema"]["module"] if "ema" in state else state["model"]
        own = cfg.model.state_dict()
        state = {k: v for k, v in state.items() if k in own and v.shape == own[k].shape}
        print("without weights:", [k for k in own if k not in state][:9])
        cfg.model.load_state_dict(state, strict=False)
        model, bird, scale = cfg.model.deploy().cuda(), 14, lambda x: (x - mean) / std
    elif kind.startswith("dfine"):
        weights = "coco" if kind == "dfine-n" else "obj2coco"
        folder = "" if kind == "dfine-n" else "objects365/"
        size = kind[-1]
        sys.path.insert(0, str(args.dfine))
        os.chdir(args.dfine)
        from src.core import YAMLConfig

        cfg = YAMLConfig(
            f"configs/dfine/{folder}dfine_hgnetv2_{size}_{weights}.yml",
            eval_spatial_size=[side, side],
        )
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
        state = torch.load(
            f"dfine_{size}_{weights}.pth", map_location="cpu", weights_only=False
        )
        state = state["ema"]["module"] if "ema" in state else state["model"]
        own = cfg.model.state_dict()  # anchors depend on the input size
        cfg.model.load_state_dict(
            {k: v for k, v in state.items() if v.shape == own[k].shape}, strict=False
        )
        model, bird, scale = cfg.model.deploy().cuda(), 14, lambda x: x
    else:
        import rfdetr

        if kind == "now":
            sys.path.insert(0, str(HERE.parents[2] / "detector"))
            from model import load

            model, bird = load(args.checkpoint), 0
        elif kind == "tuned":  # RF-DETR Medium, fine-tuned on flocks with one class
            model, bird = rfdetr.RFDETRMedium().model.model, 0
            state = torch.load(args.tuned, map_location="cpu", weights_only=False)
            state = (
                state.get("model", state.get("ema", state))
                if isinstance(state, dict)
                else state
            )
            model.reinitialize_detection_head(state["class_embed.bias"].shape[0])
            print(
                "tuned",
                model.load_state_dict(state, strict=False),
                state["class_embed.bias"].shape,
            )
        else:
            model, bird = (
                getattr(
                    rfdetr, f"RFDETR{kind.removeprefix('coco-').title()}"
                )().model.model,
                16,
            )
        model, scale = model.cuda().eval(), lambda x: (x - mean) / std

    def ask(batch):
        with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
            out = model(scale(batch))
        scores = out["pred_logits"].float().sigmoid()
        return scores if every else scores[..., bird], out["pred_boxes"].float()

    return ask, side


def run(args) -> None:
    import torch

    chosen = photos(args.data)
    for name in args.names:
        out = args.data / f"{name.replace('@', '-')}.parquet"
        if out.exists():
            continue
        plain, _, tiles = name.partition("+")
        ask, side = network(plain, args)

        def read(p, side=side, tiles=tiles):
            picture = cv2.imread(str(args.data / "photos" / f"{p['id']}.jpg"))[
                ..., ::-1
            ]
            height, width = picture.shape[:2]
            looks = WHOLE + (QUARTERS if tiles and max(width, height) > side else [])
            views = []
            for x0, y0, x1, y1 in looks:
                view = picture[
                    int(y0 * height) : round(y1 * height),
                    int(x0 * width) : round(x1 * width),
                ]
                shrinks = max(view.shape[:2]) > side
                views.append(
                    cv2.resize(
                        view,
                        (side, side),
                        interpolation=cv2.INTER_AREA if shrinks else cv2.INTER_LINEAR,
                    )
                )
            return p["id"], looks, np.stack(views)

        rows = []
        with ThreadPoolExecutor(args.workers) as pool:
            for start in range(0, len(chosen), 64):
                answers = list(pool.map(read, chosen[start : start + 64]))
                views = np.concatenate([v for _, _, v in answers])
                scores, boxes = [], []
                for k in range(0, len(views), args.batch):
                    batch = (
                        torch.from_numpy(views[k : k + args.batch])
                        .cuda()
                        .permute(0, 3, 1, 2)
                        .float()
                        / 255
                    )
                    s, b = ask(batch)
                    scores.append(s.cpu().numpy())
                    boxes.append(b.cpu().numpy())
                scores, boxes, at = np.concatenate(scores), np.concatenate(boxes), 0
                for key, looks, _ in answers:
                    all_boxes, all_scores = [], []
                    for x0, y0, x1, y1 in looks:
                        s, b = scores[at], boxes[at]
                        at += 1
                        b = np.concatenate(
                            [b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1
                        ).clip(0, 1)
                        keep = s >= LEAST
                        if (x0, y0, x1, y1) != WHOLE[
                            0
                        ]:  # a box that a tile's inner edge cuts does not count
                            inner = np.array([x0 > 0, y0 > 0, x1 < 1, y1 < 1])
                            cut = (
                                np.concatenate([b[:, :2] < 0.01, b[:, 2:] > 0.99], 1)
                                & inner
                            )
                            keep &= ~cut.any(1)
                        scale = np.array([x1 - x0, y1 - y0] * 2)
                        all_boxes.append(b[keep] * scale + np.array([x0, y0] * 2))
                        all_scores.append(s[keep])
                    b, s = np.concatenate(all_boxes), np.concatenate(all_scores)
                    keep = distinct(b, s, 0.7 if len(looks) == 1 else 0.5)
                    rows += [(key, *b[k], s[k]) for k in keep]
        pd.DataFrame(rows, columns=["id", "x0", "y0", "x1", "y1", "score"]).to_parquet(
            out
        )
        print(name, len(rows), flush=True)


# --- the comparison ----------------------------------------------------------------------------------------------------


def answers(data: Path, name: str) -> pd.DataFrame:
    """The boxes of a detector, or of several joined by `&`: their boxes at IoU 0.5 or more become one, with the mean of
    the scores as log odds. A detector that has no such box counts with the lowest score."""
    first, *others = (
        pd.read_parquet(data / f"{n.replace('@', '-')}.parquet")
        for n in name.split("&")
    )
    if not others:
        return first
    odds = lambda s: np.log(s / (1 - s))  # noqa: E731
    columns = ["x0", "y0", "x1", "y1"]
    groups = [dict(tuple(t.groupby("id"))) for t in (first, *others)]
    rows = []
    for key in set().union(*groups):
        boxes, scores = np.zeros((0, 4)), np.zeros((0, len(groups)))
        for k, group in enumerate(groups):
            if key not in group:
                continue
            some = group[key].sort_values("score", ascending=False)
            theirs, new = some[columns].to_numpy(float), []
            fit = iou(theirs, boxes)
            for j, score in enumerate(some.score):
                free = np.where(scores[:, k] == 0, fit[j], 0)
                if len(free) and free.max() >= 0.5:
                    scores[free.argmax(), k] = score
                else:
                    new.append(j)
            line = np.zeros((len(new), len(groups)))
            line[:, k] = some.score.to_numpy()[new]
            boxes, scores = (
                np.concatenate([boxes, theirs[new]]),
                np.concatenate([scores, line]),
            )
        mean = odds(scores.clip(LEAST, 0.999)).mean(1)
        rows += [
            (key, *b, s) for b, s in zip(boxes, 1 / (1 + np.exp(-mean)), strict=True)
        ]
    return pd.DataFrame(rows, columns=["id", *columns, "score"])


def judge(
    p: dict, boxes: np.ndarray, scores: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """For each labeled bird the score at which it is found, and the scores of the false boxes."""
    order = np.argsort(-scores)
    boxes, scores = boxes[order], scores[order]
    found = np.zeros(len(p["birds"]))
    fit = iou(boxes, p["birds"]) if len(p["birds"]) else np.zeros((len(boxes), 0))
    false = []
    in_skip = np.zeros(len(boxes), bool)
    if len(p["skip"]) and len(boxes):
        in_skip = (shared(boxes, p["skip"]) / area(boxes).clip(1e-12)[:, None]).max(
            1
        ) > 0.5
        in_skip |= iou(boxes, p["skip"]).max(1) >= 0.5
    for k, score in enumerate(scores):
        free = np.where(found == 0, fit[k], 0)
        if len(free) and free.max() >= 0.5:
            found[free.argmax()] = score
        elif not in_skip[k]:
            false.append(score)
    return found, np.array(false)


def results(
    chosen: list[dict], table: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    by_photo = {
        k: (g[["x0", "y0", "x1", "y1"]].to_numpy(float), g.score.to_numpy(float))
        for k, g in table.groupby("id")
    }
    birds, false = [], []
    nothing = (np.zeros((0, 4)), np.zeros(0))
    for p in chosen:
        found, wrong = judge(p, *by_photo.get(p["id"], nothing))
        for box, score in zip(p["birds"], found, strict=True):
            birds.append(
                (p["id"], p["set"], np.sqrt(area(box[None])[0]), len(p["birds"]), score)
            )
        if p["whole"]:
            false += [
                (p["id"], p["set"], len(p["birds"]) + len(p["skip"]), s) for s in wrong
            ]
    return (
        pd.DataFrame(birds, columns=["id", "set", "size", "flock", "score"]),
        pd.DataFrame(false, columns=["id", "set", "birds", "score"]),
    )


def show(args) -> None:
    chosen = photos(args.data)
    whole = {
        s: sum(p["set"] == s and p["whole"] for p in chosen)
        for s in {p["set"] for p in chosen}
    }
    empty = {
        s: sum(p["set"] == s and not len(p["birds"]) + len(p["skip"]) for p in chosen)
        for s in whole
    }
    lines, goal = [], None
    for name in args.names:
        birds, false = results(chosen, answers(args.data, name))
        if goal is None:
            goal = args.false or (false.score >= args.threshold).sum() / sum(
                whole.values()
            )
            print(f"{goal:.3f} false boxes per photo")
        ranked = np.sort(false.score.to_numpy())[::-1]
        threshold = ranked[min(round(goal * sum(whole.values())), len(ranked) - 1)]
        birds["hit"] = birds.score > threshold
        birds["bin"] = pd.cut(birds["size"], BINS)
        line = {"name": name, "threshold": round(threshold, 2), "all": birds.hit.mean()}
        line |= {
            f"<{b.right:g}": v
            for b, v in birds.groupby("bin", observed=True).hit.mean().items()
        }
        line["5+"] = birds[birds.flock >= 5].hit.mean()
        line |= birds.groupby("set").hit.mean().to_dict()
        for s in ("pack nonbirds", "oi-no-bird", "donana"):
            some = false[
                (false.set == s) & (false.birds == 0) & (false.score > threshold)
            ]
            line[f"false {s}"] = some.id.nunique() / max(1, empty.get(s, 0))
        lines.append(
            {
                k: round(100 * v, 1) if isinstance(v, float) and k != "threshold" else v
                for k, v in line.items()
            }
        )
    print(pd.DataFrame(lines).set_index("name").T.to_string())


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("what", choices=("fetch", "run", "show"))
    parser.add_argument(
        "names",
        nargs="*",
        help="now@576, now@704, now@576+tiles, coco-large@704, dfine-x@640, tuned@576;\n"
        "for `show` also several joined by &, such as now@704&dfine-x@640",
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--tuned", type=Path)
    parser.add_argument("--dfine", type=Path)
    parser.add_argument(
        "--threshold", type=float, default=0.5, help="of the first detector"
    )
    parser.add_argument(
        "--false", type=float, help="false boxes per photo, instead of --threshold"
    )
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_intermixed_args()
    args.data = args.data.resolve()
    {"fetch": fetch, "run": run, "show": show}[args.what](args)


if __name__ == "__main__":
    main()
