"""Fill in the labels that people did not draw.

Only CUB has heads, eyes and beaks, and the other sources miss some birds. Two teachers fix that:

    python teacher.py crops --data DIR          cut CUB's training birds out, as `crops.bin`
    python train.py --data DIR --labels crops.parquet --out DIR/teacher --photos 250000 \\
        --sizes 384 448 512 --mosaic 0          a parts detector that sees one bird, large
    python teacher.py label --data DIR --teacher DIR/teacher/final.pth
                                                write `train-parts.parquet`

`label` runs the parts teacher on every labelled bird. A part it is sure of becomes a label, and one
it is unsure of becomes a region where that class is not taught. It also runs COCO's largest RF-DETR
on whole photos: a bird that it sees and nobody labelled becomes an ignored region.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import metrics
import numpy as np
import pandas as pd
from data import ANY, BEAK, BIRD, EYE, HEAD, Labels, Pack, decode
from evaluate import Detector, ahead

MARGIN = 0.25  # of the bird's box, added on each side of a crop
SIDE = 448  # of the parts teacher's input
SMALLEST = 20  # pixels: the parts of a smaller bird cannot be seen


def crop_box(bird: np.ndarray, width: int, height: int) -> np.ndarray:
    margin = (bird[2:] - bird[:2]) * MARGIN + 4
    box = np.concatenate([bird[:2] - margin, bird[2:] + margin])
    return np.clip(np.round(box), 0, [width, height, width, height]).astype(int)


def crops(args: argparse.Namespace) -> None:
    pack = Pack(args.data / "train.parquet")
    rows, offset = [], 0
    with (args.data / "crops.bin").open("wb") as out:
        for i in np.flatnonzero(pack.table.source == "cub"):
            labels, (height, width) = pack.labels(i), pack.shape(i)
            box = crop_box(labels.boxes[0], width, height)
            pixels = decode(pack.jpeg(i))[box[1] : box[3], box[0] : box[2]]
            jpeg = cv2.imencode(
                ".jpg", pixels[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95]
            )[1].tobytes()
            moved = labels.map(np.ones(2), -box[:2])
            old = pack.table.loc[i].to_dict()
            old |= {"boxes": moved.boxes.ravel(), "offset": offset, "size": len(jpeg)}
            rows.append(old | {"width": pixels.shape[1], "height": pixels.shape[0]})
            offset += out.write(jpeg)
    pd.DataFrame(rows).to_parquet(args.data / "crops.parquet")
    print(len(rows), "crops")


ABSENT, SURE_HEAD = 0.1, 0.5


def part_thresholds(teacher: Detector, data: Path) -> dict[int, tuple[float, float]]:
    """Per class, the score below which a part counts as absent, and the score above which it is
    labelled, which is where 97% of the boxes on held-out crops are right.

    Those crops are sharp and nearly all show a head, so they cannot say what a low score means for
    a blurred bird or one that hides its head. Hence the two constants."""
    pack = Pack(data / "crops.parquet", "dev")
    seen = {c: ([], [], 0) for c in (HEAD, EYE, BEAK)}
    for i in range(len(pack)):
        labels, (height, width) = pack.labels(i), pack.shape(i)
        boxes, scores, _ = look(teacher, [decode(pack.jpeg(i))])[0]
        for c, (all_scores, verdicts, truths) in seen.items():
            truth = labels.boxes[labels.classes == c]
            query = np.argsort(-scores[:, c])[:3]
            found = boxes[query] * [width, height, width, height]
            verdict, _ = metrics.match(found, scores[query, c], truth, truth[:0], 0.4)
            all_scores.append(scores[query, c])
            verdicts.append(verdict)
            seen[c] = (all_scores, verdicts, truths + len(truth))
    chosen = {}
    for c, (scores, verdicts, truths) in seen.items():
        scores, right = np.concatenate(scores), np.concatenate(verdicts) == 1
        grid = np.arange(0.05, 0.95, 0.01)
        precision = np.array(
            [right[scores >= t].mean() if (scores >= t).any() else 1 for t in grid]
        )
        recall = np.array([(right & (scores >= t)).sum() / truths for t in grid])
        high = (
            grid[np.argmax(precision >= 0.97)]
            if (precision >= 0.97).any()
            else grid[precision.argmax()]
        )
        if c == HEAD:
            high = max(high, SURE_HEAD)
        chosen[c] = (ABSENT, float(high))
        at = int(np.argmin(abs(grid - high)))
        print(
            f"class {c}: label at {high:.2f} (recall {recall[at]:.3f}), nothing below {ABSENT}",
            flush=True,
        )
    return chosen


def look(detector: Detector, images: list[np.ndarray]):
    """(boxes in fractions of each image, scores by class, direction vectors) per image."""
    side = (detector.side, detector.side)
    batch = np.stack(
        [cv2.resize(image, side, interpolation=cv2.INTER_AREA) for image in images]
    )
    boxes, scores, orient = detector(batch)
    centre, size = boxes[..., :2], boxes[..., 2:]
    return list(
        zip(
            np.concatenate([centre - size / 2, centre + size / 2], -1),
            scores,
            orient,
            strict=True,
        )
    )


def parts_of(bird, crop, answer, thresholds):
    """Labels for one bird, in photo pixels: its body angle, its parts, and the unsure regions."""
    boxes, scores, orient = answer
    size = crop[2:] - crop[:2]
    boxes = boxes * np.tile(size, 2) + np.tile(crop[:2], 2)
    middle = (boxes[:, :2] + boxes[:, 2:]) / 2
    slack = 0.05 * (bird[2:] - bird[:2])
    own = ((middle >= bird[:2] - slack) & (middle <= bird[2:] + slack)).all(1)
    angles = np.arctan2(orient[:, 1] * size[1], orient[:, 0] * size[0])

    body = np.nan
    overlap = metrics.pairwise_iou(boxes, bird[None])[:, 0]
    q = int((scores[:, BIRD] * (overlap > 0.6)).argmax())
    if scores[q, BIRD] * (overlap[q] > 0.6) >= 0.5:
        body = angles[q]
    labels, unsure = [], []
    head = None
    for c, most in ((HEAD, 1), (EYE, 2), (BEAK, 1)):
        low, high = thresholds[c]
        allowed = (
            own if head is None else own & (metrics.covered(boxes, head[None]) > 0.5)
        )
        kept = []
        for q in np.argsort(-scores[:, c]):
            if scores[q, c] < low or len(kept) == most:
                break
            if not allowed[q] or any(
                metrics.pairwise_iou(boxes[q][None], boxes[k][None])[0, 0] > 0.3
                for k in kept
            ):
                continue
            kept.append(q)
            if scores[q, c] >= high:
                labels.append((boxes[q], c, angles[q] if c == HEAD else np.nan))
                if c == HEAD:
                    grow = 0.15 * (boxes[q, 2:] - boxes[q, :2])
                    head = np.concatenate([boxes[q, :2] - grow, boxes[q, 2:] + grow])
            else:
                unsure.append((boxes[q], c))
        if (
            c == HEAD and head is None and kept
        ):  # an unsure head: nothing in it can be trusted either
            return body, labels, [(bird, k) for k in (HEAD, EYE, BEAK)]
    return body, labels, unsure


def label(args: argparse.Namespace) -> None:
    pack = Pack(args.data / "train.parquet")
    table = pack.table
    if args.limit:
        table = table.groupby("source").head(args.limit)
    teacher = Detector(str(args.teacher), SIDE)
    thresholds = part_thresholds(teacher, args.data)
    finder = Detector("coco-large", 560)

    todo = table.index[[bool((c == BIRD).any()) for c in table.classes]].to_numpy()
    new = {i: pack.labels(i) for i in todo}
    # Labels.known became regions covering the photo; drop those, since parts are known from now on.
    for i in todo:
        given = table.loc[i]
        new[i].ignore = np.asarray(given.ignore, np.float32).reshape(-1, 4)
        new[i].ignore_classes = np.asarray(given.ignore_classes, np.int64)
    counts = {
        "birds": 0,
        "too small": 0,
        "heads": 0,
        "eyes": 0,
        "beaks": 0,
        "unsure": 0,
        "unlabelled birds": 0,
    }

    def cut(chunk):
        work = []
        for i in chunk:
            pixels = decode(pack.jpeg(i))
            height, width = pixels.shape[:2]
            birds = new[i].boxes[new[i].classes == BIRD]
            boxes = [crop_box(b, width, height) for b in birds]
            human = table.source.at[i] == "cub"
            seen = [not human and (b[2:] - b[:2]).max() >= SMALLEST for b in birds]
            images = [
                pixels[y0:y1, x0:x1] if s else None
                for (x0, y0, x1, y1), s in zip(boxes, seen, strict=True)
            ]
            small = cv2.resize(pixels, (560, 560), interpolation=cv2.INTER_AREA)
            side = (SIDE, SIDE)
            images = [
                None if x is None else cv2.resize(x, side, interpolation=cv2.INTER_AREA)
                for x in images
            ]
            work.append((i, small, birds, boxes, images))
        return work

    chunks = [todo[k : k + 32] for k in range(0, len(todo), 32)]
    with ThreadPoolExecutor(args.workers) as pool:
        for n, (_, work) in enumerate(ahead(pool, cut, chunks)):
            whole = look(finder, [small for _, small, *_ in work])
            images = [x for *_, images in work for x in images if x is not None]
            answers = iter(
                [
                    a
                    for k in range(0, len(images), 64)
                    for a in look(teacher, images[k : k + 64])
                ]
            )
            for (i, _, birds, boxes, seen), (found, scores, _) in zip(
                work, whole, strict=True
            ):
                labels, human = new[i], table.source.at[i] == "cub"
                height, width = pack.shape(i)
                extra, regions = [], []
                body = labels.orient[labels.classes == BIRD].copy()
                for k, (bird, crop, image) in enumerate(
                    zip(birds, boxes, seen, strict=True)
                ):
                    counts["birds"] += 1
                    if human:
                        continue
                    if image is None:
                        counts["too small"] += 1
                        regions += [(bird, c) for c in (HEAD, EYE, BEAK)]
                        continue
                    body[k], parts, unsure = parts_of(
                        bird, crop, next(answers), thresholds
                    )
                    extra += parts
                    regions += unsure
                    counts["unsure"] += len(unsure) > 0
                labels.orient[labels.classes == BIRD] = body
                # Neighbours in a flock can claim one head twice.
                extra = [
                    e
                    for k, e in enumerate(extra)
                    if not any(
                        e[1] == o[1]
                        and metrics.pairwise_iou(e[0][None], o[0][None])[0, 0] > 0.5
                        for o in extra[:k]
                    )
                ]
                for c, name in ((HEAD, "heads"), (EYE, "eyes"), (BEAK, "beaks")):
                    counts[name] += sum(e[1] == c for e in extra)
                if table.source.at[i] not in (
                    "coco-bird",
                ):  # COCO's own boxes are complete
                    sure = scores[:, 0] >= args.unlabelled
                    seen_birds = found[sure] * [width, height, width, height]
                    known = np.concatenate([birds, labels.ignore])
                    missed = (
                        seen_birds[metrics.covered(seen_birds, known) < 0.5]
                        if len(seen_birds)
                        else []
                    )
                    regions += [(b, ANY) for b in missed]
                    counts["unlabelled birds"] += len(missed)
                new[i] = labels + Labels(
                    [e[0] for e in extra],
                    [e[1] for e in extra],
                    [e[2] for e in extra],
                    [r[0] for r in regions],
                    [r[1] for r in regions],
                )
            if n % 100 == 0:
                print(n * 32, "of", len(todo), counts, flush=True)
    out = table.copy()
    for name in ("boxes", "classes", "orient", "ignore", "ignore_classes"):
        # A column at a time: assigned to one cell, some arrays of one number turn into the number.
        found = {i: getattr(new[i], name).ravel() for i in todo}
        out[name] = pd.Series(out[name].to_dict() | found, dtype=object)
    out["known"] = 0b1111
    out.to_parquet(args.data / "train-parts.parquet")
    (args.data / "train-parts.json").write_text(
        json.dumps({"counts": counts, "thresholds": thresholds}, indent=1)
    )
    print(counts)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("step", choices=("crops", "label"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument(
        "--unlabelled",
        type=float,
        default=0.35,
        help="COCO score of a bird nobody labelled",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, help="photos per source, for a trial")
    args = parser.parse_args()
    {"crops": crops, "label": label}[args.step](args)


if __name__ == "__main__":
    main()
