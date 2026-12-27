"""Metrics for detectors, computed from predicted and labeled boxes. This module doesn't depend on any model code."""

import numpy as np
from data import BEAK, BIRD, EYE, HEAD


def pairwise_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    size = np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(
        a[:, None, :2], b[None, :, :2]
    )
    shared = np.clip(size, 0, None).prod(-1)
    areas = [(x[:, 2:] - x[:, :2]).prod(-1) for x in (a, b)]
    return shared / np.maximum(areas[0][:, None] + areas[1][None] - shared, 1e-9)


def covered(a: np.ndarray, regions: np.ndarray) -> np.ndarray:
    """For each box, the largest fraction of it that is inside a single region."""
    if not len(regions) or not len(a):
        return np.zeros(len(a))
    size = np.minimum(a[:, None, 2:], regions[None, :, 2:]) - np.maximum(
        a[:, None, :2], regions[None, :, :2]
    )
    return (
        np.clip(size, 0, None).prod(-1)
        / np.maximum((a[:, 2:] - a[:, :2]).prod(-1), 1e-9)[:, None]
    ).max(1)


def match(
    boxes, scores, truth, ignore, threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    """For each box, sorted by score: 1 if it is correct, 0 if it is wrong, or -1 if it is ignored. Also the index of the
    label it matches, or -1."""
    order = np.argsort(-scores, kind="stable")
    verdict, found = np.zeros(len(boxes), int), np.full(len(boxes), -1)
    iou = (
        pairwise_iou(boxes, truth)
        if len(truth) and len(boxes)
        else np.zeros((len(boxes), len(truth)))
    )
    free = np.ones(len(truth), bool)
    skip = covered(boxes, ignore) > 0.5
    for i in order:
        if len(truth):
            candidates = np.where(free, iou[i], -1)
            j = int(candidates.argmax())
            if candidates[j] >= threshold:
                free[j], verdict[i], found[i] = False, 1, j
                continue
        verdict[i] = -1 if skip[i] else 0
    return verdict, found


def average_precision(scores: np.ndarray, verdicts: np.ndarray, truths: int) -> float:
    """Average precision: the area under the precision-recall curve at all points, with monotonic precision."""
    keep = verdicts >= 0
    order = np.argsort(-scores[keep], kind="stable")
    right = verdicts[keep][order] == 1
    if not truths or not len(right):
        return float("nan") if not truths else 0.0
    recall = np.cumsum(right) / truths
    precision = np.cumsum(right) / np.arange(1, len(right) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(np.concatenate([[0], recall])) * precision))


def bird_report(photos: list[dict], threshold: float) -> dict:
    """`photos` are dicts with the predictions (boxes, classes, scores), the `labels`, and the width and height."""
    ious = np.arange(0.5, 1.0, 0.05)
    scores, verdicts = [], [[] for _ in ious]
    truths, counts, share, found50 = 0, [], [], []
    false_boxes = 0
    for photo in photos:
        labels, mine = photo["labels"], photo["classes"] == BIRD
        truth = labels.boxes[labels.classes == BIRD]
        ignore = labels.ignore[np.isin(labels.ignore_classes, (BIRD, -1))]
        boxes, score = photo["boxes"][mine], photo["scores"][mine]
        scores.append(score)
        for k, iou in enumerate(ious):
            verdict, found = match(boxes, score, truth, ignore, iou)
            verdicts[k].append(verdict)
            if k == 0:
                best = np.zeros(len(truth))
                hit = found >= 0
                best[found[hit]] = score[hit]
                found50.append(best)
                false_boxes += int(((verdict == 0) & (score >= threshold)).sum())
        truths += len(truth)
        size = truth[:, 2:] - truth[:, :2]
        share.append(np.sqrt(size.prod(1) / (photo["width"] * photo["height"])))
        counts.append(np.full(len(truth), len(truth)))
    scores = np.concatenate(scores) if scores else np.zeros(0)
    curves = [average_precision(scores, np.concatenate(v), truths) for v in verdicts]
    best, share, counts = (np.concatenate(x) for x in (found50, share, counts))
    hit = best >= threshold
    report = {
        "photos": len(photos),
        "birds": truths,
        "AP50": curves[0],
        "AP": float(np.mean(curves)),
        "recall": float(hit.mean()) if truths else float("nan"),
        "false_boxes_per_photo": false_boxes / max(len(photos), 1),
        "precision": float(hit.sum() / max(hit.sum() + false_boxes, 1)),
    }
    # Size of the bird as a fraction of the size of the photo. Birds below 5% are tiny.
    for name, low, high in (
        ("under 5%", 0, 0.05),
        ("5-10%", 0.05, 0.1),
        ("10-20%", 0.1, 0.2),
        ("20-40%", 0.2, 0.4),
        ("over 40%", 0.4, 9),
    ):
        band = (share >= low) & (share < high)
        if band.sum() >= 20:
            report[f"recall, bird {name} of the side"] = float(hit[band].mean())
    for name, low, high in (
        ("1", 1, 2),
        ("2-4", 2, 5),
        ("5-10", 5, 11),
        ("over 10", 11, 10**9),
    ):
        band = (counts >= low) & (counts < high)
        if band.sum() >= 20:
            report[f"recall, {name} birds in the photo"] = float(hit[band].mean())
    return report


def empty_report(photos: list[dict], threshold: float) -> dict:
    """False positives in photos without birds."""
    top = np.array(
        [max(p["scores"][p["classes"] == BIRD], default=0.0) for p in photos]
    )
    return {"photos": len(photos), "with a bird box": float((top >= threshold).mean())}


def parts_report(photos: list[dict], thresholds: list[float]) -> dict:
    """Metrics for heads, eyes, beaks and orientations, on photos with a single bird (CUB)."""
    report = {}
    for c, name in ((HEAD, "head"), (EYE, "eye"), (BEAK, "beak")):
        scores, verdicts, truths, distance, present, top = [], [], 0, [], [], []
        for p in photos:
            labels, mine = p["labels"], p["classes"] == c
            truth, boxes, score = (
                labels.boxes[labels.classes == c],
                p["boxes"][mine],
                p["scores"][mine],
            )
            verdict, _ = match(boxes, score, truth, labels.ignore[:0], 0.5)
            scores.append(score)
            verdicts.append(verdict)
            truths += len(truth)
            present.append(len(truth) > 0)
            top.append(score.max(initial=0.0))
            head = labels.boxes[labels.classes == HEAD]
            if len(truth) and len(head):
                # Distance from the best box to the nearest labeled part, in head sizes. Infinite if there is no box.
                error = np.inf
                if len(score) and score.max() >= thresholds[c]:
                    middle = boxes[score.argmax()].reshape(2, 2).mean(0)
                    near = np.linalg.norm(
                        truth.reshape(-1, 2, 2).mean(1) - middle, axis=1
                    ).min()
                    error = near / np.sqrt((head[0, 2:] - head[0, :2]).prod())
                distance.append(error)
        distance, present, top = np.array(distance), np.array(present), np.array(top)
        report[f"{name} AP50"] = average_precision(
            np.concatenate(scores), np.concatenate(verdicts), truths
        )
        report[f"{name} within 0.1 head"] = float((distance < 0.1).mean())
        report[f"{name} within 0.2 head"] = float((distance < 0.2).mean())
        if 20 <= (~present).sum():
            report[f"{name} visible or not, AUC"] = auc(top[present], top[~present])
    for c, name in ((BIRD, "body"), (HEAD, "head")):
        errors = []
        for p in photos:
            labels, mine = p["labels"], p["classes"] == c
            truth = np.flatnonzero((labels.classes == c) & np.isfinite(labels.orient))
            if len(truth) and mine.any():
                i = np.flatnonzero(mine)[p["scores"][mine].argmax()]
                difference = p["angles"][i] - labels.orient[truth[0]]
                errors.append(
                    abs(np.degrees(np.arctan2(np.sin(difference), np.cos(difference))))
                )
        report[f"{name} direction, median error in degrees"] = float(np.median(errors))
        report[f"{name} direction within 30 degrees"] = float(
            (np.array(errors) < 30).mean()
        )
    return report


def auc(positive: np.ndarray, negative: np.ndarray) -> float:
    ranks = np.concatenate([positive, negative]).argsort().argsort().astype(float)
    values = np.concatenate([positive, negative])
    for value in np.unique(values):  # tied values get their mean rank
        same = values == value
        if same.sum() > 1:
            ranks[same] = ranks[same].mean()
    n = len(positive)
    return float((ranks[:n].sum() - n * (n - 1) / 2) / (n * len(negative)))


def best_threshold(photos: list[dict], wanted: int = BIRD) -> float:
    """The score threshold with the best F1 for a class. Only use this on the validation set, never on the test set."""
    grid = np.arange(0.1, 0.8, 0.02)
    scores, verdicts, truths = [], [], 0
    for photo in photos:
        labels, mine = photo["labels"], photo["classes"] == wanted
        truth = labels.boxes[labels.classes == wanted]
        ignore = labels.ignore[np.isin(labels.ignore_classes, (wanted, -1))]
        verdict, _ = match(
            photo["boxes"][mine], photo["scores"][mine], truth, ignore, 0.5
        )
        scores.append(photo["scores"][mine])
        verdicts.append(verdict)
        truths += len(truth)
    scores, verdicts = np.concatenate(scores), np.concatenate(verdicts)
    right = np.array([((verdicts == 1) & (scores >= t)).sum() for t in grid])
    wrong = np.array([((verdicts == 0) & (scores >= t)).sum() for t in grid])
    return float(grid[(2 * right / (truths + right + wrong)).argmax()])
