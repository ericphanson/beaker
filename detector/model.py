"""RF-DETR with beaker's four classes, and a loss that respects what was not labelled."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from data import ANY, CLASSES
from rfdetr import RFDETRLarge, RFDETRMedium, RFDETRNano, RFDETRSmall
from scipy.optimize import linear_sum_assignment
from torch import nn

SIZES = {
    "nano": RFDETRNano,
    "small": RFDETRSmall,
    "medium": RFDETRMedium,
    "large": RFDETRLarge,
}
COCO_BIRD = 16
# loss_ce counts once.
WEIGHTS = {"loss_bbox": 5.0, "loss_giou": 2.0, "loss_orient": 1.0}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def coco_model(size: str) -> nn.Module:
    """The published COCO detector, downloaded on first use."""
    return SIZES[size]().model.model


def bird_model(size: str = "medium") -> nn.Module:
    """COCO weights with four new outputs. "Bird" starts as COCO's bird, so it works from step one."""
    model = coco_model(size)
    layers = [model.class_embed, *model.transformer.enc_out_class_embed]
    kept = [
        (layer.weight[COCO_BIRD].clone(), layer.bias[COCO_BIRD].clone())
        for layer in layers
    ]
    model.reinitialize_detection_head(len(CLASSES))
    with torch.no_grad():
        for layer, (weight, bias) in zip(
            [model.class_embed, *model.transformer.enc_out_class_embed],
            kept,
            strict=True,
        ):
            layer.weight[0], layer.bias[0] = weight, bias
    return model


def load(path: Path, size: str = "medium") -> nn.Module:
    """A checkpoint written by train.py."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = bird_model(checkpoint.get("size", size))
    model.load_state_dict(checkpoint["ema"])
    return model


def normalise(photos: torch.Tensor) -> torch.Tensor:
    mean, std = (
        torch.tensor(v, device=photos.device).view(1, 3, 1, 1) * 255
        for v in (MEAN, STD)
    )
    return (photos.float() - mean) / std


class Criterion(nn.Module):
    """RF-DETR's loss, minus the penalty for finding something where the labels are silent.

    Every decoder stage has a prediction for every photo, and every group of queries is matched to
    the labels on its own: hundreds of small problems per step. They are handled as one, because a
    GPU call or two for each takes longer than the network.
    """

    def __init__(self, groups: int):
        super().__init__()
        self.groups = groups
        self.threads = ThreadPoolExecutor(8)

    def forward(self, outputs: dict, targets: dict) -> tuple[torch.Tensor, dict]:
        """The loss to minimise, and its parts for the last stage of the decoder."""
        stages = [outputs, *outputs["aux_outputs"], outputs["enc_outputs"]]
        logits = torch.stack([s["pred_logits"] for s in stages]).float()
        boxes = torch.stack([s["pred_boxes"] for s in stages]).float()
        stage, query, label = self.match(logits.detach(), boxes.detach(), targets)
        photo, classes = targets["photo"][label], targets["labels"][label]
        count = max(1, len(targets["labels"]) * self.groups)

        found, truth = corners(boxes[stage, photo, query]), corners(targets["boxes"])
        iou, giou = overlaps(found, truth[label])

        # The IoU-aware loss of RF-DETR: a match is taught a mix of its own score and its overlap.
        probability = logits.sigmoid()
        own = probability[stage, photo, query, classes]
        score = (own**0.25 * iou**0.75).clamp(min=0.01).detach()
        at = (stage, photo, query, classes)
        positive = torch.zeros_like(logits).index_put(at, score)
        negative = (probability**2).index_put(at, 1 - score)
        taught = self.taught(boxes.detach(), targets).index_put(
            at, torch.ones_like(score)
        )
        ce = negative * logits - F.logsigmoid(logits) * (positive + negative)

        # The encoder's proposals have no direction.
        directions = torch.stack([s["pred_orient"] for s in stages[:-1]]).float()
        directed = targets["has_orient"][label] & (stage < len(directions))
        found_direction = directions[stage.clamp(max=len(directions) - 1), photo, query]
        angle = targets["orient"][label]
        cosine = (
            F.normalize(found_direction, dim=-1)
            * torch.stack([angle.cos(), angle.sin()], -1)
        ).sum(-1)

        distance = boxes[stage, photo, query] - targets["boxes"][label]
        pairs = {
            "loss_bbox": distance.abs().sum(-1),
            "loss_giou": 1 - giou,
            "loss_orient": (1 - cosine) * directed,
        }
        by_stage = (ce * taught).sum((1, 2, 3)) / count
        total = by_stage.sum() + sum(
            WEIGHTS[name] * values.sum() / count for name, values in pairs.items()
        )
        last = stage == 0
        parts = {name: (values * last).sum() / count for name, values in pairs.items()}
        return total, {"loss_ce": by_stage[0]} | parts

    def taught(self, boxes: torch.Tensor, targets: dict) -> torch.Tensor:
        """1 where a query (stage, photo, query, class) may be told that it is wrong, else 0."""
        regions, classes = targets["ignore"], targets["ignore_classes"]
        photo = targets["ignore_photo"]
        taught = torch.ones(*boxes.shape[:3], len(CLASSES), device=boxes.device)
        if len(regions):
            own = corners(boxes)[:, photo]  # stage, region, query, 4
            size = (own[..., 2:] - own[..., :2]).prod(-1).clamp(min=1e-9)
            covered = shared(own, regions[:, None]) / size > 0.5
            for c in range(len(CLASSES)):
                applies = (classes == c) | (classes == ANY)
                hits = torch.zeros(boxes.shape[:3], device=boxes.device)
                hits.index_add_(1, photo, (covered & applies[:, None]).float())
                taught[..., c] = hits == 0
        return taught

    @torch.no_grad()
    def match(self, logits, boxes, targets) -> tuple[torch.Tensor, ...]:
        """Which query answers for which label, one of each group for each label, as (stage, query,
        label)."""
        photo, classes = targets["photo"], targets["labels"]
        truth, truth_corners = targets["boxes"], corners(targets["boxes"])
        costs = []
        for stage_logits, stage_boxes in zip(logits, boxes, strict=True):
            p = stage_logits.transpose(1, 2)[photo, classes].sigmoid()  # label, query
            own = stage_boxes[photo]
            cost_class = (
                0.25 * (1 - p) ** 2 * -(p + 1e-8).log()
                - 0.75 * p**2 * -(1 - p + 1e-8).log()
            )
            giou = overlaps(corners(own), truth_corners[:, None])[1]
            distance = (own - truth[:, None]).abs().sum(-1)
            costs.append(5 * distance + 2 * cost_class - 2 * giou)
        costs = torch.stack(costs).unflatten(-1, (self.groups, -1)).cpu().numpy()
        size = costs.shape[-1]
        ends = np.cumsum(targets["counts"])
        problems = [
            (s, g, start, end)
            for start, end in zip(ends - targets["counts"], ends, strict=True)
            if end > start
            for s in range(costs.shape[0])
            for g in range(self.groups)
        ]

        def solve(some):
            answers = []
            for s, g, start, end in some:
                rows, columns = linear_sum_assignment(costs[s, start:end, g])
                answers.append(
                    np.stack([np.full(len(rows), s), columns + g * size, rows + start])
                )
            return answers

        # Those of one photo are equally hard, so deal them out one by one.
        shares = [problems[k::8] for k in range(8)]
        answers = [a for share in self.threads.map(solve, shares) for a in share]
        answers = np.concatenate([np.zeros((3, 0), int), *answers], 1)
        return tuple(torch.from_numpy(answers).to(logits.device, non_blocking=True))


def corners(boxes: torch.Tensor) -> torch.Tensor:
    """(cx, cy, w, h) to (x0, y0, x1, y1)."""
    middle, half = boxes[..., :2], boxes[..., 2:] / 2
    return torch.cat([middle - half, middle + half], -1)


def shared(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    low = torch.maximum(first[..., :2], second[..., :2])
    high = torch.minimum(first[..., 2:], second[..., 2:])
    return (high - low).clamp(min=0).prod(-1)


def overlaps(first: torch.Tensor, second: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """IoU and generalised IoU of boxes given by their corners."""
    both = shared(first, second)
    areas = [(b[..., 2:] - b[..., :2]).clamp(min=0).prod(-1) for b in (first, second)]
    union = (areas[0] + areas[1] - both).clamp(min=1e-9)
    low = torch.minimum(first[..., :2], second[..., :2])
    high = torch.maximum(first[..., 2:], second[..., 2:])
    hull = (high - low).clamp(min=0).prod(-1).clamp(min=1e-9)
    iou = both / union
    return iou, iou - (hull - union) / hull
