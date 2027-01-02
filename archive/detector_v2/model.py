"""RF-DETR with beaker's four classes, and a loss that ignores objects whose labels are missing."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
sys.path.append(str(Path(__file__).resolve().parents[2] / "models/detector/training"))  # data.py and metrics.py
from data import ANY, CLASSES, MEAN, STD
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


def coco_model(size: str) -> nn.Module:
    """The published detector trained on COCO, which is downloaded on first use."""
    return SIZES[size]().model.model


def bird_model(size: str = "medium") -> nn.Module:
    """The model trained on COCO, with a new output layer for our four classes. The weights for "bird" are copied from
    COCO's bird class, so the model can detect birds before the training starts."""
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
    """Loads a checkpoint from train.py."""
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
    """The loss of RF-DETR, but without a penalty for detections in regions where labels may be missing.

    The predictions have to be matched to the labels separately for each photo, decoder stage and group of queries,
    which are hundreds of small matching problems per step. We solve them in one batch, because separate GPU calls
    would take longer than the network itself.
    """

    def __init__(self, groups: int):
        super().__init__()
        self.groups = groups
        self.threads = ThreadPoolExecutor(8)

    def forward(self, outputs: dict, targets: dict) -> tuple[torch.Tensor, dict]:
        """The total loss, and its components for the last stage of the decoder."""
        stages = [outputs, *outputs["aux_outputs"], outputs["enc_outputs"]]
        logits = torch.stack([s["pred_logits"] for s in stages]).float()
        boxes = torch.stack([s["pred_boxes"] for s in stages]).float()
        stage, query, label = self.match(logits.detach(), boxes.detach(), targets)
        photo, classes = targets["photo"][label], targets["labels"][label]
        count = max(1, len(targets["labels"]) * self.groups)

        found, truth = corners(boxes[stage, photo, query]), corners(targets["boxes"])
        iou, giou = overlaps(found, truth[label])

        # The IoU-aware loss of RF-DETR: the target of a match is a mix of its current score and its IoU.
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

        # The proposals of the encoder don't have an orientation.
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
        """A mask with the shape (stage, photo, query, class): 0 for queries in an ignored region of that class, otherwise 1."""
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
        """The matches between queries and labels as (stage, query, label), with one query of each group per label."""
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

        # Problems from the same photo take about the same time, so distribute them evenly across the threads.
        shares = [problems[k::8] for k in range(8)]
        answers = [a for share in self.threads.map(solve, shares) for a in share]
        answers = np.concatenate([np.zeros((3, 0), int), *answers], 1)
        return tuple(torch.from_numpy(answers).to(logits.device, non_blocking=True))


def corners(boxes: torch.Tensor) -> torch.Tensor:
    """Converts (cx, cy, w, h) to (x0, y0, x1, y1)."""
    middle, half = boxes[..., :2], boxes[..., 2:] / 2
    return torch.cat([middle - half, middle + half], -1)


def shared(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    low = torch.maximum(first[..., :2], second[..., :2])
    high = torch.minimum(first[..., 2:], second[..., 2:])
    return (high - low).clamp(min=0).prod(-1)


def overlaps(first: torch.Tensor, second: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """IoU and generalized IoU of boxes in the format (x0, y0, x1, y1)."""
    both = shared(first, second)
    areas = [(b[..., 2:] - b[..., :2]).clamp(min=0).prod(-1) for b in (first, second)]
    union = (areas[0] + areas[1] - both).clamp(min=1e-9)
    low = torch.minimum(first[..., :2], second[..., :2])
    high = torch.maximum(first[..., 2:], second[..., 2:])
    hull = (high - low).clamp(min=0).prod(-1).clamp(min=1e-9)
    iou = both / union
    return iou, iou - (hull - union) / hull
