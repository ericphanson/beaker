"""RF-DETR with beaker's four classes, and a loss that respects what was not labelled."""

from pathlib import Path

import torch
import torch.nn.functional as F
from rfdetr import RFDETRLarge, RFDETRMedium, RFDETRNano, RFDETRSmall
from rfdetr.models.lwdetr import SetCriterion
from rfdetr.models.matcher import HungarianMatcher
from rfdetr.util import box_ops
from torch import nn

from data import ANY, CLASSES

SIZES = {
    "nano": RFDETRNano,
    "small": RFDETRSmall,
    "medium": RFDETRMedium,
    "large": RFDETRLarge,
}
COCO_BIRD = 16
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


def inside(boxes: torch.Tensor, regions: torch.Tensor) -> torch.Tensor:
    """The share of each box (cx, cy, w, h) that lies in each region (x0, y0, x1, y1)."""
    boxes = box_ops.box_cxcywh_to_xyxy(boxes)
    overlap = torch.minimum(boxes[:, None, 2:], regions[None, :, 2:])
    overlap = (
        (overlap - torch.maximum(boxes[:, None, :2], regions[None, :, :2]))
        .clamp(min=0)
        .prod(-1)
    )
    return overlap / (boxes[:, 2:] - boxes[:, :2]).prod(-1, keepdim=True).clamp(
        min=1e-9
    )


class Criterion(SetCriterion):
    """RF-DETR's loss, minus the penalty for finding something where the labels are silent."""

    def loss_labels(self, outputs, targets, indices, num_boxes, log=True):
        logits, boxes = outputs["pred_logits"].float(), outputs["pred_boxes"].float()
        batch, query = self._get_src_permutation_idx(indices)
        classes = torch.cat(
            [t["labels"][j] for t, (_, j) in zip(targets, indices, strict=True)]
        )
        truth = torch.cat(
            [t["boxes"][j] for t, (_, j) in zip(targets, indices, strict=True)]
        )

        taught = torch.ones_like(logits, dtype=torch.bool)
        for i, target in enumerate(targets):
            if len(target["ignore"]):
                covered = (
                    inside(boxes[i].detach(), target["ignore"]) > 0.5
                )  # query x region
                for c in range(logits.shape[-1]):
                    applies = (target["ignore_classes"] == c) | (
                        target["ignore_classes"] == ANY
                    )
                    taught[i, :, c] = ~(covered & applies).any(1)
        taught[batch, query, classes] = True

        # The IoU-aware loss of RF-DETR: a match is taught a mix of its own score and its overlap.
        probability = logits.sigmoid()
        positive, negative = torch.zeros_like(logits), probability**2
        if len(truth):
            predicted = box_ops.box_cxcywh_to_xyxy(boxes[batch, query].detach())
            overlap = paired_iou(predicted, box_ops.box_cxcywh_to_xyxy(truth))
            score = probability[
                batch, query, classes
            ] ** self.focal_alpha * overlap ** (1 - self.focal_alpha)
            score = score.clamp(min=0.01).detach()
            positive[batch, query, classes] = score
            negative[batch, query, classes] = 1 - score
        loss = negative * logits - F.logsigmoid(logits) * (positive + negative)
        return {"loss_ce": (loss * taught).sum() / num_boxes}

    def loss_boxes(self, outputs, targets, indices, num_boxes):
        batch, query = self._get_src_permutation_idx(indices)
        predicted = outputs["pred_boxes"].float()[batch, query]
        truth = torch.cat(
            [t["boxes"][j] for t, (_, j) in zip(targets, indices, strict=True)]
        )
        first, second = (
            box_ops.box_cxcywh_to_xyxy(predicted),
            box_ops.box_cxcywh_to_xyxy(truth),
        )
        size = torch.maximum(first[:, 2:], second[:, 2:]) - torch.minimum(
            first[:, :2], second[:, :2]
        )
        hull = size.clamp(min=0).prod(-1).clamp(min=1e-9)
        iou, union = paired_iou(first, second, with_union=True)
        return {
            "loss_bbox": F.l1_loss(predicted, truth, reduction="sum") / num_boxes,
            "loss_giou": (1 - iou + (hull - union) / hull).sum() / num_boxes,
        }


def paired_iou(first, second, with_union=False):
    size = torch.minimum(first[:, 2:], second[:, 2:]) - torch.maximum(
        first[:, :2], second[:, :2]
    )
    shared = size.clamp(min=0).prod(-1)
    areas = [(b[:, 2:] - b[:, :2]).clamp(min=0).prod(-1) for b in (first, second)]
    union = (areas[0] + areas[1] - shared).clamp(min=1e-9)
    return (shared / union, union) if with_union else shared / union


def criterion(model: nn.Module) -> Criterion:
    weights = {"loss_ce": 1.0, "loss_bbox": 5.0, "loss_giou": 2.0, "loss_orient": 1.0}
    layers = model.transformer.decoder.num_layers
    names = ["", *(f"_{i}" for i in range(layers - 1)), "_enc"]
    return Criterion(
        len(CLASSES),
        matcher=HungarianMatcher(cost_class=2, cost_bbox=5, cost_giou=2),
        weight_dict={
            name + suffix: weight
            for suffix in names
            for name, weight in weights.items()
        },
        focal_alpha=0.25,
        losses=["labels", "boxes", "orient"],
        group_detr=model.group_detr,
        ia_bce_loss=True,
    )
