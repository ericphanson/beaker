"""What the small detector learns from the present one while it trains: its scores for the same view, and its features.

The present detector sees each batch, after cropping and mosaics. Its boxes without a label become soft labels: their score
is the goal for the query that fits best. Photos in which people found no bird get none. Its feature map, which has a
stride of 16 pixels, is the goal for the map of the small detector with the same stride. Without the features, the present
detector only sees the photos that can get soft labels, which saves half of its time.
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from data import CLASSES
from torch import nn
from torchvision.ops import box_iou, nms

SIDE = 576
LEAST = 0.05


def corners(boxes: torch.Tensor) -> torch.Tensor:
    return torch.cat(
        [boxes[:, :2] - boxes[:, 2:] / 2, boxes[:, :2] + boxes[:, 2:] / 2], 1
    )


class Teacher:
    def __init__(self, path: Path, model, learn: list[str], crowd: int = 1000):
        from model import load, normalise

        self.learn, self.normalise, self.crowd = learn, normalise, crowd
        self.net = load(path).cuda().eval().requires_grad_(False)
        self.maps = []
        self.net.backbone.register_forward_hook(
            lambda _, __, out: self.maps.append(out[0][-1].tensors)
        )
        wide = model.net.decoder.hidden_dim
        self.bridge = nn.Conv2d(wide, 256, 1).cuda()

    def parameters(self):
        return self.bridge.parameters() if "features" in self.learn else []

    @torch.no_grad()
    def teach(self, photos: torch.Tensor, targets: dict) -> dict:
        """The targets with soft labels and features."""
        self.maps.clear()
        view = photos
        if view.shape[-1] != SIDE:
            view = F.interpolate(photos, SIDE, mode="bilinear", antialias=True)
        birds = targets["photo"][targets["labels"] == 0].bincount(minlength=len(photos))
        fit = ~targets["empty"].bool() & (birds <= self.crowd)
        rows = torch.arange(len(photos), device=photos.device)
        if "features" not in self.learn:
            rows = fit.nonzero()[:, 0]
            if not len(rows):
                return targets
            view = view[rows]
        with torch.autocast("cuda", torch.bfloat16):
            out = self.net(self.normalise(view * 255))
        targets = dict(targets)
        if "features" in self.learn:
            targets["features"] = self.maps[0].float()
        if "scores" in self.learn:
            scores = out["pred_logits"].float().sigmoid()[..., : len(CLASSES)]
            scores[..., 0] *= fit[rows][:, None]
            boxes = out["pred_boxes"].float()
            targets |= self.softened(targets, boxes, scores, rows, len(photos))
        return targets

    def softened(self, targets: dict, boxes, scores, rows, photos: int) -> dict:
        """`rows` are the photos that the present detector has seen."""
        row, query, kind = (scores >= LEAST).nonzero(as_tuple=True)
        found, score, photo = boxes[row, query], scores[row, query, kind], rows[row]
        labels, owner, truth = (targets[k] for k in ("labels", "photo", "boxes"))
        # Boxes of another photo or kind lie elsewhere, so one comparison serves for all.
        away = lambda photo, kind: (4.0 * photo + 1000.0 * kind)[:, None]  # noqa: E731
        mine = corners(found.double()) + away(photo, kind)
        if len(truth):
            known = corners(truth.double()) + away(owner, labels)
            free = (box_iou(mine, known).amax(1) < 0.5).nonzero()[:, 0]
        else:
            free = torch.arange(len(mine), device=mine.device)
        new = free[nms(mine[free], score[free].double(), 0.6)]
        # The labels of a photo stay together, because the matching needs that.
        places = torch.cat([owner, photo[new]])
        order = places.argsort(stable=True)
        moved = torch.empty_like(order)
        moved[order] = torch.arange(len(order), device=order.device)
        n = len(new)

        def both(name, more):
            return torch.cat([targets[name], more.to(targets[name].dtype)])[order]

        return {
            "boxes": both("boxes", found[new]),
            "labels": both("labels", kind[new]),
            "photo": both("photo", photo[new]),
            "trust": both("trust", score[new]),
            "orient": both("orient", score.new_zeros(n)),
            "has_orient": both("has_orient", score.new_zeros(n)),
            "pose": both("pose", score.new_full((n, 6), float("nan"))),
            "soft": order >= len(owner),
            "counts": places.bincount(minlength=photos).cpu().numpy(),
            "denoised": [moved[rows] for rows in targets["denoised"]],
        }

    def compared(self, maps: list[torch.Tensor]) -> dict:
        if "features" not in self.learn:
            return {}
        side = self.maps[0].shape[-1]
        own = F.interpolate(self.bridge(maps[1].float()), side, mode="bilinear")
        return {"pred_features": own}
