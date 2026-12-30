"""D-FINE with beaker's outputs, and its loss with regions to ignore and the teachers' scores.

The network, its fine-grained loss for box edges and its denoising queries come from https://github.com/Peterande/D-FINE
(Apache 2.0), which `build` imports from a clone. New are directions, poses and habitats, and a loss that solves all
matching problems of a batch together.
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import ANY
from kinds import COCO, KINDS

POSES, HABITATS = 6, 10
# Weights of the loss as in D-FINE, then ours.
WEIGHTS = {
    "vfl": 1.0,
    "bbox": 5.0,
    "giou": 2.0,
    "fgl": 0.15,
    "ddf": 1.5,
    "direction": 0.5,
    "pose": 0.2,
    "habitat": 0.2,
    "features": 4.0,
}
DENOISED = 60  # labels per photo that get denoising queries


def build(clone: Path, size: str = "s", side: int | None = None) -> "Small":
    """The network without weights. `side` fixes the input size, which the export needs."""
    sys.path.insert(0, str(clone))
    from src.core import YAMLConfig

    config = (
        clone
        / "configs"
        / "dfine"
        / "objects365"
        / f"dfine_hgnetv2_{size}_obj2coco.yml"
    )
    settings = {"num_classes": len(KINDS), "eval_spatial_size": side and [side, side]}
    cfg = YAMLConfig(str(config), **settings)
    cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    return Small(cfg.model)


def published(clone: Path, size: str = "s") -> "Small":
    """The network with the weights from Objects365 and COCO. Heads, eyes and beaks start from COCO's birds, too."""
    model = build(clone, size)
    state = torch.load(
        clone / f"dfine_{size}_obj2coco.pth", map_location="cpu", weights_only=False
    )
    state, own = (
        state["ema"]["module"] if "ema" in state else state["model"],
        model.net.state_dict(),
    )
    for name, value in state.items():
        if "score_head" in name or name == "decoder.denoising_class_embed.weight":
            rows = [value[COCO[kind]].mean(0) for kind in KINDS]
            state[name] = torch.stack(rows + [*value[80:]])
    missing = model.net.load_state_dict(
        {k: v for k, v in state.items() if k in own}, strict=False
    )
    print("without published weights:", missing.missing_keys)
    return model


def load(model: "Small", state: dict) -> None:
    """Weights of a checkpoint. If it knows fewer kinds, the others keep the weights that they have."""
    own = model.state_dict()
    for name, value in state.items():
        if value.shape != own[name].shape:
            padding = "denoising" in name  # its last row stands for no object
            kinds = len(value) - padding
            full = own[name].clone()
            full[:kinds] = value[:kinds]
            if padding:
                full[-1] = value[-1]
            state[name] = full
    model.load_state_dict(state)


class Small(nn.Module):
    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net
        decoder = net.decoder
        width, layers = decoder.hidden_dim, len(decoder.dec_score_head)
        self.direction = nn.ModuleList(nn.Linear(width, 2) for _ in range(layers))
        self.pose = nn.Linear(width, POSES)
        self.habitat = nn.Linear(2 * width, HABITATS)
        self.hooked(self)

    @staticmethod
    def hooked(model: "Small") -> "Small":
        """Lets the network keep the queries of each layer and the encoder's maps. A copy of a model needs this again,
        because its hooks still write to the original."""
        model.queries, model.maps = [], []
        for head in model.net.decoder.dec_score_head:
            head._forward_pre_hooks.clear()
            head.register_forward_pre_hook(
                lambda _, given: model.queries.append(given[0])
            )
        model.net.encoder._forward_hooks.clear()
        model.net.encoder.register_forward_hook(
            lambda _, __, maps: model.maps.append(maps)
        )
        return model

    def forward(self, photo: torch.Tensor, targets: list[dict] | None = None) -> dict:
        """`photo` has values from 0 to 1. Without `targets`, only the last layer answers."""
        self.queries.clear()
        self.maps.clear()
        out = self.net(photo, targets)
        # The first layer's queries come twice, because it has a second head for D-FINE's first boxes. The exported
        # network only has the last head.
        queries, ours = self.queries[1:] or self.queries, self.net.decoder.num_queries
        maps = self.maps[0]
        out["pred_pose"] = self.pose(queries[-1][:, -ours:])
        out["pred_habitat"] = self.habitat(
            torch.cat([m.mean((2, 3)) for m in (maps[0], maps[-1])], 1)
        )
        turned = [
            head(q[:, -ours:])
            for head, q in zip(self.direction[-len(queries) :], queries, strict=True)
        ]
        out["pred_direction"] = turned[-1]
        for other, direction in zip(out.get("aux_outputs", []), turned, strict=False):
            other["pred_direction"] = direction
        return out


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


class Criterion:
    """D-FINE's loss for a batch, with three changes: queries in a region where labels may be missing aren't penalized,
    a label's score target is at most the teacher's own score, and directions, poses and habitats are learned as well."""

    def __init__(self, reg_max: int = 32, matchability: bool = False):
        self.reg_max, self.threads = reg_max, ThreadPoolExecutor(8)
        self.matchability = matchability  # DEIM's loss for the scores
        from src.zoo.dfine.dfine_utils import bbox2distance

        self.distances = bbox2distance

    def __call__(self, out: dict, targets: dict) -> tuple[torch.Tensor, dict]:
        """`targets` has one row for each label of the batch, with the photo it belongs to (see train.py)."""
        layers = [
            out,
            *out["aux_outputs"],
        ]  # these also have corners: the last layer first, then the others in order
        stages = [*layers, out["pre_outputs"], *out["enc_aux_outputs"]]
        logits = torch.stack([s["pred_logits"] for s in stages]).float()
        boxes = torch.stack([s["pred_boxes"] for s in stages]).float()
        labels, truth = targets["labels"], targets["boxes"]
        # Labels that only a teacher gave have its score as goal, and count by it.
        soft = targets.get("soft", torch.zeros_like(labels, dtype=torch.bool))
        counts = torch.where(soft, targets["trust"], 1.0)
        count = max(1, int((~soft).sum()))
        stage, query, label = self.match(logits.detach(), boxes.detach(), targets)
        total = {}

        # Scores: each stage with its own matches.
        photo = targets["photo"][label]
        iou = overlaps(corners(boxes[stage, photo, query]), corners(truth[label]))[0]
        score = torch.minimum(iou, targets["trust"][label]).clamp(min=0).detach()
        taught = self.taught(boxes.detach(), targets)
        total["vfl"] = (
            self.scores(
                logits, (stage, photo, query, labels[label]), score, taught, soft[label]
            )
            / count
        )

        # Boxes: every query learns the label that most stages matched it with.
        photo, query_all, label_all = self.united(photo, query, label, boxes.shape[2])
        goal, each = truth[label_all], counts[label_all]
        united = max(1.0, float(each.sum()))
        found = boxes[:, photo, query_all]
        total["bbox"] = ((found - goal).abs() * each[:, None]).sum() / united
        overlap, giou = overlaps(corners(found), corners(goal))
        total["giou"] = ((1 - giou) * each).sum() / united
        fine = [s["pred_corners"][photo, query_all].float() for s in layers]
        start = out["ref_points"][photo, query_all].float()
        total["fgl"] = (
            self.edges(fine, start, goal, overlap.detach() * each, out) / united
        )
        total["ddf"] = self.imitate(layers, (photo, query_all), overlap.detach())

        # Directions and poses: with the matches of their own layer.
        turned = torch.stack([s["pred_direction"] for s in layers]).float()
        keep = (stage < len(layers)) & targets["has_orient"][label]
        s, q, l = stage[keep], query[keep], label[keep]  # noqa: E741
        angle = targets["orient"][l]
        cosine = F.normalize(turned[s, targets["photo"][l], q], dim=-1)
        cosine = (cosine * torch.stack([angle.cos(), angle.sin()], -1)).sum(-1)
        total["direction"] = (1 - cosine).sum() / max(
            1, int(targets["has_orient"].sum())
        )
        pose = targets["pose"][label]
        keep = (stage == 0) & pose.isfinite().all(-1)
        said = out["pred_pose"][targets["photo"][label[keep]], query[keep]].float()
        total["pose"] = -(pose[keep] * said.log_softmax(-1)).sum() / max(
            1, int(keep.sum())
        )
        if "pred_features" in out:  # as in the teacher, up to their length
            alike = F.cosine_similarity(
                out["pred_features"].float(), targets["features"].float(), dim=1
            )
            total["features"] = (1 - alike).mean()
        keep = targets["habitat"].isfinite().all(-1)
        said = out["pred_habitat"][keep].float().log_softmax(-1)
        total["habitat"] = -(targets["habitat"][keep] * said).sum() / max(
            1, int(keep.sum())
        )

        if out.get("dn_meta") and out["dn_meta"]["dn_num_group"]:
            for name, value in self.denoising(out, targets).items():
                total[name] = total[name] + value
        loss = sum(WEIGHTS[name] * value for name, value in total.items())
        return loss, {name: value.detach() for name, value in total.items()}

    def scores(self, logits, at, score, taught=None, soft=None) -> torch.Tensor:
        """The varifocal loss: a match shall have its IoU as score, and everything else 0. For a match with a soft label,
        the weight is the squared error, as for everything that has no match."""
        if self.matchability:
            score = score**1.5
        goal = torch.zeros_like(logits).index_put(at, score)
        hit = torch.zeros_like(logits).index_put(at, torch.ones_like(score))
        said = logits.detach().sigmoid()
        if self.matchability:
            weight = said**1.5 * (1 - hit) + hit
        else:
            weight = 0.75 * said**2 * (1 - hit) + goal
        if soft is not None and soft.any():
            unsure = torch.zeros_like(logits).index_put(at, soft.to(logits.dtype))
            weight = torch.where(unsure > 0, 0.75 * (said - goal) ** 2, weight)
        if taught is not None:
            weight = weight * torch.maximum(taught, hit)
        return F.binary_cross_entropy_with_logits(logits, goal, weight, reduction="sum")

    def edges(self, fine, start, goal, overlap, out) -> torch.Tensor:
        """The fine-grained localization loss: a distribution over the place of each edge."""
        if not len(goal):
            return sum(f.sum() for f in fine) * 0
        target, right, left = self.distances(
            start.detach(), corners(goal), self.reg_max, out["reg_scale"], out["up"]
        )
        low = target.long()
        loss = 0
        for k, each in enumerate(fine):
            each = each.reshape(-1, self.reg_max + 1)
            ce = F.cross_entropy(each, low, reduction="none") * left.reshape(-1)
            ce = ce + F.cross_entropy(each, low + 1, reduction="none") * right.reshape(
                -1
            )
            loss = loss + (ce * overlap[k].repeat_interleave(4)).sum()
        return loss

    def imitate(
        self, layers, at, overlap, balance=None, heat: float = 5.0
    ) -> torch.Tensor:
        """The earlier layers learn the last one's distributions, for matched and other queries alike."""
        last = layers[0] if balance is None else layers[-1]
        teacher = last["pred_corners"].detach().float().unflatten(-1, (4, -1)) / heat
        goal, sure = (
            teacher.log_softmax(-1),
            last["pred_logits"].detach().float().sigmoid().amax(-1),
        )
        matched = torch.zeros_like(sure, dtype=torch.bool).index_put(
            at, torch.ones_like(at[0], dtype=torch.bool)
        )
        if balance is None:
            scale = 8 / len(sure)
            balance = [
                (matched.sum() * scale) ** 0.5,
                ((~matched).sum() * scale) ** 0.5,
            ]
        self.balance = balance
        loss = 0
        others = (
            list(enumerate(layers))[1:]
            if last is layers[0]
            else list(enumerate(layers))[:-1]
        )
        for k, layer in others:
            weight = sure.index_put(at, overlap[k].to(sure.dtype))
            own = (
                layer["pred_corners"].float().unflatten(-1, (4, -1)) / heat
            ).log_softmax(-1)
            distance = (goal.exp() * (goal - own)).sum(-1).mean(-1) * weight * heat**2
            means = [
                (distance * m).sum() / m.sum().clamp(min=1) for m in (matched, ~matched)
            ]
            loss = loss + (means[0] * balance[0] + means[1] * balance[1]) / (
                balance[0] + balance[1]
            )
        return loss

    def denoising(self, out: dict, targets: dict) -> dict:
        """The same losses for queries that start from labels with noise, whose matches are known."""
        meta, chosen = out["dn_meta"], targets["denoised"]
        groups = meta["dn_num_group"]
        query = (
            torch.cat(meta["dn_positive_idx"]) if len(meta["dn_positive_idx"]) else None
        )
        label = torch.cat([rows.repeat(groups) for rows in chosen])
        photo, goal = targets["photo"][label], targets["boxes"][label]
        layers = out["dn_outputs"]
        stages = [*layers, out["dn_pre_outputs"]]
        logits = torch.stack([s["pred_logits"] for s in stages]).float()
        boxes = torch.stack([s["pred_boxes"] for s in stages]).float()
        count = max(1, len(label))
        found = boxes[:, photo, query]
        overlap, giou = overlaps(corners(found), corners(goal))
        overlap = overlap.detach()
        stage = torch.arange(len(stages), device=label.device)[:, None].expand(
            -1, len(label)
        )
        at = (
            stage,
            photo.expand_as(stage),
            query.expand_as(stage),
            targets["labels"][label].expand_as(stage),
        )
        # A query far from its label may be on another bird, which isn't an error in an ignored region.
        taught = self.taught(boxes.detach(), targets)
        start = layers[0]["ref_points"][photo, query].float()
        fine = [s["pred_corners"][photo, query].float() for s in layers]
        return {
            "vfl": self.scores(
                logits, at, torch.minimum(overlap, targets["trust"][label]), taught
            )
            / count,
            "bbox": (found - goal).abs().sum() / count,
            "giou": (1 - giou).sum() / count,
            "fgl": self.edges(fine, start, goal, overlap, out) / count,
            "ddf": self.imitate(layers, (photo, query), overlap, self.balance),
        }

    def taught(self, boxes: torch.Tensor, targets: dict) -> torch.Tensor:
        """A mask with the shape (stage, photo, query, class): 0 for queries in an ignored region of that class."""
        regions, classes, photo = (
            targets["ignore"],
            targets["ignore_classes"],
            targets["ignore_photo"],
        )
        taught = torch.ones(*boxes.shape[:3], len(KINDS), device=boxes.device)
        if len(regions):
            own = corners(boxes)[:, photo]  # stage, region, query, 4
            size = (own[..., 2:] - own[..., :2]).prod(-1).clamp(min=1e-9)
            covered = shared(own, regions[:, None]) / size > 0.5
            for c in range(len(KINDS)):
                applies = (classes == c) | (classes == ANY)
                hits = torch.zeros(boxes.shape[:3], device=boxes.device)
                hits.index_add_(1, photo, (covered & applies[:, None]).float())
                taught[..., c] = hits == 0
        return taught

    @torch.no_grad()
    def united(self, photo, query, label, queries: int) -> tuple[torch.Tensor, ...]:
        """One label for every query that any stage matched: the one that most stages chose."""
        place = (photo * queries + query).cpu().numpy()
        label = label.cpu().numpy()
        pairs, counts = np.unique(
            np.stack([place, label], 1), axis=0, return_counts=True
        )
        pairs = pairs[np.lexsort((-counts, pairs[:, 0]))]
        first = (
            np.r_[True, pairs[1:, 0] != pairs[:-1, 0]]
            if len(pairs)
            else np.zeros(0, bool)
        )
        place, label = torch.from_numpy(pairs[first]).to(photo.device).T
        return place // queries, place % queries, label

    @torch.no_grad()
    def match(self, logits, boxes, targets) -> tuple[torch.Tensor, ...]:
        """The best pairs of queries and labels as (stage, query, label), separately for each stage and photo."""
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
            costs.append(
                5 * (own - truth[:, None]).abs().sum(-1) + 2 * cost_class - 2 * giou
            )
        costs = torch.nan_to_num(torch.stack(costs), nan=1.0).cpu().numpy()
        ends = np.cumsum(targets["counts"])
        starts = ends - targets["counts"]
        problems = [
            (s, a, b)
            for a, b in zip(starts, ends, strict=True)
            if b > a
            for s in range(len(costs))
        ]

        def solve(some):
            answers = []
            for s, a, b in some:
                rows, columns = linear_sum_assignment(costs[s, a:b])
                answers.append(np.stack([np.full(len(rows), s), columns, rows + a]))
            return answers

        shares = [problems[k::8] for k in range(8)]
        answers = [a for share in self.threads.map(solve, shares) for a in share]
        answers = np.concatenate([np.zeros((3, 0), int), *answers], 1)
        return tuple(torch.from_numpy(answers).to(logits.device))
