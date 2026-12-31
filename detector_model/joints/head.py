"""The head for the joints: a few small convolutions over the detector's maps inside the box of a bird, and its loss."""

import torch
import torch.nn.functional as F
from labels import KIND, LEGS, NAMES, WINGS
from torch import nn

JOINTS = len(NAMES)


class Head(nn.Module):
    """For each joint a map of its place over the box, and whether it can be seen."""

    def __init__(
        self,
        channels: int = 144,
        width: int = 64,
        dilations: tuple[int, ...] = (1, 2, 4, 1),
        dropout: float = 0.1,
        heat: float = 1.0,
        judge: bool = False,
    ):
        super().__init__()
        self.first = nn.Conv2d(channels + 2, width, 1)
        self.query = nn.Linear(256 + 4, width)
        self.near = nn.ModuleList(
            nn.Conv2d(width, width, 3, padding=d, dilation=d, groups=width)
            for d in dilations
        )
        self.norms = nn.ModuleList(nn.BatchNorm2d(width) for _ in dilations)
        self.wide = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in dilations)
        self.back = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in dilations)
        self.place = nn.Conv2d(width, JOINTS, 1)
        self.seen = nn.Linear(width, JOINTS)
        self.seen_from_query = nn.Linear(width, JOINTS)
        # Another way to decide what can be seen, which compares the place with the whole bird.
        self.judge = nn.Linear(2 * width + 1, width) if judge else None
        self.verdict = nn.Linear(width, JOINTS) if judge else None
        self.dropout, self.heat = dropout, heat

    def forward(self, cells, query, box) -> tuple[torch.Tensor, torch.Tensor]:
        """`cells` is (birds, channels, rows, columns), `query` (birds, 256), and `box` (birds, 4), as fractions of the
        input. Returns the logarithms of the maps, and the logits of being visible."""
        rows, columns = cells.shape[2:]
        y = (
            torch.linspace(-1, 1, rows, device=cells.device)
            .view(1, 1, -1, 1)
            .expand(len(cells), 1, -1, columns)
        )
        x = (
            torch.linspace(-1, 1, columns, device=cells.device)
            .view(1, 1, 1, -1)
            .expand(len(cells), 1, rows, -1)
        )
        cells = F.dropout2d(cells, self.dropout, self.training)
        query = F.dropout(query, self.dropout, self.training)
        whole = self.query(torch.cat([query, box], 1))
        z = F.relu(self.first(torch.cat([cells, x, y], 1)) + whole[:, :, None, None])
        for near, norm, wide, back in zip(self.near, self.norms, self.wide, self.back):
            z = z + back(F.relu(wide(norm(near(z)))))
        place = self.place(z).flatten(2)
        # What is seen at the place of the joint tells whether it is there.
        chance = (place * self.heat).softmax(-1)
        at = chance @ z.flatten(2).transpose(1, 2)
        seen = (at * self.seen.weight).sum(-1) + self.seen.bias
        seen = seen + self.seen_from_query(F.relu(whole))
        if self.judge is not None:
            bird = F.relu(whole)[:, None].expand_as(at)
            peak = chance.amax(-1, keepdim=True)
            known = F.relu(self.judge(torch.cat([at, bird, peak], -1)))
            seen = seen + (known * self.verdict.weight).sum(-1) + self.verdict.bias
        return place, seen


def centers(count: int, room: float) -> torch.Tensor:
    """The centers of the cells as fractions of the box."""
    at = ((torch.arange(count) + 0.5) / count - 0.5) * room + 0.5
    y, x = torch.meshgrid(at, at, indexing="ij")
    return torch.stack([x, y], -1).flatten(0, 1)


def decoded(place: torch.Tensor, at: torch.Tensor, reach: float = 0.09) -> torch.Tensor:
    """The mean place near the maximum of each map, as fractions of the box."""
    chance = place.softmax(-1)
    top = at[chance.argmax(-1)]
    near = ((at[None, None] - top[:, :, None]).abs().amax(-1) < reach) * chance
    return (near[..., None] * at).sum(2) / near.sum(-1, keepdim=True).clamp(min=1e-9)


def goals(points: torch.Tensor, at: torch.Tensor, spread: float) -> torch.Tensor:
    """The map that each visible joint shall have: a normal distribution around it."""
    gap = ((points[:, :, None] - at[None, None]) ** 2).sum(-1)
    return (-gap / (2 * spread**2)).softmax(-1)


def ordered(points: torch.Tensor) -> torch.Tensor:
    """The points (birds, 16, 2) with a fixed order of the sides. The first wing is the one on the right of the line from
    the tail to the neck, or farther to the right, and the first leg is the one farther toward the neck."""
    points = points.clone()
    front, back = points[:, 1], points[:, 2]
    front = torch.where(front.isfinite(), front, points[:, 0])
    back = torch.where(back.isfinite(), back, points[:, 3])
    axis = front - back
    # If one end is hidden, the order is that in the picture.
    axis = torch.where(axis.isfinite(), axis, axis.new_tensor([1.0, 0.0]))
    back = torch.where(back.isfinite(), back, front).nan_to_num(0.5)
    for (one, other), across in ((LEGS, False), (WINGS, True)):
        place = []
        for side in (one, other):
            away = points[:, side].nanmean(1) - back
            if across:
                place.append(axis[:, 0] * away[:, 1] - axis[:, 1] * away[:, 0])
            else:
                place.append((axis * away).sum(1))
        first, second = place
        both = first.isfinite() & second.isfinite()
        # A single wing keeps its side, and a single leg is always the first one.
        alone = first.isfinite() & (first < 0) if across else torch.zeros_like(both)
        alone = alone | (second.isfinite() & (second >= 0 if across else True))
        turn = torch.where(both, second > first, alone)
        turned = points[:, other + one]
        points[:, one + other] = torch.where(
            turn[:, None, None], turned, points[:, one + other]
        )
    return points


def loss(
    place, seen, points, visible, at, spread=0.035, fine=2.0, weight=0.5, fixed=False
):
    """The better of both ways to assign the two legs, and of both ways to assign the wings, unless the sides are
    fixed."""
    chance = place.log_softmax(-1)

    def cost(order: list[int], said: list[int]) -> torch.Tensor:
        """For each bird, the loss if the joints `said` stand for the labels `order`."""
        there = visible[:, order]
        goal = goals(points[:, order].nan_to_num(), at, spread)
        gap = (goal * (goal.clamp(min=1e-12).log() - chance[:, said])).sum(-1)
        mean = (chance[:, said].exp()[..., None] * at).sum(2)
        gap = gap + fine * (mean - points[:, order].nan_to_num()).abs().sum(-1)
        hidden = F.binary_cross_entropy_with_logits(
            seen[:, said], there.float(), reduction="none"
        )
        return (gap * there).sum(1) + weight * hidden.sum(1)

    total = cost([0, 1, 2, 3], [0, 1, 2, 3])
    for one, other in (LEGS, WINGS):
        straight = cost(one + other, one + other)
        if not fixed:
            straight = torch.minimum(straight, cost(other + one, one + other))
        total = total + straight
    return total.mean() / JOINTS


assert len(KIND) == JOINTS
