"""The head for the surfaces of a photo: a few small convolutions over the detector's maps, and its loss."""

import torch
import torch.nn.functional as F
from torch import nn


class Head(nn.Module):
    """For each of 40 x 40 cells the logits of sky, water, ground and rest."""

    def __init__(
        self,
        fine: int = 128,
        coarse: int = 64,
        width: int = 64,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 1),
        dropout: float = 0.1,
    ):
        super().__init__()
        self.first = nn.Conv2d(fine + coarse + 1, width, 1)
        self.near = nn.ModuleList(
            nn.Conv2d(width, width, 3, padding=d, dilation=d, groups=width)
            for d in dilations
        )
        self.norms = nn.ModuleList(nn.BatchNorm2d(width) for _ in dilations)
        self.wide = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in dilations)
        # The mean of a row and of the whole photo: a lake is mostly as wide as the photo.
        self.around = nn.ModuleList(nn.Conv2d(2 * width, width, 1) for _ in dilations)
        self.back = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in dilations)
        self.kinds = nn.Conv2d(width, 4, 1)
        self.dropout = dropout

    def forward(self, fine: torch.Tensor, coarse: torch.Tensor) -> torch.Tensor:
        """`fine` is (photos, channels, 40, 40), and `coarse` (photos, channels, 20, 20)."""
        fine = F.dropout2d(fine, self.dropout, self.training)
        coarse = F.dropout2d(coarse, self.dropout, self.training)
        rows, columns = fine.shape[2:]
        coarse = F.interpolate(
            coarse, size=(rows, columns), mode="bilinear", align_corners=False
        )
        y = torch.linspace(-1, 1, rows, device=fine.device).view(1, 1, -1, 1)
        y = y.expand(len(fine), 1, -1, columns)
        z = F.relu(self.first(torch.cat([fine, coarse, y], 1)))
        for near, norm, wide, around, back in zip(
            self.near, self.norms, self.wide, self.around, self.back
        ):
            row = z.mean(3, keepdim=True)
            means = torch.cat([row, row.mean(2, keepdim=True).expand_as(row)], 1)
            z = z + back(F.relu(wide(norm(near(z))) + around(means)))
        return self.kinds(z)


def loss(logits: torch.Tensor, shares: torch.Tensor) -> torch.Tensor:
    """The cross-entropy with the shares of the four kinds in each cell. What is unknown is missing in the sum."""
    return -(shares * logits.log_softmax(1)).sum() / shares.sum()
