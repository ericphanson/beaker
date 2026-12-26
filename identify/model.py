"""The two networks: what is in the picture, and what lives here at this time of the year."""

import math

import timm
import torch
import torch.nn.functional as F
from torch import nn


def picture_model(
    name: str, labels: int, side: int, drop: float = 0.1, start: bool = True
):
    """A published network (all candidates have Apache-2.0 or MIT weights) with new outputs."""
    options = {"img_size": side, "dynamic_img_size": False} if "vit" in name else {}
    return timm.create_model(
        name, pretrained=start, num_classes=labels, drop_path_rate=drop, **options
    )


class Place(nn.Module):
    """How often each species is reported at a place and day, as logits.

    `place` is latitude, longitude (degrees) and day of the year. NaN in the day means any day, NaN
    in the latitude or longitude means anywhere: what is left is how often a species is reported.
    """

    def __init__(self, labels: int, width: int = 512, depth: int = 4, last: int = 256):
        super().__init__()
        self.first = nn.Linear(8, width)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, width),
                nn.GELU(),
                nn.Linear(width, width),
            )
            for _ in range(depth)
        )
        self.last = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, last), nn.GELU()
        )
        self.out = nn.Linear(last, labels)

    def forward(self, place: torch.Tensor) -> torch.Tensor:
        known = ~torch.isnan(place)
        somewhere = (known[:, 0] & known[:, 1]).float()[:, None]
        sometime = known[:, 2].float()[:, None] * somewhere
        place = torch.where(known, place, torch.zeros_like(place))
        lat, lon = place[:, 0] * (math.pi / 180), place[:, 1] * (math.pi / 180)
        day = place[:, 2] * (2 * math.pi / 365.25)
        # A point on the sphere, so that nothing jumps at the date line or the poles.
        point = torch.stack(
            [lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()], 1
        )
        season = torch.stack([day.sin(), day.cos()], 1)
        x = torch.cat(
            [
                point * somewhere,
                (lat[:, None] / 1.5) * somewhere,
                somewhere,
                season * sometime,
                sometime,
            ],
            1,
        )
        x = F.gelu(self.first(x))
        for block in self.blocks:
            x = x + block(x)
        return self.out(self.last(x))


class Answer(nn.Module):
    """Species probabilities from the logits of both networks.

    The scores are `picture / temperature + weight * log(place probability)`, with one pair of
    numbers for a known and one for an unknown place. `floor` is a share of the place probability
    that is spread over all species, so no place rules a species out. evaluate.py fits all five.
    """

    def __init__(self):
        super().__init__()
        self.log_temperature = nn.Parameter(
            torch.zeros(2)
        )  # unknown place, known place
        self.weight = nn.Parameter(torch.tensor([0.1, 0.7]))
        self.floor_logit = nn.Parameter(torch.tensor(-5.0))

    def forward(self, picture, place, known) -> torch.Tensor:
        floor = self.floor_logit.sigmoid()
        chance = place.softmax(-1) * (1 - floor) + floor / place.shape[-1]
        which = known.long()
        cold = self.log_temperature.exp()[which][:, None]
        weight = self.weight[which][:, None]
        return picture / cold + weight * chance.log()


class Beaker(nn.Module):
    """The file that beaker runs: `photo` and `place` in, `species` probabilities out."""

    def __init__(self, picture: nn.Module, place: Place, answer: Answer):
        super().__init__()
        self.picture, self.place, self.answer = picture, place, answer

    def forward(self, photo: torch.Tensor, place: torch.Tensor) -> torch.Tensor:
        known = ~torch.isnan(place[:, :2]).any(1)
        return self.answer(self.picture(photo), self.place(place), known).softmax(-1)


def load_place(path) -> Place:
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model = Place(**saved["shape"])
    model.load_state_dict(saved["model"])
    return model.eval()


def load_picture(path) -> tuple[nn.Module, int]:
    """The averaged weights of a run of train.py, and the input size."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model = picture_model(
        saved["model"], saved["labels"], saved["side"], 0.0, start=False
    )
    model.load_state_dict(saved["ema"])
    return model.eval(), saved["side"]
