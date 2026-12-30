"""The image network, the location network, and the function that combines their outputs."""

import math

import timm
import torch
import torch.nn.functional as F
from data import STD
from timm.layers import resample_abs_pos_embed
from torch import nn


def picture_model(
    name: str, labels: int, side: int, drop: float = 0.1, start: bool = True
):
    """A pretrained network from timm, with a new output layer. All the ones we tried have an Apache-2.0 or MIT license."""
    options = {"img_size": side, "dynamic_img_size": False} if "vit" in name else {}
    return timm.create_model(
        name, pretrained=start, num_classes=labels, drop_path_rate=drop, **options
    )


class Student(nn.Module):
    """A smaller image network, trained by distill.py to imitate a larger one.

    `bridge` maps the features of a pretrained network from timm to those of the teacher, so that the student can start
    with a copy of the teacher's classifier. If the name is `teacher`, the body is a part of the teacher, with `depth` blocks.
    """

    def __init__(
        self, name: str, labels: int, width: int, side: int, depth: int | None = None,
        drop: float = 0.0, start: bool = True,
    ):  # fmt: skip
        super().__init__()
        self.labels, self.width, self.side = labels, width, side
        options = {"drop_path_rate": drop, "num_classes": 0}
        if name == "teacher":
            name, start = "vit_small_patch14_reg4_dinov2", False
            options |= {"depth": depth or 12, "img_size": side}
        self.body = timm.create_model(name, pretrained=start, **options)
        if start:
            self._use_our_colors()
        with torch.no_grad():
            wide = self.body.eval()(torch.zeros(1, 3, side, side)).shape[1]
        self.bridge = nn.Linear(wide, width)
        self.head = nn.Linear(width, labels)

    def _use_our_colors(self) -> None:
        """Adapts the first layer if the network was pretrained with another normalization of the colors. The
        following normalization layer learns the constant part."""
        own = self.body.pretrained_cfg["std"]
        first = next(m for m in self.body.modules() if isinstance(m, nn.Conv2d))
        with torch.no_grad():
            first.weight *= (torch.tensor(STD) / torch.tensor(own)).view(1, 3, 1, 1)

    @torch.no_grad()
    def copy_classifier(self, teacher: nn.Module) -> torch.Tensor:
        """Copies the classifier of the teacher. If the student has fewer features, they are the directions that matter
        most for the classifier. Returns the matrix that maps the features of the teacher to them."""
        weight = teacher.head.weight
        if self.width == weight.shape[1]:
            basis = torch.eye(self.width, device=weight.device)
        else:
            basis = torch.linalg.svd(weight, full_matrices=False).Vh[: self.width]
        self.head.weight.copy_(weight @ basis.T)
        self.head.bias.copy_(teacher.head.bias)
        if self.bridge.in_features == weight.shape[1]:
            self.bridge.weight.copy_(basis)
            self.bridge.bias.zero_()
        return basis

    def copy_body(self, teacher: nn.Module, blocks: list[int]) -> None:
        """Copies the weights of the teacher, with only some of its blocks."""
        own, weights = self.body.state_dict(), {}
        for name, value in teacher.state_dict().items():
            if name.startswith("blocks."):
                _, block, rest = name.split(".", 2)
                if int(block) not in blocks:
                    continue
                name = f"blocks.{blocks.index(int(block))}.{rest}"
            if name in own:
                weights[name] = value
        size, old = self.body.patch_embed.grid_size, weights["pos_embed"]
        prefix = own["pos_embed"].shape[1] - size[0] * size[1]
        weights["pos_embed"] = resample_abs_pos_embed(
            old, size, num_prefix_tokens=prefix
        )
        self.body.load_state_dict(weights)

    def both(self, photo: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The features, which should be those of the teacher, and the logits."""
        found = self.bridge(self.body(photo))
        return found, self.head(found)

    def forward(self, photo: torch.Tensor) -> torch.Tensor:
        return self.both(photo)[1]


class Place(nn.Module):
    """The location network. It predicts how common each species is at a given location and time of year, as logits.

    `place` contains the latitude and longitude in degrees, and the day of the year. If the day is unknown, it is NaN. If
    the latitude or longitude is NaN, the output only depends on how common each species is worldwide.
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
        # Convert the location to a point on the unit sphere, to avoid discontinuities at the date line and the poles.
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
    """Combines the logits of both networks.

    The result is `picture / temperature + weight * log(location probability)`. The temperature and the weight are
    different for known and unknown locations. `floor` is the fraction of the location probability that is spread evenly
    over all species, so that no species is ruled out because of the location. evaluate.py fits all five parameters.
    """

    def __init__(self):
        super().__init__()
        self.log_temperature = nn.Parameter(
            torch.zeros(2)
        )  # unknown location, known location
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
    """The complete model, as exported for beaker. The inputs are `photo` and `place`, the output is `species`."""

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
    """Loads the averaged (EMA) weights from a run of train.py or distill.py, and the input size."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if "width" in saved:
        shape = (saved["labels"], saved["width"], saved["side"], saved["depth"])
        model = Student(saved["model"], *shape, start=False)
    else:
        model = picture_model(
            saved["model"], saved["labels"], saved["side"], 0.0, start=False
        )
    model.load_state_dict(saved["ema"])
    return model.eval(), saved["side"]
