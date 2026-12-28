"""The cutout model: a small convolutional network that gets the view of a bird and the box around it.

The encoder sees the picture at half its size, along with the box. A decoder brings its features back to that size, and a
narrow branch that reads the full picture sharpens the edges. All depthwise layers are 3x3, because those are the only
ones that onnxruntime computes quickly in a browser without a GPU."""

from pathlib import Path

import timm
import torch
import torch.nn.functional as F
from torch import nn

SIZE = 768
# What the network is less sure of than this is background, and the same at the other end is solid
LEVEL = 0.0
WIDTHS = (24, 32, 48, 64, 96)  # of the decoder, from the largest map to the smallest
MEAN, SD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def conv(inner: int, outer: int, kernel: int = 3, stride: int = 1, groups: int = 1):
    return nn.Sequential(
        nn.Conv2d(inner, outer, kernel, stride, kernel // 2, groups=groups, bias=False),
        nn.BatchNorm2d(outer),
        nn.ReLU(inplace=True),
    )


class Mix(nn.Module):
    """Two depthwise 3x3 layers around a pointwise one, and another pointwise one, with a shortcut."""

    def __init__(self, width: int, grow: int = 2):
        super().__init__()
        more = grow * width
        self.steps = nn.Sequential(
            nn.Conv2d(width, width, 3, 1, 1, groups=width, bias=False),
            nn.BatchNorm2d(width),
            nn.Conv2d(width, more, 1, bias=False),
            nn.BatchNorm2d(more),
            nn.ReLU(inplace=True),
            nn.Conv2d(more, more, 3, 1, 1, groups=more, bias=False),
            nn.BatchNorm2d(more),
            nn.ReLU(inplace=True),
            nn.Conv2d(more, width, 1, bias=False),
            nn.BatchNorm2d(width),
        )

    def forward(self, x):
        return x + self.steps(x)


class Attention(nn.Module):
    """Every place of the smallest map sees all others, so that the network can tell which parts belong together."""

    def __init__(self, width: int, side: int, heads: int = 8):
        super().__init__()
        self.heads = heads
        self.place = nn.Parameter(torch.zeros(1, width, side, side))
        nn.init.trunc_normal_(self.place, std=0.02)
        self.ask = nn.Conv2d(width, 3 * width, 1)
        self.answer = nn.Conv2d(width, width, 1)
        self.before, self.after = nn.BatchNorm2d(width), nn.BatchNorm2d(width)
        self.steps = nn.Sequential(
            nn.Conv2d(width, 2 * width, 1), nn.ReLU(True), nn.Conv2d(2 * width, width, 1)
        )

    def forward(self, x):
        n, c, h, w = x.shape
        q, k, v = (
            self.ask(self.before(x + self.place))
            .reshape(n, 3 * self.heads, c // self.heads, h * w)
            .chunk(3, 1)
        )
        scores = q.transpose(2, 3) @ k * (c // self.heads) ** -0.5
        seen = v @ scores.softmax(-1).transpose(2, 3)
        x = x + self.answer(seen.reshape(n, c, h, w))
        return x + self.steps(self.after(x))


def bigger(x):
    return F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)


class Cutout(nn.Module):
    """[n, 3, size, size] with values from 0 to 1 and [n, 4], the box as fractions of the picture, to the opacity
    [n, 1, size, size]. `forward` returns logits, and in training also those of the smaller maps."""

    def __init__(
        self, encoder: str, size: int = SIZE, widths=WIDTHS, fine: int = 12, pretrained: bool = True
    ):
        super().__init__()
        self.about = dict(encoder=encoder, size=size, widths=list(widths), fine=fine)
        self.encoder = timm.create_model(
            encoder, pretrained=pretrained, features_only=True, in_chans=4
        )
        given = self.encoder.feature_info.channels()
        self.first = self.encoder.feature_info.reduction()[0]  # 2 or 4
        inner = list(widths)[-len(given) :]
        self.sides = nn.ModuleList(conv(w, i, 1) for w, i in zip(given, inner, strict=True))
        self.deep = nn.Sequential(
            Mix(inner[-1]), *(Attention(inner[-1], size // 64) for _ in range(2)), Mix(inner[-1])
        )
        self.up = nn.ModuleList(conv(b, a, 1) for a, b in zip(inner, inner[1:]))
        self.mixes = nn.ModuleList(Mix(i) for i in inner[:-1])
        self.coarse = nn.ModuleList(nn.Conv2d(i, 1, 1) for i in inner[1:])
        # What the encoder does not show of the smallest details: maps of a half and a quarter of the size
        self.fine = nn.Sequential(
            nn.Conv2d(3, fine, 4, 2, 1, bias=False), nn.BatchNorm2d(fine), nn.ReLU(True)
        )
        self.fine_too = conv(fine, 2 * fine, 3, 2)
        self.middle = nn.Sequential(conv(inner[0] + 2 * fine, 2 * fine, 1), Mix(2 * fine), conv(2 * fine, fine, 1))
        self.last = conv(2 * fine, fine)
        self.out = nn.Conv2d(fine, 4, 3, padding=1)
        middle = (torch.arange(size // 2) + 0.5) / (size // 2)
        self.register_buffer("across", middle[None, None, None], persistent=False)
        self.register_buffer("down", middle[None, None, :, None], persistent=False)
        self.register_buffer("mean", torch.tensor(MEAN)[None, :, None, None], False)
        self.register_buffer("sd", torch.tensor(SD)[None, :, None, None], False)

    def drawn(self, boxes):
        """1 in the box and -1 outside, with the edge between two pixels in proportion."""
        x0, y0, x1, y1 = boxes[:, :, None, None].split(1, 1)
        half = self.across.shape[-1]
        x = torch.minimum(self.across - x0, x1 - self.across) * half + 0.5
        y = torch.minimum(self.down - y0, y1 - self.down) * half + 0.5
        return x.clamp(0, 1) * y.clamp(0, 1) * 2 - 1

    def forward(self, pictures, boxes):
        x = (pictures - self.mean) / self.sd
        small = torch.cat([F.avg_pool2d(x, 2), self.drawn(boxes)], 1)
        maps = [side(m) for side, m in zip(self.sides, self.encoder(small))]
        x_, coarse = self.deep(maps[-1]), []
        for k in range(len(maps) - 2, -1, -1):
            coarse.append(self.coarse[k](x_))
            x_ = self.mixes[k](maps[k] + bigger(self.up[k](x_)))
        if self.first == 4:
            x_ = bigger(x_)
        fine = self.fine(x)
        x_ = self.middle(torch.cat([x_, self.fine_too(fine)], 1))
        logits = F.pixel_shuffle(self.out(self.last(torch.cat([bigger(x_), fine], 1))), 2)
        return (logits, coarse) if self.training else logits


def opacity(logits: torch.Tensor, level: float = LEVEL) -> torch.Tensor:
    """From 0 to 1, without the faint haze that is left in the background."""
    return ((logits.sigmoid() - level) / (1 - 2 * level)).clamp(0, 1)


def predictor(path: Path, level: float = LEVEL):
    kept = torch.load(path, map_location="cpu", weights_only=True)
    model = Cutout(**kept["about"], pretrained=False)
    model.load_state_dict(kept["model"])
    model.cuda().eval()

    @torch.inference_mode()
    def predict(pictures, boxes):
        with torch.autocast("cuda", torch.bfloat16):
            found = model(pictures.permute(0, 3, 1, 2) / 255, boxes)
        return opacity(found.float(), level)[:, 0]

    return predict, kept["about"]["size"]
