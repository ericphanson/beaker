"""The small network that copies the scores of the quality model, and the quality model itself for training."""

import copy

import numpy as np
import onnx
import timm
import torch
import torch.nn.functional as F
from onnx import numpy_helper
from torch import nn

MEAN, SD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
MIDDLE, SPREAD = 72.0, 6.0  # of the scores


class Small(nn.Module):
    """Photos with values from 0 to 1 and 224 x 224 pixels to scores from about 0 to 100."""

    def __init__(self, encoder: str = "mobilenetv4_conv_small.e2400_r224_in1k", pretrained: bool = True):
        super().__init__()
        self.about = dict(encoder=encoder)
        self.encoder = timm.create_model(encoder, pretrained=pretrained, features_only=True, out_indices=(-1,))
        width = self.encoder.feature_info.channels()[-1]
        self.score = nn.Linear(2 * width, 1)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("sd", torch.tensor(SD).view(1, 3, 1, 1), persistent=False)

    def features(self, x):
        return self.encoder((x - self.mean) / self.sd)[-1]

    def read(self, features):
        both = torch.cat([features.mean((2, 3)), features.amax((2, 3))], 1)
        return MIDDLE + SPREAD * self.score(both)

    def forward(self, x):
        return self.read(self.features(x))


def folded(model: Small) -> Small:
    """The same function, with the normalization of the input as part of the first convolution."""
    model = copy.deepcopy(model).cpu().eval()
    first = next(m for m in model.modules() if isinstance(m, nn.Conv2d))
    with torch.no_grad():
        moved = -(first.weight * (model.mean / model.sd)).sum((1, 2, 3))
        first.weight /= model.sd
        first.bias = nn.Parameter(moved if first.bias is None else first.bias + moved)
    model.mean.zero_()
    model.sd.fill_(1)
    model.features = lambda x: model.encoder(x)[-1]
    return model


class Present(nn.Module):
    """quality-model-v1-web.onnx in PyTorch. Returns the scores and the last features, [n, 512, 7, 7]."""

    def __init__(self, path):
        super().__init__()
        graph = onnx.load(path).graph
        self.known = nn.ParameterDict()
        values = {t.name: torch.from_numpy(numpy_helper.to_array(t).copy()) for t in graph.initializer}
        self.steps = []
        for n in graph.node:
            given = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
            if all(i in values for i in n.input):  # the 8-bit weights
                one = [values[i] for i in n.input]
                values[n.output[0]] = {
                    "Cast": lambda: one[0].float(),
                    "Sub": lambda: one[0] - one[1],
                    "Mul": lambda: one[0] * one[1],
                }[n.op_type]()
            else:
                self.steps.append((n.op_type, list(n.input), n.output[0], given))
        used = {i for _, inputs, _, _ in self.steps for i in inputs}
        self.places = {name: str(k) for k, name in enumerate(sorted(used & set(values)))}
        for name, place in self.places.items():
            self.known[place] = nn.Parameter(values[name].float(), requires_grad=False)

    def forward(self, x):
        seen = {"input": x}
        for kind, inputs, output, given in self.steps:
            one = [self.known[self.places[i]] if i in self.places else seen[i] for i in inputs]
            pads = given.get("pads", [0, 0, 0, 0])
            if kind == "Conv":
                out = F.conv2d(one[0], one[1], stride=given["strides"], padding=pads[:2])
            elif kind == "MaxPool":
                padded = F.pad(one[0], (pads[1], pads[3], pads[0], pads[2]), value=float("-inf"))
                out = F.max_pool2d(padded, given["kernel_shape"], given["strides"])
                if given["kernel_shape"] == [4, 4]:
                    last = one[0]
            elif kind == "BatchNormalization":
                out = F.batch_norm(one[0], one[3], one[4], one[1], one[2], False, 0, given["epsilon"])
            elif kind == "Add":
                out = one[0] + one[1]
            elif kind == "MatMul":
                out = one[0] @ one[1]
            elif kind == "Concat":
                out = torch.cat(one, 1)
            else:
                out = {
                    "Relu": F.relu,
                    "Flatten": lambda z: z.flatten(1),
                    "GlobalAveragePool": lambda z: z.mean((2, 3), True),
                }[kind](one[0])
            seen[output] = out
        return seen["output"], last


def pixels(photos: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(photos).permute(0, 3, 1, 2).float() / 255
