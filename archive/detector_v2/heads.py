"""Small classifiers on the detector's features: what a bird is doing, and what habitat it is in.

`features.py` makes the inputs. `train_heads.py` fits the heads that are exported, and
`models/detector/evaluation/pose/develop.py` compares inputs, heads and training data by cross-validation.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

POSES = ("flight", "water", "ground", "vegetation", "built", "hand")
HABITATS = (
    "open_water",
    "wetland",
    "shore",
    "forest",
    "open_land",
    "rock_snow",
    "built_up",
    "sky",
    "captive",
    "no_scene",
)
# The model learns these classes, but beaker shows nothing if one of them is the answer. "sky" is a photo in which nothing
# but the sky is visible around the bird, so it doesn't show a habitat.
HIDDEN = ("hand", "sky", "captive", "no_scene")
GROUPS = {
    "open_water": "open_water",
    "river_stream": "open_water",
    "marsh_reedbed": "wetland",
    "swamp_mangrove": "wetland",
    "beach_mudflat": "shore",
    "rocky_shore": "shore",
    "broadleaf_forest": "forest",
    "conifer_forest": "forest",
    "scrub": "open_land",
    "grassland": "open_land",
    "farmland": "open_land",
    "desert": "open_land",
    "rock_mountain": "rock_snow",
    "snow_ice": "rock_snow",
    "urban": "built_up",
    "garden_park": "built_up",
    "feeder": "built_up",
    "zoo_enclosure": "captive",
    "in_hand": "captive",
    "sky": "sky",
    "no_scene": "no_scene",
}
# What the ONNX file and beaker call the classes, where that differs from the labels.
NAMES = {
    "flight": "flying",
    "water": "in_water",
    "ground": "on_ground",
    "vegetation": "in_vegetation",
    "built": "on_structure",
    "hand": "in_hand",
    "rock_snow": "rock_or_snow",
    "built_up": "town_or_garden",
}
STRENGTHS = (1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
DEVICE = os.environ.get("BEAKER_DEVICE") or (
    "cuda" if torch.cuda.is_available() else "cpu"
)


def name_of(label: str) -> str:
    """The name in beaker for a pose or habitat from the labels."""
    group = GROUPS.get(label, label)
    return NAMES.get(group, group)


class Features:
    """One or more files of `features.py`; the main bird of each photo is the most confident one."""

    def __init__(self, *paths: Path):
        self.files = [np.load(path) for path in paths]
        self.photos = np.concatenate([f["photo"] for f in self.files])
        self.main, self.found = [], []
        for f in self.files:
            photo, first = np.unique(f["bird_photo"], return_index=True)
            main = np.full(len(f["photo"]), -1)
            main[photo] = first
            self.main.append(main)
        self.score = self.of_main("scores")
        self.box = self.of_main("boxes")

    def of_main(self, name: str) -> np.ndarray:
        """A bird's feature for the main bird of each photo, zero where there is none."""
        parts = []
        for f, main in zip(self.files, self.main, strict=True):
            values = f[name]
            row = np.zeros((len(main), *values.shape[1:]), np.float32)
            row[main >= 0] = values[main[main >= 0]]
            parts.append(row)
        return np.concatenate(parts)

    def get(self, spec: str) -> np.ndarray:
        """Features side by side: `q`, or `box+ring:b9+map` for each region with each map."""
        regions, _, maps = spec.partition(":")
        names = regions.split("+")
        if maps:
            names = [f"{r}_{m}" for r in names for m in maps.split("+")]
        return np.concatenate([self.one(name) for name in names], 1)

    def one(self, name: str) -> np.ndarray:
        if len(self.files[0][name]) == len(self.files[0]["photo"]) and name.startswith(
            ("outside", "top", "middle", "bottom", "all")
        ):
            return np.concatenate([f[name] for f in self.files]).astype(np.float32)
        return self.of_main(name)


@dataclass
class Head:
    """Standardizes its input; linear, or with one hidden layer."""

    mean: torch.Tensor
    scale: torch.Tensor
    layers: list[tuple[torch.Tensor, torch.Tensor]] = field(default_factory=list)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.scale
        for k, (weight, bias) in enumerate(self.layers):
            x = x @ weight + bias
            if k < len(self.layers) - 1:
                x = F.gelu(x)
        return x

    def __call__(self, x: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            x = torch.as_tensor(x, dtype=torch.float32, device=self.mean.device)
            return self.logits(x).softmax(1).cpu().numpy()


def standard(
    x: torch.Tensor, weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    share = weight[:, None] / weight.sum()
    mean = (x * share).sum(0)
    return mean, ((x - mean).square() * share).sum(0).sqrt().clamp(min=1e-3)


def tensors(*values) -> list[torch.Tensor]:
    return [torch.as_tensor(v, dtype=torch.float32, device=DEVICE) for v in values]


def fit_linear(x, y, weight, strengths: tuple[float, ...]) -> list[Head]:
    """Multinomial logistic regression with a penalty on the squared weights, one for each strength.

    `y` holds the probabilities of the classes, `weight` how much each row counts. The search runs along the
    principal axes of the data, each scaled by about how much the loss bends there. That takes some 50 steps
    where the plain problem takes many hundred.
    """
    x, y, weight = tensors(x, y, weight)
    share = weight / weight.sum()
    mean, scale = standard(x, weight)
    x = (x - mean) / scale
    rows = x * share.sqrt()[:, None]
    if len(rows) < rows.shape[1]:
        spread, axes = torch.linalg.eigh((rows @ rows.T).double())
        kept = spread > 1e-7 * spread[-1]
        spread = spread[kept].float()
        axes = rows.T @ axes[:, kept].float() / spread.sqrt()
    else:
        spread, axes = torch.linalg.eigh((rows.T @ rows).double())
        kept = spread > 1e-7 * spread[-1]
        spread, axes = spread[kept].float(), axes[:, kept].float()
    x = x @ axes
    heads, bias = [], (y * share[:, None]).sum(0).clamp(min=1e-4).log()
    start = torch.zeros(x.shape[1], y.shape[1], device=DEVICE)
    for strength in sorted(strengths, reverse=True):
        bend = (0.15 * spread + 2 * strength).sqrt()[:, None]
        w = (start * bend).requires_grad_()
        b = bias.clone().requires_grad_()
        search = torch.optim.LBFGS(
            [w, b],
            max_iter=100,
            tolerance_change=1e-7,
            tolerance_grad=1e-5,
            line_search_fn="strong_wolfe",
        )

        def closure(w=w, b=b, bend=bend, strength=strength, search=search):
            search.zero_grad()
            each = -(y * (x @ (w / bend) + b).log_softmax(1)).sum(1)
            loss = (each * share).sum() + strength * (w / bend).square().sum()
            loss.backward()
            return loss

        search.step(closure)
        start, bias = (w / bend).detach(), b.detach()
        heads.append(Head(mean, scale, [(axes @ start, bias)]))
    order = np.argsort(np.argsort([-s for s in strengths]))
    return [heads[k] for k in order]


def fit_mlp(x, y, weight, strength: float, hidden: int, seed: int = 0) -> Head:
    """One hidden layer, with dropout."""
    x, y, weight = tensors(x, y, weight)
    share = weight / weight.sum()
    head = Head(*standard(x, weight))
    x = (x - head.mean) / head.scale
    chance = torch.Generator(DEVICE).manual_seed(seed)
    sizes = (x.shape[1], hidden, y.shape[1])
    layers = []
    for inner, outer in zip(sizes, sizes[1:], strict=False):
        w = torch.randn(inner, outer, device=DEVICE, generator=chance) / inner**0.5
        b = torch.zeros(outer, device=DEVICE)
        layers.append((w.requires_grad_(), b.requires_grad_()))
    parameters = [p for layer in layers for p in layer]
    steps, batch = min(6000, max(600, 12 * len(x) // 256)), 256
    search = torch.optim.AdamW(parameters, lr=1e-3, weight_decay=0)
    plan = torch.optim.lr_scheduler.OneCycleLR(search, 1e-3, total_steps=steps)
    for _ in range(steps):
        rows = torch.multinomial(share, batch, replacement=True, generator=chance)
        some = F.dropout(x[rows], 0.2)
        some = F.gelu(some @ layers[0][0] + layers[0][1])
        some = F.dropout(some, 0.3) @ layers[1][0] + layers[1][1]
        loss = -(y[rows] * some.log_softmax(1)).sum(1).mean()
        loss = loss + strength * sum(w.square().sum() for w, _ in layers)
        search.zero_grad()
        loss.backward()
        search.step()
        plan.step()
    head.layers = [(w.detach(), b.detach()) for w, b in layers]
    return head


def fit(x, y, weight, strengths: tuple[float, ...], hidden: int = 0, seed: int = 0):
    if not hidden:
        return fit_linear(x, y, weight, strengths)
    return [fit_mlp(x, y, weight, s, hidden, seed) for s in strengths]


def folds(groups: np.ndarray, count: int, seed: int = 0) -> np.ndarray:
    """A fold for each row, so that rows of a group stay together and the folds are about equally large."""
    names, group = np.unique(groups, return_inverse=True)
    size = np.bincount(group)
    order = np.random.default_rng(seed).permutation(len(names))
    order = order[np.argsort(-size[order], kind="stable")]
    fold, total = np.zeros(len(names), int), np.zeros(count, int)
    for g in order:
        fold[g] = total.argmin()
        total[fold[g]] += size[g]
    return fold[group]


def best_strength(x, y, groups, weight, hidden: int = 0, inner: int = 3) -> float:
    """The one with the least log loss on photographers left out."""
    fold = folds(groups, inner, seed=1)
    strengths = STRENGTHS if not hidden else (1e-6, 1e-4, 1e-3)
    losses = np.zeros(len(strengths))
    for k in range(inner):
        use, test = fold != k, fold == k
        for i, head in enumerate(fit(x[use], y[use], weight[use], strengths, hidden)):
            log = np.log(head(x[test]) + 1e-9)
            losses[i] -= (weight[test] * (y[test] * log).sum(1)).sum()
    return strengths[int(np.argmin(losses))]
