"""Collects what quantize.py has to know about a model: how large the inputs of each layer are and how they go together (their second
moments), and how much the model's outputs react to each output of the layer.

    python collect.py ROLE MODEL.onnx PHOTOS --out STATISTICS.pt [--count N]

ROLE is detect, identify, cutout or quality, MODEL.onnx has 32-bit weights, and PHOTOS comes from prepare.py. It needs numpy, onnx,
torch, opencv-python-headless and pandas, and runs on a GPU if there is one.
"""

import argparse
from pathlib import Path

import onnx
import torch
import torch.nn.functional as F
from graph import Net
from photos import ROLES

GPU = "cuda" if torch.cuda.is_available() else "cpu"
SAMPLE = 2048  # positions of a photo whose inputs count. All outputs do
SUMS = ("H", "m", "n", "Hw", "mw", "nw", "G")


def pull(role: str, outputs, rng) -> torch.Tensor:
    """A number whose squared derivatives have the Fisher information as their mean: how much the distribution that the outputs
    describe changes, in nats. For outputs that aren't probabilities, we chose the error that counts as one standard deviation."""

    def noise(like):
        return torch.randn(like.shape, generator=rng, device=like.device)

    def drawn(chances, least=1e-9):
        """The negative logarithm of the chance of an answer that is drawn from these chances."""
        answer = torch.multinomial(chances.detach().clamp(min=0), 1, generator=rng)
        return -(chances.gather(1, answer) + least).log()

    if role == "quality":  # half a point, of 100
        return (noise(outputs[0]) * outputs[0]).sum() / 0.5
    if role == "cutout":  # an opacity of 50 of 1 for each of the 590,000 pixels
        return (noise(outputs[0]) * outputs[0]).sum() / 50
    if role == "identify":
        return drawn(outputs[0], 1e-12).sum()
    boxes, logits, directions, poses, habitat = outputs
    logits = logits[..., :4]
    sure = logits.sigmoid().detach()
    here = (torch.rand(sure.shape, generator=rng, device=sure.device) < sure).float()
    total = F.binary_cross_entropy_with_logits(logits, here, reduction="sum")
    # 5% of the size of a box, for each box as much as the detector is sure of it
    size = boxes.detach()[..., [2, 3, 2, 3]].clamp(min=0.01)
    share = sure.amax(-1, keepdim=True).sqrt()
    total = total + (share * noise(boxes) * boxes / (0.05 * size)).sum()
    # 0.1 of the length of the direction, for birds and heads
    share = sure[..., :2].amax(-1, keepdim=True).sqrt()
    total = total + (share * noise(directions) * directions / 0.1).sum()
    total = total + (sure[0, :, :1].sqrt() * drawn(poses[0])).sum()
    return total + 2 * drawn(habitat).sum()


def rows(kind: str, how: dict, values: torch.Tensor, rng):
    """The inputs that the weights are multiplied with, one row for each position, and which positions they are."""
    if kind == "Conv":
        kernel, steps = how["kernel_shape"], how.get("strides", [1, 1])
        top, left = how.get("pads", [0] * 4)[:2]
        if kernel == [1, 1]:
            values = values[..., :: steps[0], :: steps[1]].flatten(2)
        else:
            values = F.unfold(values, kernel, padding=(top, left), stride=steps)
        values = values.transpose(1, 2).flatten(0, 1)
    else:
        values = values.reshape(-1, values.shape[-1])
    if len(values) <= SAMPLE:
        return values, None
    some = torch.randperm(len(values), generator=rng, device=values.device)[:SAMPLE]
    return values[some], some


class Collector:
    def __init__(self, model: onnx.ModelProto):
        self.net = Net(model, GPU)
        self.rng = torch.Generator(GPU).manual_seed(0)
        weights, self.layers, self.sums = self.net.weights, {}, {}
        for k, (kind, inputs, _, how) in enumerate(self.net.nodes):
            is_layer = kind in ("Conv", "Gemm", "MatMul") and inputs[1] in weights
            if (
                is_layer
                and weights[inputs[1]].numel() >= 1024
                and how.get("group", 1) == 1
            ):
                self.layers[k] = kind, how
                self.sums[k] = {"name": inputs[1], "op": kind} | dict.fromkeys(SUMS, 0)
        self.weights = {s["name"]: weights[s["name"]] for s in self.sums.values()}
        for tensor in self.weights.values():
            tensor.requires_grad_()
        self.squares = dict.fromkeys(self.weights, 0)
        self.kept, self.photos = {}, 0

    def before(self, k: int, inputs) -> None:
        if k in self.layers:
            kind, how = self.layers[k]
            self.kept[k] = rows(kind, how, inputs[0].detach(), self.rng)

    def after(self, k: int, output):
        if k in self.layers and output.requires_grad:
            output.register_hook(lambda gradient: self.add(k, gradient))
        return output

    def add(self, k: int, gradient) -> None:
        sums, (values, some) = self.sums[k], self.kept.pop(k)
        if self.layers[k][0] == "Conv":
            gradient = gradient.flatten(2).transpose(1, 2).flatten(0, 1)
        squares = gradient.detach().reshape(-1, gradient.shape[-1]) ** 2
        sums["G"] = sums["G"] + squares.sum(0).double()
        weight = squares.sum(1)
        weight = weight if some is None else weight[some] * (len(squares) / len(some))
        weighted = values * weight[:, None]
        self.add_inputs(k, values)
        sums["Hw"] = sums["Hw"] + (values.T @ weighted).double()
        sums["mw"] = sums["mw"] + weighted.sum(0).double()
        sums["nw"] += float(weight.sum())

    def add_inputs(self, k: int, values) -> None:
        sums = self.sums[k]
        sums["H"] = sums["H"] + (values.T @ values).double()
        sums["m"] = sums["m"] + values.sum(0).double()
        sums["n"] += len(values)

    def see(self, role: str, feeds: dict) -> None:
        outputs = self.net(
            {k: v.to(GPU) for k, v in feeds.items()}, self.before, self.after
        )
        pull(role, outputs, self.rng).backward()
        for k, (values, _) in self.kept.items():  # no output depends on them this time
            self.add_inputs(k, values)
        self.kept.clear()
        for name, tensor in self.weights.items():
            if tensor.grad is not None:
                self.squares[name] = self.squares[name] + tensor.grad.double() ** 2
                tensor.grad = None

    def result(self, photos: int) -> dict:
        """Means instead of sums."""
        layers = []
        for sums in self.sums.values():
            s = dict(sums)
            if s["nw"] == 0:
                s |= {"Hw": s["H"], "mw": s["m"], "nw": s["n"], "G": torch.zeros(1)}
            for a, b in (("H", "n"), ("m", "n"), ("Hw", "nw"), ("mw", "nw")):
                s[a] = (s[a] / s[b]).float().cpu()
            s["G"] = (s["G"] / photos).float().cpu()
            layers.append(s)
        squares = {
            n: (torch.as_tensor(v) / photos).float().cpu()
            for n, v in self.squares.items()
        }
        return {"count": photos, "layers": layers, "F": squares}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("role", choices=ROLES)
    parser.add_argument("model", type=Path)
    parser.add_argument("photos", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=10**9)
    args = parser.parse_args()
    collector, seen = Collector(onnx.load(args.model)), 0
    for k, feeds in enumerate(ROLES[args.role](args.photos)):
        if seen >= args.count:
            break
        collector.see(args.role, feeds)
        # Crops of birds come twice, with and without their place
        seen += (
            len(next(iter(feeds.values()))) if args.role != "identify" or k % 2 else 0
        )
        if k % 50 == 0:
            print(seen, "photos", flush=True)
    torch.save(collector.result(seen), args.out)


if __name__ == "__main__":
    main()
