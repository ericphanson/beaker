"""Round the weights of the species model to fewer different values, so that gzip makes the ONNX file smaller.

    python coarsen.py round --data DIR --picture final.pth --place place.pth --answer answer.pt --levels 2 --out COARSE
    python evaluate.py --dev-only --data DIR --picture COARSE/picture.pth --place COARSE/place.pth --out COARSE
    python export.py --data DIR --picture COARSE/picture.pth --place COARSE/place.pth --answer COARSE/answer.pt \\
        --out bird-species-32-bit.onnx
    ../tools/shrink.py bird-species-32-bit.onnx --out bird-species-8-bit.onnx
    python coarsen.py store bird-species-8-bit.onnx --steps COARSE/steps.pt --out bird-species.onnx

The file still stores each weight in 8 bits, so nothing changes for the programs that read it. `--levels` is the root mean
square of the weights in rounding steps, averaged over the image network. An ordinary 8-bit file has about 28.

`round` first measures how much the confidences change if only one of the tensors is rounded, and gives smaller steps to the
tensors that matter most. Then it rounds the inputs of each layer one after the other, and corrects the error of each input
with those that follow (GPTQ, Frantar et al. 2022). This needs the inputs of the layers for some photos, but no training. It
only uses validation photos. The weights change, so the temperature and the thresholds have to be fitted again.
"""

import argparse
import gzip
from pathlib import Path

import numpy as np
import onnx
import pandas as pd
import torch
from data import as_run, loader, read
from model import Answer, load_picture, load_place
from onnx import numpy_helper
from torch import nn

PROBE, CALIBRATION, START = 1500, 768, 15000  # photos, and where the calibration starts
PLACE_LEVELS = 12  # the location network is small, but sensitive
MOST = 127


class Photos:
    def __init__(self, data: Path, table: pd.DataFrame, side: int):
        rows = np.array_split(np.arange(len(table)), max(1, len(table) // 64))
        table = table.reset_index(drop=True)
        self.photos = torch.cat(
            [
                as_run(batch.cuda(), side).half()
                for batch, _ in loader(data / "crops.bin", table, rows, 8)
            ]
        )
        place = table[["lat", "lon"]].astype(np.float32)
        place["day"] = pd.to_datetime(table.day).dt.day_of_year.astype(np.float32)
        self.place = torch.from_numpy(place.to_numpy(np.float32)).cuda()


@torch.no_grad()
def confidences(picture, place, answer, photos: Photos) -> torch.Tensor:
    """The confidence of the most likely species, without and with the location."""
    found = []
    for x, where in zip(photos.photos.split(128), photos.place.split(128), strict=True):
        with torch.autocast("cuda", torch.float16):
            logits = picture(x)
        logits = logits.float()
        for p in (torch.full_like(where, torch.nan), where):
            known = ~p[:, :2].isnan().any(1)
            found.append(answer(logits, place(p), known).softmax(-1).amax(1))
    return torch.cat(found)


def axis_of(weight: np.ndarray) -> int:
    """Whether rows or columns should have a step size of their own, as in tools/shrink.py."""
    errors = []
    for axis in (0, 1):
        others = tuple(k for k in range(weight.ndim) if k != axis)
        step = np.maximum(abs(weight).max(others, keepdims=True), 1e-12) / MOST
        errors.append(np.square(np.round(weight / step) * step - weight).sum())
    return int(np.argmin(errors))


def step_of(weight: np.ndarray, axis: int, levels: float) -> np.ndarray:
    others = tuple(k for k in range(weight.ndim) if k != axis)
    size = np.sqrt(np.square(weight).mean(others, keepdims=True)) + 1e-12
    least = abs(weight).max(others, keepdims=True) / MOST
    return np.maximum(size / levels, least).astype(np.float32)


def rounded(weight: np.ndarray, step: np.ndarray) -> np.ndarray:
    return np.clip(np.round(weight / step), -MOST, MOST)


def second_moments(picture: nn.Module, photos: Photos) -> dict[str, torch.Tensor]:
    """The products of the inputs of each linear layer, summed over the photos."""
    found, hooks = {}, []

    def hook(name: str):
        def add(_, inputs):
            x = inputs[0].detach().float().flatten(0, -2)
            with torch.autocast("cuda", enabled=False):
                found[name] = found.get(name, 0) + (x.T @ x).double() / 1000

        return add

    for name, layer in picture.named_modules():
        if isinstance(layer, nn.Linear):
            hooks.append(layer.register_forward_pre_hook(hook(name)))
    with torch.no_grad(), torch.autocast("cuda", torch.float16):
        for x in photos.photos.split(32):
            picture(x)
    for h in hooks:
        h.remove()
    return found


def corrected(
    weight: np.ndarray, step: np.ndarray, moments: torch.Tensor, block: int = 64
) -> np.ndarray:
    """GPTQ: rounds one column after the other, and corrects the error with the columns that follow."""
    w = torch.from_numpy(weight.copy()).cuda()
    step = torch.from_numpy(np.broadcast_to(step, weight.shape).copy()).cuda()
    count = len(moments)
    ridge = 0.01 * moments.diag().mean()
    moments = moments + ridge * torch.eye(count, device="cuda", dtype=moments.dtype)
    order = moments.diag().argsort(descending=True)
    w, step, moments = w[:, order], step[:, order], moments[order][:, order]
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(moments))
    factor = torch.linalg.cholesky(inverse, upper=True).float()
    whole = torch.zeros_like(w)
    for start in range(0, count, block):
        end = min(start + block, count)
        errors = torch.zeros(len(w), end - start, device="cuda")
        for j in range(start, end):
            whole[:, j] = (w[:, j] / step[:, j]).round().clamp(-MOST, MOST)
            error = (w[:, j] - whole[:, j] * step[:, j]) / factor[j, j]
            w[:, j:end] -= error[:, None] * factor[j, j:end][None]
            errors[:, j - start] = error
        w[:, end:] -= errors @ factor[start:end, end:]
    return whole[:, order.argsort()].cpu().numpy()


def share_out(change: dict, weights: dict, levels: float, least: float) -> dict:
    """More levels for the tensors that matter most, with the same average number of bits per weight."""
    size = np.array([weights[k].size for k in change])
    value = np.array([max(v, 1e-4) for v in change.values()]) / np.sqrt(size)
    value /= np.exp((np.log(value) * size).sum() / size.sum())
    return {
        k: float(np.clip(levels * v, least, 28))
        for k, v in zip(change, value, strict=True)
    }


def round_all(args: argparse.Namespace) -> None:
    picture, side = load_picture(args.picture)
    networks = {"picture": picture.cuda(), "place": load_place(args.place).cuda()}
    saved = torch.load(args.answer, map_location="cpu", weights_only=False)
    answer = Answer()
    answer.load_state_dict(saved["answer"])
    answer.cuda()
    dev = read(args.data)
    dev = dev[(dev.split == "dev") & (dev.label >= 0)]
    natural = dev[dev["sample"] == "natural"].sample(PROBE, random_state=1)
    balanced = dev[dev["sample"] == "balanced"].sample(frac=1, random_state=0)
    probe = Photos(args.data, pd.concat([natural, balanced[:PROBE]]), side)
    inputs = Photos(args.data, balanced[START : START + CALIBRATION], side)

    states = {name: net.state_dict() for name, net in networks.items()}
    weights = {
        (name, key): value.cpu().numpy().copy()
        for name, state in states.items()
        for key, value in state.items()
        if value.ndim > 1 and value.numel() >= 1024
    }
    axes = {k: axis_of(w) for k, w in weights.items()}

    def put(k, value: np.ndarray) -> None:
        states[k[0]][k[1]].copy_(torch.from_numpy(value))

    before = confidences(*networks.values(), answer, probe)
    change = {}
    for k, w in weights.items():
        step = step_of(w, axes[k], 2)
        put(k, rounded(w, step) * step)
        now = confidences(*networks.values(), answer, probe)
        change[k] = float((now - before).abs().mean())
        put(k, w)
    moments = second_moments(picture, inputs)
    parts = [{k: v for k, v in change.items() if k[0] == name} for name in networks]
    for number in args.levels:
        levels = share_out(parts[0], weights, number, number / 3)
        levels |= share_out(parts[1], weights, PLACE_LEVELS, 1)
        steps = {}
        for k, w in weights.items():
            step, layer = step_of(w, axes[k], levels[k]), k[1].removesuffix(".weight")
            if k[0] == "picture" and layer in moments:
                whole = corrected(w, step, moments[layer])
            else:
                whole = rounded(w, step)
            put(k, (whole * step).astype(np.float32))
            steps[".".join(k)] = (whole.astype(np.int8), step)
        now = confidences(*networks.values(), answer, probe)
        packed = sum(len(gzip.compress(w.tobytes(), 5)) for w, _ in steps.values())
        print(
            f"{number:g} levels: {packed / 1e6:.2f} MB of weights with gzip, "
            f"mean change of the confidence {float((now - before).abs().mean()):.4f}",
            flush=True,
        )
        out = args.out if len(args.levels) == 1 else args.out / f"{number:g}"
        out.mkdir(parents=True, exist_ok=True)
        torch.save(steps, out / "steps.pt")
        for name, path, key in (
            ("picture", args.picture, "ema"),
            ("place", args.place, "model"),
        ):
            file = torch.load(path, map_location="cpu", weights_only=False)
            file[key] = {k: v.cpu() for k, v in states[name].items()}
            torch.save(file, out / f"{name}.pth")


def store(args: argparse.Namespace) -> None:
    """Replaces the weights of a file from tools/shrink.py. The export renames the tensors, so we compare their values."""
    steps = torch.load(args.steps, weights_only=False)
    model = onnx.load(args.file)
    tensors = {t.name: t for t in model.graph.initializer}
    for node in model.graph.node:
        if node.op_type != "Mul" or not node.input[0].endswith(".wide"):
            continue
        small = tensors[node.input[0].removesuffix(".wide") + ".small"]
        scale = tensors[node.input[1]]
        old = numpy_helper.to_array(small).astype(np.float32)
        old = old * numpy_helper.to_array(scale)
        for name, (whole, step) in steps.items():
            for turned in (False, True):
                a, b = (whole.T, step.T) if turned else (whole, step)
                if a.shape == old.shape and np.allclose(
                    a * b, old, rtol=0, atol=0.006 * abs(old).max()
                ):
                    break
            else:
                continue
            for tensor, value in ((small, a), (scale, b)):
                value = np.ascontiguousarray(value)
                tensor.CopyFrom(numpy_helper.from_array(value, tensor.name))
            del steps[name]
            break
        else:
            raise SystemExit(f"no weights for {small.name}")
    if steps:
        raise SystemExit(f"not in the file: {', '.join(steps)}")
    onnx.save(model, args.out)
    content = args.out.read_bytes()
    packed = len(gzip.compress(content, 5)) / 1e6
    print(f"{len(content) / 1e6:.2f} MB, {packed:.2f} MB with gzip")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("round")
    for name in ("data", "picture", "place", "answer", "out"):
        one.add_argument(f"--{name}", type=Path, required=True)
    one.add_argument(
        "--levels", type=float, nargs="+", required=True,
        help="with several numbers, the results are in directories with these names",
    )  # fmt: skip
    two = commands.add_parser("store")
    two.add_argument("file", type=Path)
    two.add_argument("--steps", type=Path, required=True)
    two.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    round_all(args) if args.command == "round" else store(args)


if __name__ == "__main__":
    main()
