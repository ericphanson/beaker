#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["numpy==2.5.2", "onnx==1.24.0", "torch==2.16.0", "zstandard==0.26.0"]
# ///
"""Rounds the weights of an ONNX model, so that its file is much smaller to download.

    tools/fewer_bits/quantize.py MODEL.onnx --out ROUNDED.onnx --statistics STATISTICS.pt --effect 1.2e-5

Every weight becomes an integer from -127 to 127, with one step size for its row and one for its column. Most integers are small, so
the file compresses well. `--effect` is how much the rounding of one weight may change the outputs, in nats (see README.md). The
statistics come from collect.py. Without them, every row or column gets the finest steps that 8 bits allow, which is good enough to
try a new model.

ONNX Runtime turns the weights back into 32-bit floats when it opens the file, so the model needs as much time as before.
ROUNDED.json describes each layer. `tools/finish.py` then makes the file that beaker downloads.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import torch
import zstandard
from onnx import TensorProto, helper, numpy_helper

LARGE = 1024  # weights of a tensor that is worth the nodes that unpack it
MOST = 127
# Smaller matrices may use 16 bits, which costs little and keeps rows that need fine steps
MOST_IF_SMALL, SMALL = 127 * 128, 70_000
FULL = TensorProto.FLOAT


def packed(content: bytes) -> bytes:
    """Zstandard with settings for coarse weights, which only repeat by chance, so that short matches don't pay."""
    settings = zstandard.ZstdCompressionParameters(
        window_log=17,
        chain_log=18,
        hash_log=18,
        search_log=6,
        min_match=7,
        target_length=999,
        strategy=zstandard.STRATEGY_BTULTRA2,
    )
    return zstandard.ZstdCompressor(compression_params=settings).compress(content)


def entropy(whole: torch.Tensor) -> float:
    """Bits for each integer."""
    counts = torch.bincount((whole.flatten() - whole.min()).long()).double()
    shares = counts[counts > 0] / counts.sum()
    return float(-(shares * shares.log2()).sum())


def as_matrix(kind: str, weights: torch.Tensor) -> torch.Tensor:
    """One row for each output of the layer, and one column for each input."""
    if kind == "Conv":
        return weights.reshape(len(weights), -1)
    return weights if kind == "Gemm" else weights.T


def on_grid(sizes: torch.Tensor) -> torch.Tensor:
    """Step sizes are powers of the fourth root of 2, which compress better."""
    return torch.exp2((4 * sizes.log2()).round() / 4)


class Steps:
    """The step sizes with which each weight has the same effect.

    `inputs` has the second moments of the layer's inputs, and `reactions` how much the model's outputs react to each output of the
    layer. Errors in one column are corrected with the columns that follow, so what counts for a column is only the part of its input
    that they cannot replace: the diagonal of the Cholesky factor of the inverse."""

    def __init__(self, inputs, reactions, effect, damping):
        inputs = inputs + damping * inputs.diag().mean() * torch.eye(
            len(inputs), dtype=inputs.dtype
        )
        self.order = inputs.diag().argsort(descending=True)
        inverse = torch.cholesky_inverse(
            torch.linalg.cholesky(inputs[self.order][:, self.order])
        )
        self.factor = torch.linalg.cholesky(inverse, upper=True)
        # Rounding with a step of 1 has a mean squared error of 1/12, and the effect is half the squared error
        self.rows = on_grid((24 * effect / reactions).sqrt())
        self.columns = on_grid((1 / self.factor.diag() ** 2) ** -0.5)


def rounded(matrix, steps: Steps, price: float, block=48):
    """Rounds one column after the other and corrects the columns that follow (GPTQ). With `price`, integers that need more bits
    are avoided. Returns the integers and the sizes of the rows, which grow where the integers would be too large."""
    count = matrix.shape[1]
    rows, columns = steps.rows.numpy(), steps.columns.numpy()
    values = matrix[:, steps.order].numpy().astype(np.float32)
    most = MOST_IF_SMALL if matrix.numel() < SMALL else MOST
    grow = np.maximum(
        (abs(values) / (rows[:, None] * columns[None]) / (most - 1)).max(1), 1
    )
    rows = rows * 2 ** (np.ceil(4 * np.log2(grow)) / 4)
    # From here on, everything is in units of the steps
    values = values / (rows[:, None] * columns[None]).astype(np.float32)
    factor = steps.factor
    spread = (factor / factor.diag()[:, None]) * (columns[:, None] / columns[None])
    spread = spread.float().numpy()
    top = int(abs(values).max()) + 9
    counts = np.bincount(
        (np.round(values).astype(int) + top).ravel(), minlength=2 * top + 1
    )
    shares = counts + 0.05
    bits = np.float32(-np.log2(shares / shares.sum()) * price)
    values = np.asfortranarray(values)
    whole = np.zeros_like(values)
    errors = np.zeros((len(values), block), np.float32, order="F")
    for start in range(0, count, block):
        end = min(start + block, count)
        for k in range(start, end):
            exact = values[:, k]
            low = np.clip(np.floor(exact), -top + 1, top - 2)
            part, place = exact - low, low.astype(np.int32) + top
            is_up = (1 - part) ** 2 + bits[place + 1] < part * part + bits[place]
            best = np.where(is_up, low + 1, low)
            cost = (exact - best) ** 2 + bits[best.astype(np.int32) + top]
            best[exact * exact + bits[top] < cost] = 0
            whole[:, k] = best
            errors[:, k - start] = error = exact - best
            values[:, k + 1 : end] -= np.outer(error, spread[k, k + 1 : end])
        values[:, end:] -= errors[:, : end - start] @ spread[start:end, end:]
    back = steps.order.argsort()
    whole = torch.from_numpy(whole[:, back.numpy()]).double()
    return whole, torch.from_numpy(rows), steps.columns[back]


def bias_of(graph, uses, weights, node) -> str | None:
    """The bias that is added to the outputs of a layer, if nothing else uses it."""
    bias = None
    if node.op_type in ("Conv", "Gemm") and len(node.input) > 2:
        bias = node.input[2]
    elif node.op_type == "MatMul":
        after = uses.get(node.output[0], [])
        if len(after) == 1 and after[0].op_type == "Add":
            count = weights[node.input[1]].shape[1]
            fits = [
                i
                for i in after[0].input
                if i in weights and weights[i].shape == (count,)
            ]
            bias = next(iter(fits), None)
    return bias if bias is not None and len(uses[bias]) == 1 else None


def moments(places, matrix: str, vector: str):
    """The second moments and the mean of the inputs, from all layers that share a matrix. Half of the moments are weighted by how much
    the outputs react at the same position. Those fit better, but in effect they come from fewer inputs."""
    total = sum(float(p["G"].sum()) for p in places)
    if not total:
        return places[0]["H"].double(), places[0]["m"].double()

    def mean(plain: str):
        parts = (
            0.5 * p[plain + "w"].double() + 0.5 * p[plain].double() for p in places
        )
        return sum(float(p["G"].sum()) / total * part for p, part in zip(places, parts))

    return mean(matrix), mean(vector)


def round_layers(graph, weights, statistics, args):
    """Returns the integers and step sizes of each matrix, the corrected biases, and a report."""
    uses, layers = {}, {}
    for node in graph.node:
        for name in node.input:
            uses.setdefault(name, []).append(node)
    for layer in statistics["layers"]:
        layers.setdefault(layer["name"], []).append(layer)
    more = torch.load(args.more_inputs) if args.more_inputs else {}
    times = json.loads(args.layers.read_text()) if args.layers else {}
    new, biases, report = {}, {}, {}
    for name, places in layers.items():
        # Several layers can share a matrix
        kind = places[0]["op"]
        matrix = as_matrix(kind, torch.from_numpy(weights[name].copy())).double()
        reactions = sum(p["G"].double() for p in places)
        total = float(reactions.sum())
        inputs, middle = moments(places, "H", "m")
        if name in more:
            inputs, middle = (v.double() for v in more[name])
        # How well the model of the effect fits the squared gradients of the weights
        gradients = as_matrix(kind, statistics["F"][name]).double()
        fit = (
            float(gradients.sum() / (reactions.sum() * inputs.diag().sum()))
            if total
            else 1.0
        )
        bias = (
            bias_of(graph, uses, weights, uses[name][0]) if len(places) == 1 else None
        )
        if bias is not None:  # it takes the mean error, so that only the rest counts
            inputs = inputs - torch.outer(middle, middle)
        reactions = reactions * max(fit, 0.3)
        effect = args.effect * times.get(name, 1)
        seen = sum(p["n"] for p in places)
        is_fine = not total or (name not in more and seen < 4 * matrix.shape[1])
        if is_fine:  # too few inputs for the statistics: 8 bits
            reactions = torch.full(
                (len(matrix),), MOST**2 * 96 * args.effect / (matrix**2).amax()
            ).double()
            inputs = torch.eye(matrix.shape[1]).double()
        elif matrix.numel() <= 6000:
            effect /= 30  # costs nothing
        # Rows with few inputs move toward the mean
        prior = max(len(matrix) / places[0]["n"], 0.05)
        reactions_used = (reactions + prior * reactions.mean()) / (1 + prior)
        steps = Steps(inputs, reactions_used, effect, args.damping)
        whole, rows, columns = rounded(matrix, steps, args.price)
        error = matrix - whole * rows[:, None] * columns[None]
        if bias is not None:
            old = biases.get(bias, torch.from_numpy(weights[bias].copy()).double())
            biases[bias] = old + error @ middle
        predicted = (
            0.0
            if is_fine
            else 0.5 * float((reactions * ((error @ inputs) * error).sum(1)).sum())
        )
        new[name] = kind, whole, rows, columns
        report[name] = {
            "weights": matrix.numel(),
            "bits": round(entropy(whole), 3),
            "effect": float(f"{predicted:.4g}"),
            "error": round(float((error**2).sum() / (matrix**2).sum()), 5),
        }
    return new, {name: v.numpy() for name, v in biases.items()}, report


def unpacking(name: str, shape, kind: str, whole, rows, columns):
    """The tensors and nodes that make the weights again, with Cast, Mul and Add only."""
    whole = whole.numpy().astype(np.int32)
    rows, columns = (v.numpy().astype(np.float32) for v in (rows, columns))
    if kind == "Conv":
        whole = whole.reshape(shape)
        first, second = rows.reshape(-1, 1, 1, 1), columns.reshape(1, *shape[1:])
    elif kind == "Gemm":
        first, second = rows[:, None], columns[None]
    else:
        whole, first, second = whole.T, columns[:, None], rows[None]
    tensors, nodes = {".a": first, ".b": second}, []
    if abs(whole).max() <= MOST:
        tensors[".q"] = whole.astype(np.int8)
        nodes.append(helper.make_node("Cast", [name + ".q"], [name + ".c"], to=FULL))
    else:  # 128 times the first number, plus the second
        high = np.round(whole / 128).astype(np.int8)
        tensors |= {
            ".q": (whole - 128 * high.astype(np.int32)).astype(np.int8),
            ".p": high,
        }
        nodes += [
            helper.make_node("Cast", [name + ".q"], [name + ".lo"], to=FULL),
            helper.make_node("Cast", [name + ".p"], [name + ".hi"], to=FULL),
            helper.make_node("Mul", [name + ".hi", "many"], [name + ".up"]),
            helper.make_node("Add", [name + ".up", name + ".lo"], [name + ".c"]),
        ]
    nodes += [
        helper.make_node("Mul", [name + ".c", name + ".a"], [name + ".d"]),
        helper.make_node("Mul", [name + ".d", name + ".b"], [name]),
    ]
    return [stored(name + end, v) for end, v in tensors.items()], nodes


def stored(name: str, values: np.ndarray) -> TensorProto:
    return numpy_helper.from_array(np.ascontiguousarray(values), name)


def in_8_bits(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Integers, and one step size for each channel of a convolution or each column of a matrix."""
    axis = 0 if values.ndim == 4 else 1
    others = tuple(k for k in range(values.ndim) if k != axis)
    size = np.maximum(abs(values).max(others, keepdims=True) / MOST, 1e-12)
    size = np.exp2(np.ceil(4 * np.log2(size.astype(np.float32))) / 4).astype(np.float32)
    return np.round(values / size).astype(np.int8), size


def unfold(graph) -> None:
    """Makes weights of the large tensors that are constants in the graph."""
    for node in list(graph.node):
        if node.op_type == "Constant" and node.attribute[0].name == "value":
            tensor = node.attribute[0].t
            if np.prod(tensor.dims) >= LARGE:
                tensor.name = node.output[0]
                graph.initializer.append(tensor)
                graph.node.remove(node)


def pack(model: onnx.ModelProto, new: dict, biases: dict) -> None:
    graph = model.graph
    tensors, nodes = [stored("many", np.float32([128]))] if new else [], []
    for tensor in graph.initializer:
        name, values = tensor.name, numpy_helper.to_array(tensor)
        is_full = tensor.data_type == TensorProto.FLOAT
        if name in new:
            more_tensors, more_nodes = unpacking(name, values.shape, *new[name])
            tensors += more_tensors
            nodes += more_nodes
        elif name in biases or (is_full and values.ndim == 1 and values.size >= 64):
            half = biases.get(name, values).astype(np.float16)
            tensors.append(stored(name + ".h", half))
            nodes.append(helper.make_node("Cast", [name + ".h"], [name], to=FULL))
        # The detector's boxes start from its anchors, so they stay exact
        elif (
            is_full
            and values.ndim > 1
            and values.size >= LARGE
            and not name.endswith("anchors")
        ):
            whole, size = in_8_bits(values)
            tensors += [stored(name + ".q", whole), stored(name + ".a", size)]
            nodes += [
                helper.make_node("Cast", [name + ".q"], [name + ".c"], to=FULL),
                helper.make_node("Mul", [name + ".c", name + ".a"], [name]),
            ]
        else:
            tensors.append(tensor)
    nodes += graph.node
    # Protocol Buffers empties messages that are deleted from a list, also those that are still in use
    nodes, tensors = (
        [type(m).FromString(m.SerializeToString()) for m in part]
        for part in (nodes, tensors)
    )
    del graph.initializer[:], graph.node[:]
    graph.initializer.extend(tensors)
    graph.node.extend(nodes)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--statistics", type=Path, help="from collect.py")
    parser.add_argument("--effect", type=float, help="of each weight, in nats")
    parser.add_argument("--damping", type=float, default=0.1, help="for the statistics")
    parser.add_argument("--price", type=float, default=0.08, help="of a bit")
    parser.add_argument("--layers", type=Path, help="factors from layers.py")
    parser.add_argument("--more-inputs", type=Path, help="from inputs.py")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = onnx.load(args.model)
    unfold(model.graph)
    new, biases = {}, {}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.statistics:
        weights = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
        statistics = torch.load(args.statistics)
        new, biases, report = round_layers(model.graph, weights, statistics, args)
        args.out.with_suffix(".json").write_text(json.dumps(report, indent=1) + "\n")
        total = sum(layer["effect"] for layer in report.values())
        print(f"predicted effect: {total:.4g} nats for each photo")
    pack(model, new, biases)
    onnx.save(model, args.out)
    content = args.out.read_bytes()
    print(
        f"{args.out.name}: {len(content):_} bytes, {len(packed(content)):_} compressed"
    )


if __name__ == "__main__":
    main()
