#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "onnx>=1.19"]
# ///
"""Reduce the size of an ONNX model by storing its weights with 8 or 16 bits, or some with 5.

    tools/shrink.py model.onnx --bits 8 --out model-small.onnx

ONNX Runtime converts the weights back to 32 bits when it loads the file, so the model is as fast as before. With 8 bits,
each row or column of a matrix (or each channel of a convolution) has its own scale. The script uses rows or columns,
depending on which results in the smaller error. Small tensors are not changed.

With --most, the file has at most that many megabytes. The names inside the graph become short, and if that is not enough, the
large tensors that change the least get about 5 bits: three weights, each with one of 39 values, share two bytes.

With --levels, the rows or columns are rounded to fewer different values, so that the file becomes smaller when a web server
compresses it with gzip. The number is the root mean square of a row in rounding steps. It is about 28 without the option, and
6 to 8 usually change the results very little.

The output of the model changes slightly, so evaluate the result before you use it.
"""

import argparse
import gzip
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

LARGE = 16384  # weights of a tensor that is worth the nodes that unpack it
SHARES = np.linspace(0.4, 1, 25)
TABLE = "digits of three"


def widen(model: onnx.ModelProto) -> None:
    """Converts weights that are stored as 16-bit floats back to 32 bits."""
    half = {
        t.name: t for t in model.graph.initializer if t.data_type == TensorProto.FLOAT16
    }
    for node in list(model.graph.node):
        if node.op_type == "Cast" and node.input[0] in half:
            tensor = half.pop(node.input[0])
            values = numpy_helper.to_array(tensor).astype(np.float32)
            model.graph.initializer.remove(tensor)
            model.graph.initializer.append(
                numpy_helper.from_array(values, node.output[0])
            )
            model.graph.node.remove(node)


def unfold(model: onnx.ModelProto) -> None:
    """Makes initializers of the large tensors that are constants in the graph."""
    for node in list(model.graph.node):
        if node.op_type == "Constant" and node.attribute[0].name == "value":
            tensor = node.attribute[0].t
            if np.prod(tensor.dims) >= 1024:
                tensor.name = node.output[0]
                model.graph.initializer.append(tensor)
                model.graph.node.remove(node)


def steadiest(model: onnx.ModelProto, bytes: float, keep: tuple[str, ...]) -> set[str]:
    """The large tensors that change the least with 5 bits, enough of them to save so many bytes."""
    errors = {}
    for tensor in model.graph.initializer:
        large = np.prod(tensor.dims) >= LARGE and len(tensor.dims) > 1
        if large and tensor.data_type == TensorProto.FLOAT and not tensor.name.endswith(keep):  # fmt: skip
            values = numpy_helper.to_array(tensor)
            whole, scale = rounded(values, 19, SHARES)
            error = np.square(whole * scale - values).sum() / np.square(values).sum()
            errors[tensor.name] = error, values.size / 3 - 500  # less the new nodes
    chosen = set()
    for name, (_, saved) in sorted(errors.items(), key=lambda e: e[1]):
        if bytes > 0:
            chosen.add(name)
            bytes -= saved
    return chosen


def shrink(
    model: onnx.ModelProto,
    bits: int,
    levels: float | None = None,
    keep: tuple[str, ...] = (),
    fewer=frozenset(),
) -> None:
    tensors, nodes = table() if fewer else ([], [])
    for tensor in model.graph.initializer:
        small = np.prod(tensor.dims) < 1024
        if small or tensor.data_type != TensorProto.FLOAT or tensor.name.endswith(keep):
            tensors.append(tensor)
            continue
        name, values = tensor.name, numpy_helper.to_array(tensor)
        if bits == 16 or values.ndim < 2:
            whole, scale = values.astype(np.float16), None
        elif name in fewer:
            more_tensors, more_nodes = in_thirds(name, values)
            tensors += more_tensors
            nodes += more_nodes
            continue
        else:
            whole, scale = in_8_bits(values, levels)
        tensors.append(numpy_helper.from_array(whole, name + ".small"))
        wide = name if scale is None else name + ".wide"
        nodes.append(
            helper.make_node("Cast", [name + ".small"], [wide], to=TensorProto.FLOAT)
        )
        if scale is not None:
            tensors.append(numpy_helper.from_array(scale, name + ".scale"))
            nodes.append(helper.make_node("Mul", [wide, name + ".scale"], [name]))
    nodes += model.graph.node
    del model.graph.initializer[:], model.graph.node[:]
    model.graph.initializer.extend(tensors)
    model.graph.node.extend(nodes)


def in_8_bits(
    values: np.ndarray, levels: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    whole, scale = rounded(values, 127, (1,), levels)
    return whole.astype(np.int8), scale


def in_thirds(name: str, values: np.ndarray) -> tuple[list, list]:
    """Three weights in two bytes: the digits of a number with the base 40, which TABLE translates.

    The two bytes are in different tensors. ONNX Runtime Web 1.31 can't open a model with UINT16 weights with WebGPU, because it
    has no conversion to INT32."""
    whole, scale = rounded(values, 19, SHARES)
    rows = whole.reshape(len(whole), -1) + 19
    padded = np.pad(rows, ((0, 0), (0, -rows.shape[1] % 3))).reshape(len(rows), -1, 3)
    numbers = padded @ [1600, 40, 1]
    parts = {
        f"{name}.high": (numbers >> 8).astype(np.uint8),
        f"{name}.low": (numbers & 255).astype(np.uint8),
        f"{name}.scale": scale,
        f"{name}.row": np.int64([len(rows), -1]),
        f"{name}.end": np.int64([rows.shape[1]]),
        f"{name}.shape": np.int64(values.shape),
    }
    steps = [
        ("Mul", [f"{TABLE}.byte"]),
        ("Add", [f"{name}.low.wide"]),
        ("Gather", [TABLE]),
        ("Reshape", [f"{name}.row"]),
        ("Slice", [f"{TABLE}.start", f"{name}.end", f"{TABLE}.axis"]),
        ("Reshape", [f"{name}.shape"]),
        ("Mul", [f"{name}.scale"]),
    ]
    if values.ndim == 2:
        del steps[5], parts[f"{name}.shape"]
    nodes = [
        helper.make_node("Cast", [part], [f"{part}.wide"], to=TensorProto.INT32)
        for part in (f"{name}.high", f"{name}.low")
    ]
    last = f"{name}.high.wide"
    for k, (kind, given) in enumerate(steps, 1):
        given = [*given, last] if kind == "Gather" else [last, *given]
        last = name if k == len(steps) else f"{name}.{k}"
        nodes.append(helper.make_node(kind, given, [last]))
    return [numpy_helper.from_array(v, k) for k, v in parts.items()], nodes


def table() -> tuple[list, list]:
    """The three values of each number below 40 x 40 x 40."""
    values = np.arange(40, dtype=np.float32) - 19
    parts = {f"{TABLE}.start": np.int64([0]), f"{TABLE}.axis": np.int64([1])}
    parts[f"{TABLE}.byte"] = np.int32(256)
    parts |= {f"{TABLE}.all": np.int64([40, 40, 40, 1]), f"{TABLE}.flat": np.int64([64000, 3])}  # fmt: skip
    nodes = []
    for k in range(3):
        shape = [40 if axis == k else 1 for axis in range(4)]
        parts[f"{TABLE}.{k}"] = values.reshape(shape)
        nodes.append(helper.make_node("Expand", [f"{TABLE}.{k}", f"{TABLE}.all"], [f"{TABLE}.digit.{k}"]))  # fmt: skip
    digits = [f"{TABLE}.digit.{k}" for k in range(3)]
    nodes.append(helper.make_node("Concat", digits, [f"{TABLE}.digits"], axis=3))
    nodes.append(helper.make_node("Reshape", [f"{TABLE}.digits", f"{TABLE}.flat"], [TABLE]))  # fmt: skip
    return [numpy_helper.from_array(v, k) for k, v in parts.items()], nodes


def rename(model: onnx.ModelProto) -> None:
    """Gives the values inside the graph short names, and the nodes none."""
    graph = model.graph
    names = {v.name: v.name for v in [*graph.input, *graph.output]} | {"": ""}
    for tensor in graph.initializer:
        tensor.name = names.setdefault(tensor.name, f"{len(names):x}")
    for node in graph.node:
        node.ClearField("name")
        for field in (node.input, node.output):
            short = [names.setdefault(v, f"{len(names):x}") for v in field]
            del field[:]
            field.extend(short)
    del graph.value_info[:]


def rounded(
    values: np.ndarray, most: int, shares, levels: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Integers from -most to most, and the scale of each row or column. The largest integer stands for the
    share of the largest weight that gives the smallest error; larger weights are cut off."""
    tries = []
    for axis in (0, 1):
        others = tuple(k for k in range(values.ndim) if k != axis)
        largest = np.maximum(abs(values).max(others, keepdims=True), 1e-12)
        size = np.sqrt(np.square(values).mean(others, keepdims=True))
        finest = size / levels if levels else 0
        best = least = None
        for share in shares:
            scale = np.maximum(largest * share / most, finest).astype(np.float32)
            whole = np.round(values / scale).clip(-most, most)
            error = np.square(whole * scale - values).sum(others, keepdims=True)
            if best is None:
                best, least = scale, error
            else:
                best = np.where(error < least, scale, best)
                least = np.minimum(error, least)
        whole = np.round(values / best).clip(-most, most).astype(np.int32)
        tries.append((least.sum(), whole, best))
    _, whole, scale = min(tries, key=lambda t: t[0])
    return whole, scale


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model", type=Path)
    parser.add_argument("--bits", type=int, choices=(8, 16), default=8)
    parser.add_argument(
        "--levels", type=float, help="round 8-bit weights more coarsely, for gzip"
    )
    parser.add_argument("--most", type=float, help="megabytes of the file")
    parser.add_argument(
        "--keep",
        nargs="+",
        default=[],
        help="ends of the names of tensors that stay as they are, such as positions",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    model = onnx.load(args.model)
    widen(model)
    unfold(model)
    keep, small = tuple(args.keep), onnx.ModelProto()
    small.CopyFrom(model)
    shrink(small, args.bits, args.levels, keep)
    if args.most:
        rename(small)
    if args.most and (over := small.ByteSize() - args.most * 1e6) > 0:
        fewer = steadiest(model, over, keep)
        shrink(small := model, args.bits, args.levels, keep, fewer)
        rename(small)
        print(len(fewer), "tensors with 5 bits")
    onnx.save(small, args.out)
    before, after = (path.stat().st_size / 1e6 for path in (args.model, args.out))
    packed = len(gzip.compress(args.out.read_bytes(), 6)) / 1e6
    print(f"{before:.1f} MB to {after:.1f} MB, {packed:.1f} MB with gzip")


if __name__ == "__main__":
    main()
