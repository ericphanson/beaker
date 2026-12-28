#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "onnx>=1.19"]
# ///
"""Reduce the size of an ONNX model by storing its weights with 8 or 16 bits, or some with 6.

    tools/shrink.py model.onnx --bits 8 --out model-small.onnx

ONNX Runtime converts the weights back to 32 bits when it loads the file, so the model is as fast as before. With 8 bits,
each row or column of a matrix (or each channel of a convolution) has its own scale. The script uses rows or columns,
depending on which results in the smaller error. Small tensors are not changed. If the file must not be larger than --most
megabytes, some of the large tensors get 6 bits, those first that change the least: five weights, each with one of 83
values, share 32 bits.

The output of the model changes slightly, so evaluate the result before you use it.
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

LARGE = 16384  # weights of a tensor that is worth the nodes that unpack it
SHARES = np.linspace(0.4, 1, 25)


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
    """The large tensors that change the least with 6 bits, enough of them to save so many bytes."""
    errors = {}
    for tensor in model.graph.initializer:
        large = np.prod(tensor.dims) >= LARGE and len(tensor.dims) > 1
        if large and tensor.data_type == TensorProto.FLOAT and not tensor.name.endswith(keep):  # fmt: skip
            values = numpy_helper.to_array(tensor)
            whole, scale = rounded(values, 41, SHARES)
            error = np.square(whole * scale - values).sum() / np.square(values).sum()
            errors[tensor.name] = error, values.size * 0.2 - 700  # less the new nodes
    chosen = set()
    for name, (_, saved) in sorted(errors.items(), key=lambda e: e[1]):
        if bytes > 0:
            chosen.add(name)
            bytes -= saved
    return chosen


def shrink(
    model: onnx.ModelProto, bits: int, keep: tuple[str, ...] = (), fewer=frozenset()
) -> None:
    tensors, nodes = [], []
    for tensor in model.graph.initializer:
        small = np.prod(tensor.dims) < 1024
        if small or tensor.data_type != TensorProto.FLOAT or tensor.name.endswith(keep):
            tensors.append(tensor)
            continue
        name, values = tensor.name, numpy_helper.to_array(tensor)
        if bits == 16 or values.ndim < 2:
            whole, scale = values.astype(np.float16), None
        elif name in fewer:
            more_tensors, more_nodes = in_fifths(name, values)
            tensors += more_tensors
            nodes += more_nodes
            continue
        else:
            whole, scale = in_8_bits(values)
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


def in_8_bits(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    whole, scale = rounded(values, 127, (1,))
    return whole.astype(np.int8), scale


def in_fifths(name: str, values: np.ndarray) -> tuple[list, list]:
    """Five weights in 32 bits: the digits of a number with the base 84."""
    whole, scale = rounded(values, 41, SHARES)
    places = 84 ** np.arange(4, -1, -1, dtype=np.int64)
    digits = np.pad(whole.ravel() + 41, (0, -values.size % 5)).reshape(-1, 5)
    packed = (digits @ places).astype(np.uint32)[:, None]
    names = [f"{name}.{k}" for k in ("small", "whole", "shifted", "digits", "flat")]
    small, long, shifted, digit, flat = names
    parts = {
        small: packed,
        f"{name}.scale": scale,
        f"{name}.places": places,
        f"{name}.base": np.int64([84]),
        f"{name}.shape": np.int64(values.shape),
        f"{name}.zero": np.float32([41]),
    }
    nodes = [
        helper.make_node("Cast", [small], [long], to=TensorProto.INT64),
        helper.make_node("Div", [long, f"{name}.places"], [shifted]),
        helper.make_node("Mod", [shifted, f"{name}.base"], [digit]),
        helper.make_node("Cast", [digit], [flat], to=TensorProto.FLOAT),
    ]
    if values.size % 5:
        parts |= {
            f"{name}.{k}": np.int64([v])
            for k, v in (("start", 0), ("end", values.size))
        }
        parts[f"{name}.row"] = np.int64([-1])
        nodes += [
            helper.make_node("Reshape", [flat, f"{name}.row"], [f"{name}.long"]),
            helper.make_node(
                "Slice",
                [f"{name}.long", f"{name}.start", f"{name}.end"],
                [f"{name}.cut"],
            ),
        ]
        flat = f"{name}.cut"
    nodes += [
        helper.make_node("Reshape", [flat, f"{name}.shape"], [f"{name}.shaped"]),
        helper.make_node("Sub", [f"{name}.shaped", f"{name}.zero"], [f"{name}.wide"]),
        helper.make_node("Mul", [f"{name}.wide", f"{name}.scale"], [name]),
    ]
    return [numpy_helper.from_array(v, k) for k, v in parts.items()], nodes


def rounded(values: np.ndarray, most: int, shares) -> tuple[np.ndarray, np.ndarray]:
    """Integers from -most to most, and the scale of each row or column. The largest integer stands for the
    share of the largest weight that gives the smallest error; larger weights are cut off."""
    tries = []
    for axis in (0, 1):
        others = tuple(k for k in range(values.ndim) if k != axis)
        largest = np.maximum(abs(values).max(others, keepdims=True), 1e-12)
        best = least = None
        for share in shares:
            scale = (largest * share / most).astype(np.float32)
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
    shrink(small, args.bits, keep)
    if args.most and (over := small.ByteSize() - args.most * 1e6) > 0:
        fewer = steadiest(model, over, keep)
        shrink(small := model, args.bits, keep, fewer)
        print(len(fewer), "tensors with 6 bits")
    onnx.save(small, args.out)
    before, after = (path.stat().st_size / 1e6 for path in (args.model, args.out))
    print(f"{before:.1f} MB to {after:.1f} MB")


if __name__ == "__main__":
    main()
