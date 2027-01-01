#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["numpy==2.5.2", "onnx==1.24.0", "onnxruntime==1.32.0", "pillow==12.2.0", "zstandard==0.25.0"]
# ///
"""Converts beaker's models for the engine: convert.py DIR MODEL.onnx ...

An add-on (tools/add_on.py) comes after its base, and its file does not repeat the weights of that one.

DIR has the output of build.sh. For each model, it gets a file whose name changes with its content, and an entry in models.json. The
script runs the result in Node and fails if the outputs differ from those of ONNX Runtime, or if the model has a step that the engine
does not know.

All sizes in beaker's models are known in advance, so this script does everything that does not depend on the photo: it computes
what is constant, merges operators, chooses the order of the numbers in the memory, and gives each array its place. The engine
only has to follow the list of steps.

Reshape, Transpose, Slice and so on take no step: they are another view of the same numbers (`View`). Photos have their channels
last, so that a convolution is a matrix product with one row for each pixel.
"""

import hashlib
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import zstandard
from inputs import base_of, inputs_for, load, session_for, write
from onnx import helper, numpy_helper

MAGIC = 0x31424B42
HERE = Path(__file__).resolve().parent
PHOTO = HERE.parent / "example.jpg"
LIMIT = 5e-4  # How much an output may differ, as a part of the largest one
NOTHING = 0xFFFFFFFF
INFINITY = float("inf")
COLUMNS = 16  # of a strip, see src/product.rs
MOST = 127 * 128 + 63  # The largest weight, which is stored as two numbers with 8 bits
DEPTH = 384  # The most rows of a strip, see src/product.rs

# The attributes of each operator, with the values that the engine knows. ANY is for those that the converter reads or checks, and for
# those that change nothing here.
ANY = None
POOL = {
    **dict.fromkeys(("ceil_mode", "dilations", "kernel_shape", "pads", "strides")),
    "auto_pad": [b"NOTSET"],
}
REDUCE = {"axes": ANY, "keepdims": ANY, "noop_with_empty_axes": [0]}
ACCEPTED = {
    "AveragePool": {**POOL, "count_include_pad": ANY},
    "BatchNormalization": {"epsilon": ANY, "momentum": ANY, "training_mode": [0]},
    "Cast": {"to": [onnx.TensorProto.FLOAT]},
    "Concat": {"axis": ANY},
    "Conv": {
        **dict.fromkeys(("dilations", "group", "kernel_shape", "pads", "strides")),
        "auto_pad": [b"NOTSET"],
    },
    "DepthToSpace": {"blocksize": ANY, "mode": ANY},
    "Flatten": {"axis": ANY},
    "Gather": {"axis": ANY},
    "GatherElements": {"axis": ANY},
    "Gemm": {"alpha": [1.0], "beta": [1.0], "transA": [0], "transB": ANY},
    "GridSample": {
        "align_corners": [0],
        "mode": [b"bilinear", b"linear"],
        "padding_mode": [b"zeros"],
    },
    "LayerNormalization": {"axis": [-1], "epsilon": ANY, "stash_type": ANY},
    "MaxPool": {**POOL, "storage_order": [0]},
    "Pad": {"mode": [b"constant"]},
    "ReduceMax": REDUCE,
    "ReduceMean": REDUCE,
    "ReduceSum": REDUCE,
    "Reshape": {"allowzero": ANY},
    "Resize": {
        "coordinate_transformation_mode": ANY,
        "cubic_coeff_a": ANY,
        "mode": [b"linear", b"nearest"],
        "nearest_mode": [b"floor"],
    },
    "Softmax": {"axis": ANY},
    "Split": {"axis": ANY, "num_outputs": ANY},
    "TopK": {"axis": ANY, "largest": [1], "sorted": ANY},
    "Transpose": {"perm": ANY},
}


@dataclass(eq=False)
class Buffer:
    """Numbers in the memory of the engine."""

    size: int
    value: np.ndarray | None = None  # of a constant
    pinned: bool = False  # inputs and outputs, which are not shared
    first: int = -1  # the first and last step that use it
    last: int = -1
    place: int = -1


@dataclass
class View:
    """An array in a buffer: its shape, and how far apart the numbers are in each dimension."""

    buffer: Buffer
    shape: tuple
    steps: tuple
    offset: int = 0

    def permuted(self, order):
        return replace(
            self,
            shape=tuple(self.shape[i] for i in order),
            steps=tuple(self.steps[i] for i in order),
        )

    def sliced(self, axis, start, count, step=1):
        shape, steps = list(self.shape), list(self.steps)
        offset = self.offset + start * steps[axis]
        shape[axis], steps[axis] = count, steps[axis] * step
        return View(self.buffer, tuple(shape), tuple(steps), offset)

    def expanded(self, shape):
        """The view with more dimensions in front, and with repeated numbers."""
        missing = len(shape) - len(self.shape)
        old = (1,) * missing + self.shape
        steps = (0,) * missing + self.steps
        steps = tuple(0 if a == 1 else s for a, s in zip(old, steps))
        return replace(self, shape=tuple(shape), steps=steps)

    def reshaped(self, shape):
        """The view with another shape, or None if the numbers would have to move."""
        old = [(n, s) for n, s in zip(self.shape, self.steps) if n != 1]
        merged = []
        for n, s in old:
            if merged and merged[-1][1] == n * s:
                merged[-1] = (merged[-1][0] * n, s)
            else:
                merged.append((n, s))
        steps, k, left = [], len(merged) - 1, None
        for n in reversed(shape):
            if n == 1:
                steps.append(0)
                continue
            if left is None or left[0] == 1:
                if k < 0:
                    return None
                left, k = merged[k], k - 1
            if left[0] % n:
                return None
            steps.append(left[1])
            left = (left[0] // n, left[1] * n)
        return replace(self, shape=tuple(shape), steps=tuple(reversed(steps)))

    @property
    def order(self):
        """The dimensions, the one with the largest steps first."""
        large = [
            (-s if n > 1 else 0, i)
            for i, (n, s) in enumerate(zip(self.shape, self.steps))
        ]
        known = sorted(i for i in large if i[0])
        # Dimensions of one number stay next to where they were
        order = [i for _, i in known]
        for i in range(len(self.shape)):
            if i not in order:
                order.insert(i if i <= len(order) else len(order), i)
        return tuple(order)


def steps_for(shape, order):
    steps, size = [0] * len(shape), 1
    for i in reversed(order):
        steps[i] = size
        size *= shape[i]
    return tuple(steps)


def merge_dimensions(shape, all_steps, most=4):
    """Fewer dimensions with the same numbers, exactly `most` in the end. The last one has the smallest steps in the output."""
    order = sorted(range(len(shape)), key=lambda i: -(all_steps[-1][i] or INFINITY))
    merged = []
    for i in order:
        n, steps = shape[i], [s[i] for s in all_steps]
        if n == 1:
            continue
        if merged and all(a == n * b for a, b in zip(merged[-1][1], steps)):
            merged[-1] = (merged[-1][0] * n, steps)
        else:
            merged.append((n, steps))
    assert len(merged) <= most, f"{len(merged)} dimensions"
    merged = [(1, [0] * len(all_steps))] * (most - len(merged)) + merged
    return [n for n, _ in merged], [
        [s[k] for _, s in merged] for k in range(len(all_steps))
    ]


@dataclass
class After:
    """What happens to a product: + bias, * scale, and a function."""

    kind: int = 0
    low: float = -INFINITY
    high: float = INFINITY

    def words(self):
        return [self.kind, np.float32(self.low), np.float32(self.high)]


@dataclass
class Node:
    kind: str
    inputs: list
    outputs: list
    attributes: dict = field(default_factory=dict)


class Converter:
    def __init__(self, model, base=None):
        self.steps, self.constants = [], []
        # An add-on starts with the weights of its base, which are not in its file
        self.weights = dict(base.weights) if base else {}
        self.known = sum(map(len, self.weights))
        self.views, self.concats, self.frames, self.done = {}, {}, {}, set()
        # Beaker compares the numbers in `beaker.check` only with the outputs of a GPU, but it refuses a species model without it
        self.metadata = {
            p.key: "" if p.key.endswith(".check") else p.value
            for p in model.metadata_props
        }
        self.load(model)
        self.find_weights()
        self.simplify()

    # Reading the model

    def load(self, model):
        # Before this version, some operators had their numbers in attributes, or other defaults
        assert all(o.version >= 13 for o in model.opset_import if not o.domain)
        graph = model.graph
        self.values = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
        self.inputs = [i.name for i in graph.input if i.name not in self.values]
        self.outputs = [o.name for o in graph.output]
        self.nodes = [
            Node(
                n.op_type,
                list(n.input),
                list(n.output),
                {a.name: helper.get_attribute_value(a) for a in n.attribute},
            )
            for n in graph.node
        ]
        # One run finds all shapes, and the values of what does not depend on the inputs
        wanted = [
            o for n in self.nodes for o in n.outputs if o and o not in self.outputs
        ]
        graph.output.extend(
            helper.make_empty_tensor_value_info(name) for name in wanted
        )
        options = onnxruntime.SessionOptions()
        options.graph_optimization_level = (
            onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
        )
        options.log_severity_level = 3
        options.intra_op_num_threads = 2
        session = onnxruntime.InferenceSession(
            model.SerializeToString(), options, providers=["CPUExecutionProvider"]
        )
        feeds = {
            i.name: np.full(i.shape, 0.5, np.float32) for i in session.get_inputs()
        }
        names = [o.name for o in session.get_outputs()]
        self.shapes = {name: value.shape for name, value in feeds.items()}
        self.whole = set()  # Arrays of whole numbers
        constant = set(self.values) | {""}
        for node in self.nodes:
            if node.kind == "Shape" or all(i in constant for i in node.inputs):
                constant.update(node.outputs)
        for name, value in zip(names, session.run(names, feeds)):
            self.shapes[name] = value.shape
            if value.dtype.kind in "iu":
                self.whole.add(name)
            if name in constant:
                self.values[name] = value

    def find_weights(self):
        """Finds the whole numbers that constants were made from, and what they were multiplied with."""
        self.rounded = {}
        for node in self.nodes:
            if not all(i in self.values for i in node.inputs):
                continue
            if node.kind == "Identity" and node.inputs[0] in self.rounded:
                self.rounded[node.outputs[0]] = self.rounded[node.inputs[0]]
            if node.kind != "Mul":
                continue
            for a, b in (node.inputs, node.inputs[::-1]):
                values, factor = self.values[a], self.values[b].astype(np.float64)
                if values.shape != self.shapes[node.outputs[0]]:
                    continue
                if a in self.rounded:
                    whole, factors = self.rounded[a]
                    self.rounded[node.outputs[0]] = whole, [*factors, factor]
                elif (
                    values.size > 256
                    and np.abs(values).max() <= MOST
                    and np.array_equal(values, np.round(values))
                ):
                    self.rounded[node.outputs[0]] = values.astype(int), [factor]

    # Simplifying the graph

    def use(self):
        users = defaultdict(list)
        for node in self.nodes:
            for name in node.inputs:
                users[name].append(node)
        return users

    def single_user(self, name, kind):
        users = self.users[name]
        is_used_once = (
            len(users) == 1
            and name not in self.outputs
            and users[0].inputs.count(name) == 1
        )
        return users[0] if is_used_once and users[0].kind == kind else None

    def scalar(self, name):
        value = self.values.get(name)
        return (
            float(value.reshape(-1)[0])
            if value is not None and value.size == 1
            else None
        )

    def simplify(self):
        needed, nodes = set(self.outputs), []
        for node in reversed(self.nodes):
            is_constant = all(o in self.values for o in node.outputs if o)
            if not is_constant and any(o in needed for o in node.outputs):
                needed.update(node.inputs)
                nodes.append(node)
        self.nodes = nodes[::-1]
        for node in self.nodes:
            self.check(node)
        by_output = {o: n for n in self.nodes for o in n.outputs}
        # A cast between kinds of numbers changes nothing here, because the engine has only one kind
        for node in self.nodes:
            node.inputs = [self.original(i, by_output) for i in node.inputs]
        self.outputs_of = {
            name: self.original(name, by_output) for name in self.outputs
        }
        self.users = self.use()
        for node in self.nodes:
            if node.kind == "MatMul" and not any(i in self.values for i in node.inputs):
                factor = 1.0
                for k in (0, 1):
                    before = by_output.get(node.inputs[k])
                    while (
                        before
                        and before.kind == "Mul"
                        and len(self.users[before.outputs[0]]) == 1
                    ):
                        scalars = [self.scalar(i) for i in before.inputs]
                        if scalars.count(None) != 1:
                            break
                        factor *= scalars[scalars[0] is None]
                        node.inputs[k] = before.inputs[scalars[0] is not None]
                        before.kind = "Nothing"
                        before = by_output.get(node.inputs[k])
                node.attributes["factor"] = factor
        self.nodes = [
            n for n in self.nodes if n.kind not in ("Nothing", "Cast", "Identity")
        ]
        self.users = self.use()

    def check(self, node):
        """Stops at an attribute that would be ignored although it changes the result"""
        problem = None
        for name, value in node.attributes.items():
            accepted = ACCEPTED.get(node.kind, {}).get(name, [])
            if accepted is not ANY and value not in accepted:
                problem = f"{name} = {value}"
        if node.kind == "Div" and node.outputs[0] in self.whole:
            problem = "whole numbers"
        if problem and (hasattr(self, node.kind) or node.kind == "Cast"):
            raise NotImplementedError(
                f"the engine does not know the operator {node.kind} with {problem}, which makes {node.outputs[0]}"
            )

    @staticmethod
    def original(name, by_output):
        while name in by_output and by_output[name].kind in ("Identity", "Cast"):
            name = by_output[name].inputs[0]
        return name

    # Memory

    def constant(self, value):
        value = np.ascontiguousarray(value, dtype=np.float32)
        for buffer in self.constants:
            if buffer.value.shape == value.shape and np.array_equal(
                buffer.value, value
            ):
                return buffer
        self.constants.append(Buffer(value.size, value))
        return self.constants[-1]

    def view(self, name):
        if name in self.views:
            return self.views[name]
        value = self.values[name]
        whole, factors = self.rounded.get(name, (None, []))
        if (
            len(factors) == 1
            and np.abs(whole).max() <= 127
            and sum(n > 1 for n in factors[0].shape) <= 1
        ):
            # Unpacked in each run, which is quick, to keep the file small
            output, [factors] = self.new(value.shape), factors
            axis = next(
                (
                    i
                    for i, n in enumerate(factors.shape, value.ndim - factors.ndim)
                    if n > 1
                ),
                0,
            )
            size = [
                int(np.prod(value.shape[:axis])),
                value.shape[axis],
                int(np.prod(value.shape[axis + 1 :])),
            ]
            self.step(
                7,
                self.add_weights(whole),
                output,
                size,
                View(self.constant(factors), (), ()),
                int(factors.size > 1),
            )
        else:
            buffer = self.constant(value)
            output = View(
                buffer, value.shape, steps_for(value.shape, range(value.ndim))
            )
        self.views[name] = output
        return output

    def new(self, shape, order=None):
        shape = tuple(int(n) for n in shape)
        return View(
            Buffer(int(np.prod(shape))),
            shape,
            steps_for(shape, order or range(len(shape))),
        )

    def add_weights(self, values):
        assert np.abs(values).max() <= 127
        content = np.ascontiguousarray(values, dtype=np.int8).tobytes()
        # Two layers of the detector have the same weights
        return self.weights.setdefault(content, sum(map(len, self.weights)))

    def step(self, *words):
        """Adds a step. Words are numbers, lists of them, views and buffers."""
        number, flat = len(self.steps), []
        for word in words:
            for w in word if isinstance(word, (list, tuple)) else [word]:
                if isinstance(w, View) and w.buffer.value is None:
                    w.buffer.first = number if w.buffer.first < 0 else w.buffer.first
                    w.buffer.last = number
                flat.append(w)
        self.steps.append(flat)

    def copy(self, source, target):
        size, steps = merge_dimensions(source.shape, [source.steps, target.steps])
        self.step(1, size, source, target, *steps)
        return target

    def contiguous(self, view, order=None):
        """The view, or a copy if there are gaps between its numbers or if they are in another order."""
        order = order or range(len(view.shape))
        wanted = steps_for(view.shape, order)
        if all(n == 1 or a == b for n, a, b in zip(view.shape, view.steps, wanted)):
            return replace(view, steps=wanted)
        return self.copy(view, self.new(view.shape, order))

    # Products

    def merge_after(self, name, axis, count, bias, factors):
        """Finds what happens to a product, as far as the same step can do it. Returns the name of the result."""
        after = After()
        while True:
            for kind in ("Add", "Mul", "BatchNormalization", "Relu", "Clip", "Sigmoid"):
                node = self.single_user(name, kind)
                if node:
                    break
            if node is None:
                break
            if kind in ("Add", "Mul"):
                other = self.values.get(node.inputs[node.inputs[0] == name])
                if other is None or other.size not in (1, count):
                    break
                is_limited = (after.low, after.high) != (-INFINITY, INFINITY)
                if other.size > 1 and (
                    is_limited
                    or (other.shape + (1,) * 9)[
                        axis - len(self.shapes[name]) + other.ndim
                    ]
                    != count
                ):
                    break
                other = other.reshape(-1).astype(np.float64)
                if kind == "Mul":
                    if is_limited and other[0] <= 0:
                        break
                    factors, bias = factors * other, bias * other
                    if is_limited:
                        after.low, after.high = (
                            after.low * other[0],
                            after.high * other[0],
                        )
                else:
                    bias = bias + other
                    if is_limited:
                        after.low, after.high = (
                            after.low + other[0],
                            after.high + other[0],
                        )
            elif kind == "BatchNormalization":
                if (after.low, after.high) != (-INFINITY, INFINITY):
                    break
                scale, shift, mean, variance = (
                    self.values[i].astype(np.float64) for i in node.inputs[1:]
                )
                scale = scale / np.sqrt(variance + node.attributes.get("epsilon", 1e-5))
                factors, bias = factors * scale, (bias - mean) * scale + shift
            elif kind == "Relu":
                after.low = max(after.low, 0.0)
            elif kind == "Clip":
                limits = [self.scalar(i) if i else None for i in node.inputs[1:]] + [
                    None,
                    None,
                ]
                after.low = max(
                    after.low, -INFINITY if limits[0] is None else limits[0]
                )
                after.high = min(
                    after.high, INFINITY if limits[1] is None else limits[1]
                )
            elif kind == "Sigmoid":
                if (after.low, after.high) != (-INFINITY, INFINITY):
                    break
                after.kind = 1
            self.done.add(id(node))
            name = node.outputs[0]
            if after.kind:
                return name, after, bias, factors
        if (after.low, after.high) == (-INFINITY, INFINITY):
            for find, kind in ((self.find_silu, 2), (self.find_gelu, 3)):
                nodes = find(name)
                if nodes:
                    self.done.update(id(n) for n in nodes)
                    after.kind = kind
                    return nodes[-1].outputs[0], after, bias, factors
        return name, after, bias, factors

    def find_silu(self, name):
        """x * sigmoid(x)"""
        kinds = {n.kind: n for n in self.users[name]}
        if (
            set(kinds) != {"Sigmoid", "Mul"}
            or len(self.users[name]) != 2
            or name in self.outputs
        ):
            return None
        is_same = set(kinds["Mul"].inputs) == {name, kinds["Sigmoid"].outputs[0]}
        return (
            [kinds["Sigmoid"], kinds["Mul"]]
            if is_same and self.single_user(kinds["Sigmoid"].outputs[0], "Mul")
            else None
        )

    def find_gelu(self, name):
        """x * (erf(x / sqrt(2)) + 1) / 2"""
        kinds = {n.kind: n for n in self.users[name]}
        if (
            set(kinds) != {"Div", "Mul"}
            or len(self.users[name]) != 2
            or name in self.outputs
        ):
            return None
        nodes = [kinds["Div"]]
        for kind in ("Erf", "Add", "Mul", "Mul"):
            nodes.append(self.single_user(nodes[-1].outputs[0], kind))
            if nodes[-1] is None:
                return None
        constants = [[self.scalar(i) for i in nodes[k].inputs] for k in (0, 2, 4)]
        constants = [b if a is None else a for a, b in constants]
        is_gelu = (
            nodes[3] is kinds["Mul"]
            and None not in constants
            and np.allclose(constants, [2**0.5, 1, 0.5])
        )
        return nodes if is_gelu else None

    def right_words(self, name, rows_first, factors):
        """The weights of a product, with one more factor for each column. `rows_first` brings an array into the shape of the
        matrix, with one column for each number of the output."""
        if name not in self.rounded:
            values = rows_first(self.values[name])
            return [
                1,
                View(self.constant(values * factors), (), ()),
                0,
                values.shape[1],
                1,
                np.float32(1),
            ]
        whole, others = self.rounded[name]
        rows = 1
        for other in others:
            other = rows_first(np.broadcast_to(other, whole.shape))
            if (other == other[:1]).all():
                factors = factors * other[0]
            else:
                assert (other == other[:, :1]).all()
                rows = rows * other[:, 0]
        whole, padding = rows_first(whole), (0, -len(factors) % COLUMNS)
        strips = (
            np.pad(whole, ((0, 0), padding))
            .reshape(len(whole), -1, COLUMNS)
            .transpose(1, 0, 2)
        )
        high = np.round(strips / 128).astype(int) if np.abs(whole).max() > 127 else None
        return [
            0,
            self.add_weights(strips if high is None else strips - 128 * high),
            NOTHING if high is None else self.add_weights(high),
            View(self.constant(np.pad(factors, padding)), (), ()),
            NOTHING if np.ndim(rows) == 0 else View(self.constant(rows), (), ()),
        ]

    def bias_words(self, bias):
        return (
            View(self.constant(np.pad(bias, (0, -len(bias) % COLUMNS))), (), ())
            if np.any(bias)
            else NOTHING
        )

    def product(
        self,
        left,
        name,
        rows_first,
        bias,
        output_name,
        axis,
        parts,
        size,
        make_output,
        factor=1.0,
    ):
        """Emits a product of rows of `left` and constant weights.

        `size` is the number of rows, in two dimensions, and `left` has a view with these two dimensions and the numbers of a row.
        `make_output` gets the name of the output and returns its view, and the view with rows and columns.
        """
        count = rows_first(self.values[name]).shape[1]
        bias = (
            np.zeros(count)
            if bias is None
            else np.broadcast_to(self.values[bias].reshape(-1), count).astype(
                np.float64
            )
        )
        merged, after, bias, factors = self.merge_after(
            output_name, axis, count, bias, np.full(count, factor)
        )
        view, output = make_output(merged)
        self.step(
            0,
            [1, *size, count],
            [left, 0, left.steps[0], left.steps[1]],
            [output, 0, output.steps[0], output.steps[1]],
            self.bias_words(bias),
            after.words(),
            2 * len(parts),
            [n for part in parts for n in part],
            self.right_words(name, rows_first, factors),
        )
        self.views[merged] = view

    def matrix_product(self, node):
        """MatMul or Gemm"""
        a, b, *rest = node.inputs
        left = self.view(a)
        is_turned = node.attributes.get("transB", 0)
        shape = self.shapes[node.outputs[0]]
        if b in self.values:
            values = self.values[b]
            is_vector = values.ndim == 1

            def rows_first(x):
                return x.reshape(-1, 1) if is_vector else x.T if is_turned else x

            depth, count = rows_first(values).shape
            left = self.rows_of(left, depth)
            left = left.reshaped(
                (1, -1 if left.shape[-1] == 0 else int(np.prod(left.shape[:-1])), depth)
            ) or self.contiguous(left).reshaped(
                (1, int(np.prod(left.shape[:-1])), depth)
            )

            def make_output(name):
                full = shape + (1,) if is_vector else shape
                output = self.place_for(name, full)
                rows = output.reshaped((1, int(np.prod(full[:-1])), count))
                if rows is None:
                    output = self.new(full)
                    rows = output.reshaped((1, int(np.prod(full[:-1])), count))
                return (output.reshaped(shape) if is_vector else output), rows

            bias = rest[0] if rest else None
            size = left.shape[:2]
            self.product(
                left,
                b,
                rows_first,
                bias,
                node.outputs[0],
                len(shape) - 1,
                [(0, depth)],
                size,
                make_output,
                node.attributes.get("factor", 1.0),
            )
            return
        # Two arrays that the model has computed: one product for each index of the dimensions in front
        right = self.view(b)
        left = self.rows_of(left, left.shape[-1])
        name, after, bias, factors = self.merge_after(
            node.outputs[0],
            len(shape) - 1,
            shape[-1],
            np.zeros(1),
            np.full(1, node.attributes.get("factor", 1.0)),
        )
        output = self.place_for(name, shape)
        front = [n for n in shape[:-2] if n > 1]
        assert len(front) <= 1 and factors.size == 1 and not np.any(bias)
        axis = next((i for i, n in enumerate(shape[:-2]) if n > 1), 0)

        def batch(view):
            return (
                view.expanded(shape[:-2] + view.shape[-2:]).steps[axis] if front else 0
            )

        self.step(
            0,
            [front[0] if front else 1, 1, shape[-2], shape[-1]],
            [left, batch(left), 0, left.steps[-2]],
            [output, batch(output), 0, output.steps[-2]],
            NOTHING,
            after.words(),
            [2, 0, left.shape[-1]],
            [
                1,
                right,
                batch(right),
                right.steps[-2],
                right.steps[-1],
                np.float32(factors[0]),
            ],
        )
        self.views[name] = output

    def rows_of(self, view, depth):
        """The view, or a copy if the numbers in the last dimension are not next to each other."""
        assert view.shape[-1] == depth
        return view if view.steps[-1] == 1 or depth == 1 else self.contiguous(view)

    def place_for(self, name, shape):
        """Where a product writes its output: in the order that a following Transpose wants, so that nothing has to move."""
        node = self.single_user(name, "Transpose")
        if node:
            order = node.attributes["perm"]
            if order[-1] == len(shape) - 1:
                return self.new(shape, order)
        return self.new(shape)

    def Conv(self, node):
        x, w, *rest = node.inputs
        view, values = self.view(x), self.values[w]
        attributes = node.attributes
        kernel = values.shape[2:]
        strides, dilations = (
            attributes.get("strides", [1, 1]),
            attributes.get("dilations", [1, 1]),
        )
        top, left, bottom, right = attributes.get("pads", [0, 0, 0, 0])
        view = self.pad(self.channels_last(view), (top, left, bottom, right))
        shape = self.shapes[node.outputs[0]]
        points = [
            i * dilations[0] * view.steps[2] + j * dilations[1] * view.steps[3]
            for i in range(kernel[0])
            for j in range(kernel[1])
        ]
        rows = self.pixels(view, strides)
        size, bias = shape[2:], rest[0] if rest else None
        if attributes.get("group", 1) > 1:
            assert values.shape[:2] == (attributes["group"], 1)

            def rows_first(x):
                return x.reshape(shape[1], -1).T

            return self.per_channel(
                rows, w, rows_first, bias, node.outputs[0], points, size
            )
        channels, parts = view.shape[1], []
        for start in points:
            if parts and sum(parts[-1]) == start:
                parts[-1] = (parts[-1][0], parts[-1][1] + channels)
            else:
                parts.append((start, channels))

        def make_output(name):
            output = self.new_photo(name)
            return output, self.pixels(output)

        def rows_first(x):
            return x.transpose(2, 3, 1, 0).reshape(-1, x.shape[0])

        self.product(
            rows, w, rows_first, bias, node.outputs[0], 1, parts, size, make_output
        )

    def per_channel(self, rows, name, rows_first, bias, output_name, points, size):
        # The engine unpacks all weights of a channel at once
        assert len(points) <= DEPTH
        count = len(self.values[name])
        bias = np.zeros(count) if bias is None else self.values[bias].astype(np.float64)
        merged, after, bias, factors = self.merge_after(
            output_name, 1, count, bias, np.ones(count)
        )
        output = self.new_photo(merged)
        pixels = self.pixels(output)
        self.step(
            8,
            [*size, count],
            [rows, *rows.steps[:2]],
            [pixels, *pixels.steps[:2]],
            self.bias_words(bias),
            after.words(),
            [len(points), *points],
            self.right_words(name, rows_first, factors),
        )
        self.views[merged] = output

    def channels_last(self, view):
        return view if view.steps[1] == 1 else self.contiguous(view, (0, 2, 3, 1))

    def pad(self, view, pads, value=0.0):
        """A photo with more pixels around it: another view if it has them already, or a copy."""
        if not any(pads):
            return view
        top, left, bottom, right = pads
        _, channels, height, width = view.shape
        margins, size = self.frames.get(id(view.buffer), ([0] * 4, None))
        # Channels that are far apart, in the output of a Concat, are copied, because that is faster
        is_there = (
            value == 0
            and size == (height, width)
            and all(a >= b for a, b in zip(margins, pads))
        )
        if is_there and view.steps[3] <= 2 * channels:
            offset = view.offset - top * view.steps[2] - left * view.steps[3]
            return View(
                view.buffer,
                (1, channels, height + top + bottom, width + left + right),
                view.steps,
                offset,
            )
        return self.pad(
            self.copy(self.channels_last(view), self.framed(view.shape, pads, value)),
            pads,
            value=0.0,
        )

    def framed(self, shape, pads, value=0.0):
        """A new photo with some pixels around it, which are already there."""
        top, left, bottom, right = pads
        _, channels, height, width = shape
        whole = self.new(
            (1, channels, height + top + bottom, width + left + right), (0, 2, 3, 1)
        )
        photo = whole.sliced(2, top, height).sliced(3, left, width)
        if any(pads):
            self.frames[id(whole.buffer)] = (pads, (height, width))
            for part in (
                whole.sliced(2, 0, top),
                whole.sliced(2, top + height, bottom),
                whole.sliced(2, top, height).sliced(3, 0, left),
                whole.sliced(2, top, height).sliced(3, left + width, right),
            ):
                self.fill(part, value)
        return photo

    def fill(self, view, value):
        if np.prod(view.shape):
            size, (steps,) = merge_dimensions(view.shape, [view.steps])
            self.step(9, size, view, steps, np.float32(value))

    def pixels(self, view, strides=(1, 1)):
        """The view of a photo as rows, columns and channels."""
        assert view.shape[0] == 1 and view.steps[1] == 1
        _, channels, height, width = view.shape
        return View(
            view.buffer,
            (height, width, channels),
            (view.steps[2] * strides[0], view.steps[3] * strides[1], 1),
            view.offset,
        )

    def new_photo(self, name):
        """Where a photo is written: directly into the output of a Concat that follows, and with the pixels around it that a
        convolution needs."""
        shape, pads = self.shapes[name], [0] * 4
        for node in self.users[name]:
            if (
                node.kind == "Concat"
                and node.attributes["axis"] == 1
                and node.inputs.count(name) == 1
            ):
                target = node.outputs[0]
                if target not in self.concats:
                    self.concats[target] = self.new_photo(target)
                before = node.inputs[: node.inputs.index(name)]
                return self.concats[target].sliced(
                    1, sum(self.shapes[i][1] for i in before), shape[1]
                )
            needed = node.attributes.get("pads", pads) if node.kind == "Conv" else pads
            if node.kind == "Pad" and self.padding(node)[1] == 0:
                needed = self.padding(node)[0]
            pads = [max(a, b) for a, b in zip(pads, needed)]
        return self.framed(shape, pads)

    def padding(self, node):
        """The pixels to add on each side of a photo, and their value"""
        pads, value = (
            self.values[node.inputs[1]],
            self.scalar(node.inputs[2])
            if len(node.inputs) > 2 and node.inputs[2]
            else 0.0,
        )
        assert len(pads) == 8 and len(node.inputs) < 4 and not any(pads[[0, 1, 4, 5]])
        return [int(pads[i]) for i in (2, 3, 6, 7)], value

    MatMul = Gemm = matrix_product

    # The other operators

    def LayerNormalization(self, node):
        view = self.contiguous(self.view(node.inputs[0]))
        count = view.shape[-1]
        assert count % 4 == 0
        output = self.new(view.shape)
        scale, bias = (
            View(self.constant(self.values[i]), (), ()) for i in node.inputs[1:]
        )
        self.step(
            6,
            int(np.prod(view.shape[:-1])),
            count,
            view,
            output,
            scale,
            bias,
            np.float32(node.attributes.get("epsilon", 1e-5)),
        )
        self.views[node.outputs[0]] = output

    def Softmax(self, node):
        view = self.contiguous(self.view(node.inputs[0]))
        assert node.attributes.get("axis", -1) in (-1, len(view.shape) - 1)
        output = self.new(view.shape)
        self.step(5, int(np.prod(view.shape[:-1])), view.shape[-1], view, output)
        self.views[node.outputs[0]] = output

    def combine(self, node):
        kind = {
            "Add": 0,
            "Sub": 1,
            "Mul": 2,
            "Div": 3,
            "Min": 4,
            "Max": 5,
            "Greater": 6,
        }[node.kind]

        shape = self.shapes[node.outputs[0]]
        a, b = (self.view(i) for i in node.inputs)
        main = a if int(np.prod(a.shape)) >= int(np.prod(b.shape)) else b
        a, b = a.expanded(shape), b.expanded(shape)
        order = main.expanded(shape).order
        output = (
            self.new_photo(node.outputs[0])
            if order == (0, 2, 3, 1) and shape[0] == 1
            else self.new(shape, order)
        )
        size, steps = merge_dimensions(shape, [a.steps, b.steps, output.steps])
        self.step(2, kind, size, a, b, output, *steps)
        self.views[node.outputs[0]] = output

    Add = Sub = Mul = Div = Min = Max = Greater = combine

    def BatchNormalization(self, node):
        view = self.view(node.inputs[0])
        scale, shift, mean, variance = (
            self.values[i].astype(np.float64) for i in node.inputs[1:]
        )
        scale = scale / np.sqrt(variance + node.attributes.get("epsilon", 1e-5))
        output = self.new(view.shape, view.order)
        for kind, values, source in (
            (2, scale, view),
            (0, shift - mean * scale, output),
        ):
            other = View(
                self.constant(values), (len(values), 1, 1), (1, 0, 0)
            ).expanded(view.shape)
            size, steps = merge_dimensions(
                view.shape, [source.steps, other.steps, output.steps]
            )
            self.step(2, kind, size, source, other, output, *steps)
        self.views[node.outputs[0]] = output

    def slow_map(self, node):
        kind = {"Log": 0, "Sin": 1, "Cos": 2, "Abs": 3, "Sqrt": 4, "Exp": 5}[node.kind]
        view = self.view(node.inputs[0])
        output = self.new(view.shape, view.order)
        size, steps = merge_dimensions(view.shape, [view.steps, output.steps])
        self.step(3, kind, size, view, output, *steps)
        self.views[node.outputs[0]] = output

    Log = Sin = Cos = Abs = Sqrt = Exp = slow_map

    def Concat(self, node):
        name, axis = (
            node.outputs[0],
            node.attributes["axis"] % len(self.shapes[node.outputs[0]]),
        )
        views = [self.view(i) for i in node.inputs]
        if len(views) == 1:
            self.views[name] = views[0]
            return
        shape, order = (
            self.shapes[name],
            max(views, key=lambda v: np.prod(v.shape)).order,
        )
        output = self.concats.get(name) or (
            self.new_photo(name)
            if order == (0, 2, 3, 1) and shape[0] == 1
            else self.new(shape, order)
        )
        start = 0
        for view in views:
            target = output.sliced(axis, start, view.shape[axis])
            if (view.buffer, view.offset, view.steps) != (
                target.buffer,
                target.offset,
                target.steps,
            ):
                self.copy(view, target)
            start += view.shape[axis]
        self.views[name] = output

    def activation(self, node):
        """Relu, Clip and Sigmoid that do not follow a product"""
        name = node.inputs[0]
        after = After(kind=1) if node.kind == "Sigmoid" else After()
        if node.kind == "Relu":
            after.low = 0.0
        if node.kind == "Clip":
            limits = [self.scalar(i) if i else None for i in node.inputs[1:]] + [
                None,
                None,
            ]
            after.low = -INFINITY if limits[0] is None else limits[0]
            after.high = INFINITY if limits[1] is None else limits[1]
        view = self.contiguous(self.view(name), self.view(name).order)
        output = self.new(view.shape, view.order)
        self.step(
            4,
            after.words(),
            output.buffer.size,
            view,
            output,
        )
        self.views[node.outputs[0]] = output

    Relu = Clip = Sigmoid = activation

    def reduce(self, node):
        view, count = self.view(node.inputs[0]), len(self.shapes[node.inputs[0]])
        axes = node.attributes.get("axes")
        axes = {
            int(a) % count
            for a in (self.values[node.inputs[1]] if axes is None else axes)
        }
        kept = tuple(1 if i in axes else n for i, n in enumerate(view.shape))
        output = self.new(kept, view.sliced(0, 0, view.shape[0]).order)
        is_max = node.kind == "ReduceMax"
        self.fill(output, -INFINITY if is_max else 0)
        wide = output.expanded(view.shape)
        size, steps = merge_dimensions(view.shape, [wide.steps, view.steps, wide.steps])
        self.step(2, 5 if is_max else 0, size, wide, view, wide, *steps)
        if node.kind == "ReduceMean":
            share = View(
                self.constant(
                    np.float32(output.buffer.size / np.prod(view.shape)).reshape(1)
                ),
                (),
                (),
            )
            self.step(
                2,
                2,
                [1, 1, 1, output.buffer.size],
                output,
                share,
                output,
                [0, 0, 0, 1],
                [0] * 4,
                [0, 0, 0, 1],
            )
        self.views[node.outputs[0]] = output.reshaped(self.shapes[node.outputs[0]])

    ReduceMax = ReduceSum = ReduceMean = reduce

    # Photos

    def Pad(self, node):
        self.views[node.outputs[0]] = self.pad(
            self.channels_last(self.view(node.inputs[0])), *self.padding(node)
        )

    def pool(self, node):
        view, attributes = (
            self.channels_last(self.view(node.inputs[0])),
            node.attributes,
        )
        kernel, strides = attributes["kernel_shape"], attributes.get("strides", [1, 1])
        size = [(n - k) // s + 1 for n, k, s in zip(view.shape[2:], kernel, strides)]
        assert tuple(size) == self.shapes[node.outputs[0]][2:]  # Not with ceil_mode
        assert not any(attributes.get("pads", [])) and attributes.get(
            "dilations", [1, 1]
        ) == [1, 1]
        points = [
            i * view.steps[2] + j * view.steps[3]
            for i in range(kernel[0])
            for j in range(kernel[1])
        ]
        rows, output = self.pixels(view, strides), self.new_photo(node.outputs[0])
        pixels = self.pixels(output)
        if node.kind == "MaxPool":
            self.step(
                10,
                pixels.shape,
                rows,
                pixels,
                rows.steps[:2],
                pixels.steps[:2],
                len(points),
                points,
            )
        else:
            first = replace(rows, shape=pixels.shape)
            for k, point in enumerate(points):
                other = replace(first, offset=rows.offset + point)
                size, steps = merge_dimensions(
                    pixels.shape, [pixels.steps, other.steps, pixels.steps]
                )
                self.step(
                    2, 0, size, pixels, other, pixels, *steps
                ) if k else self.copy(other, pixels)
            share = View(self.constant(np.float32([1 / len(points)])), (), ())
            size, steps = merge_dimensions(
                pixels.shape, [pixels.steps, [0] * 3, pixels.steps]
            )
            self.step(2, 2, size, pixels, share, pixels, *steps)
        self.views[node.outputs[0]] = output

    MaxPool = AveragePool = pool

    def Resize(self, node):
        view, shape = (
            self.channels_last(self.view(node.inputs[0])),
            self.shapes[node.outputs[0]],
        )
        _, channels, height, width = view.shape
        view = self.contiguous(view, (0, 2, 3, 1))
        output = self.new_photo(node.outputs[0])
        assert shape[2:] == (2 * height, 2 * width)
        if node.attributes["mode"] == b"nearest":
            assert node.attributes["coordinate_transformation_mode"] == b"asymmetric"

            def find(n):
                return [(i // 2, i // 2, 0.0) for i in range(2 * n)]
        else:
            assert node.attributes["coordinate_transformation_mode"] == b"half_pixel"

            def find(n):
                all_places = np.clip((np.arange(2 * n) + 0.5) / 2 - 0.5, 0, n - 1)
                return [
                    (int(x), min(int(x) + 1, n - 1), x - int(x)) for x in all_places
                ]

        rows, columns = (
            [w for a, b, share in find(n) for w in (a, b, np.float32(share))]
            for n in (height, width)
        )
        self.step(
            11,
            view,
            output,
            output.steps[2:],
            [width, channels, *shape[2:]],
            rows,
            columns,
        )
        self.views[node.outputs[0]] = output

    def DepthToSpace(self, node):
        size, (_, channels, height, width) = (
            node.attributes["blocksize"],
            self.shapes[node.inputs[0]],
        )
        assert node.attributes["mode"] == b"CRD"
        view = self.view(node.inputs[0]).reshaped(
            (channels // size**2, size, size, height, width)
        )
        view = view.permuted((0, 3, 1, 4, 2))
        self.views[node.outputs[0]] = self.contiguous(view).reshaped(
            self.shapes[node.outputs[0]]
        )

    # Choosing

    def TopK(self, node):
        view, most = (
            self.contiguous(self.view(node.inputs[0])),
            int(self.values[node.inputs[1]].reshape(-1)[0]),
        )
        assert node.attributes.get("axis", -1) in (-1, len(view.shape) - 1)
        values, places = (self.new(self.shapes[node.outputs[0]]) for _ in range(2))
        lines = int(np.prod(view.shape[:-1]))
        self.step(12, [lines, view.shape[-1], most], view, values, places)
        self.views.update(zip(node.outputs, (values, places)))

    def Tile(self, node):
        shape = self.shapes[node.outputs[0]]
        view = self.view(node.inputs[0])
        assert all(a in (1, b) for a, b in zip(view.shape, shape))
        self.views[node.outputs[0]] = view.expanded(shape)

    Expand = Tile

    def GatherElements(self, node):
        data, places = (self.view(i) for i in node.inputs)
        assert (
            node.attributes["axis"] == 1 and data.shape[0] == 1 and places.steps[2] == 0
        )
        data = self.contiguous(data)
        output = self.new(places.shape)
        self.step(
            13,
            data,
            data.shape[2],
            places,
            output,
            [places.shape[1], places.steps[1], places.shape[2]],
        )
        self.views[node.outputs[0]] = output

    def GridSample(self, node):
        view, places = (self.view(i) for i in node.inputs)
        count, channels, height, width = view.shape
        assert view.steps[1] == 1
        n = int(np.prod(places.shape[1:3]))
        flat = places.reshaped((count, n, 2)) or self.contiguous(places).reshaped(
            (count, n, 2)
        )
        output = self.new(self.shapes[node.outputs[0]], (0, 2, 3, 1))
        self.step(
            14,
            view,
            view.steps[0],
            view.steps[2:],
            [height, width],
            flat,
            flat.steps,
            output,
            [count, n, channels],
        )
        self.views[node.outputs[0]] = output

    # Other views of the same numbers

    def Reshape(self, node):
        view, shape = self.view(node.inputs[0]), self.shapes[node.outputs[0]]
        self.views[node.outputs[0]] = view.reshaped(shape) or self.contiguous(
            view
        ).reshaped(shape)

    Squeeze = Unsqueeze = Flatten = Reshape

    def Transpose(self, node):
        self.views[node.outputs[0]] = self.view(node.inputs[0]).permuted(
            node.attributes["perm"]
        )

    def Split(self, node):
        view, axis, start = self.view(node.inputs[0]), node.attributes.get("axis", 0), 0
        for name in node.outputs:
            count = self.shapes[name][axis]
            self.views[name] = view.sliced(axis, start, count)
            start += count

    def Slice(self, node):
        view = self.view(node.inputs[0])
        starts, _, axes, *steps = (self.values[i] for i in node.inputs[1:])
        steps = steps[0] if steps else np.ones(len(axes), int)
        for axis, start, step in zip(axes, starts, steps):
            assert step > 0
            count = self.shapes[node.outputs[0]][axis]
            size = view.shape[axis]
            view = view.sliced(
                axis,
                int(min(start + size if start < 0 else start, size)),
                count,
                int(step),
            )
        self.views[node.outputs[0]] = view

    def Gather(self, node):
        view, index, axis = (
            self.view(node.inputs[0]),
            self.values[node.inputs[1]],
            node.attributes.get("axis", 0),
        )
        assert index.size == 1, "several indices"
        view = view.sliced(axis, int(index.reshape(-1)[0]) % view.shape[axis], 1)
        self.views[node.outputs[0]] = view.reshaped(self.shapes[node.outputs[0]])

    # The file

    def convert(self):
        sizes = [int(np.prod(self.shapes[name])) for name in self.inputs]
        inputs = Buffer(sum(sizes), pinned=True, first=0, last=0)
        at = 0
        for name, size in zip(self.inputs, sizes):
            shape = self.shapes[name]
            self.views[name] = View(
                inputs, shape, steps_for(shape, range(len(shape))), at
            )
            at += size
        for node in self.nodes:
            if id(node) in self.done:
                continue
            if not hasattr(self, node.kind):
                raise NotImplementedError(
                    f"the engine does not know the operator {node.kind}, which makes {node.outputs[0]}"
                )
            try:
                getattr(self, node.kind)(node)
            except Exception as error:
                error.add_note(
                    f"in the operator {node.kind}, which makes {node.outputs[0]}"
                )
                raise
        outputs = Buffer(
            sum(int(np.prod(self.shapes[name])) for name in self.outputs), pinned=True
        )
        at = 0
        for name in self.outputs:
            shape = self.shapes[name]
            self.copy(
                self.view(self.outputs_of[name]),
                View(outputs, shape, steps_for(shape, range(len(shape))), at),
            )
            at += int(np.prod(shape))
        outputs.last = len(self.steps)
        return self.write(inputs, outputs)

    def reuse(self):
        """Lets a step overwrite its input if nothing else needs that, for steps that go through both in the same order."""
        # For each kind of step, where its inputs, its output and the steps of these through the memory are
        kinds = {
            2: ((6, 7), 8, (9, 13), 17),
            3: ((6,), 7, (8,), 12),
            4: ((5,), 6, None, None),
            5: ((3,), 4, None, None),
            6: ((3,), 4, None, None),
        }
        for number, step in enumerate(self.steps):
            if step[0] not in kinds:
                continue
            inputs, output, steps, output_steps = kinds[step[0]]
            new = step[output].buffer
            for k, at in enumerate(inputs):
                old = step[at].buffer
                is_same = (
                    steps is None
                    or step[steps[k] : steps[k] + 4]
                    == step[output_steps : output_steps + 4]
                )
                is_free = (
                    old.value is None
                    and not old.pinned
                    and old.last == number
                    and new.first == number
                    and old is not new
                    # The step may read the same numbers again in another place
                    and sum(step[i].buffer is old for i in inputs) == 1
                )
                if (
                    is_free
                    and is_same
                    and step[at].offset == step[output].offset == 0
                    and new.size <= old.size
                    and not new.pinned
                ):
                    for other in self.steps:
                        for word in other:
                            if isinstance(word, View) and word.buffer is new:
                                word.buffer = old
                    old.last = new.last
                    break

    def plan(self, start):
        """Gives each buffer a place that no other one uses at the same time: the largest buffers choose first."""
        buffers = {
            id(w.buffer): w.buffer
            for step in self.steps
            for w in step
            if isinstance(w, View) and w.buffer.value is None
        }
        placed = []
        for buffer in sorted(buffers.values(), key=lambda b: -b.size):
            taken = sorted(
                (b.place, b.place + b.size)
                for b in placed
                if b.first <= buffer.last and buffer.first <= b.last
            )
            at = start
            for begin, end in taken:
                if at + buffer.size <= begin:
                    break
                at = max(at, -(-end // 16) * 16)
            buffer.place = at
            placed.append(buffer)
        return max(b.place + b.size for b in placed)

    def write(self, inputs, outputs):
        def is_half(b):  # The engine cannot read infinity with 16 bits
            return np.isfinite(b.value).all() and np.array_equal(
                b.value.astype(np.float16).astype(np.float32), b.value
            )

        with np.errstate(over="ignore"):
            halves = [b for b in self.constants if is_half(b)]
        others = [b for b in self.constants if not any(b is h for h in halves)]
        parts, at = [], 0
        for group, kind in ((others, np.float32), (halves, np.float16)):
            values = []
            for buffer in group:
                buffer.place = at
                size = (
                    -(-buffer.size // 4) * 4
                )  # Each constant is at a multiple of 16 bytes
                values.append(
                    np.pad(buffer.value.reshape(-1), (0, size - buffer.size)).astype(
                        kind
                    )
                )
                at += size
            parts.append(np.concatenate(values) if values else np.zeros(0, kind))
        self.reuse()
        size = self.plan(-(-at // 16) * 16)
        words = []
        for step in self.steps:
            step[0] |= len(step) << 8
            for word in step:
                if isinstance(word, View):
                    words.append(word.buffer.place + word.offset)
                elif isinstance(word, np.float32):
                    words.append(int(word.view(np.uint32)))
                else:
                    words.append(int(word))
        weights = b"".join(self.weights)

        def shapes(names):
            return [[int(n) for n in self.shapes[name]] for name in names]

        facts = {
            "inputs": shapes(self.inputs),
            "outputs": shapes(self.outputs),
            "metadata": self.metadata,
        }
        facts = json.dumps(facts, ensure_ascii=False).encode()
        header = [
            MAGIC,
            len(self.steps),
            len(words),
            parts[0].size,
            parts[1].size,
            len(weights),
            size,
        ]
        header += [inputs.place, inputs.size, outputs.place, outputs.size, len(facts)]
        self.summary = f"{len(self.steps)} steps, {at / 1e6:.2f} M constants, {(size - at) * 4 / 1e6:.1f} MB for the numbers of a run"
        return b"".join(
            [
                np.array(header + words, np.uint32).tobytes(),
                parts[0].tobytes(),
                parts[1].tobytes(),
                weights[self.known :],
                facts,
            ]
        )


def pack(content):
    """Compresses a file with Zstandard. fzstd, which unpacks it in browsers, copies the window for each block, so it has to be small.
    Short matches are rare in weights, and describing them would take more than they save."""
    options = zstandard.ZstdCompressionParameters.from_level(
        22, source_size=len(content), window_log=17, min_match=7
    )
    return zstandard.ZstdCompressor(compression_params=options).compress(content)


def run(engine, model, inputs, base=None):
    """The outputs of a converted model as one array, for one or more runs. `inputs` has the inputs of all runs."""
    with tempfile.TemporaryDirectory() as folder:
        given, answer = Path(folder, "input"), Path(folder, "output")
        write(given, inputs)
        subprocess.run(
            [
                "node",
                HERE / "run.mjs",
                engine,
                model,
                given,
                answer,
                *filter(None, [base]),
            ],
            check=True,
        )
        return np.fromfile(answer, np.float32)


def difference(engine, source, model, inputs, base=None):
    """The largest difference between the outputs of the engine and of ONNX Runtime, as a part of the largest number in an output"""
    session = session_for(source)
    has_ranks = any(node.op_type == "TopK" for node in onnx.load(source).graph.node)
    feeds = {entry.name: values for entry, values in zip(session.get_inputs(), inputs)}
    theirs = session.run(None, feeds)
    ours = np.split(
        run(engine, model, inputs, base), np.cumsum([o.size for o in theirs])
    )
    assert ours.pop().size == 0
    return compare(
        [mine.reshape(o.shape) for mine, o in zip(ours, theirs)], theirs, has_ranks
    )


def compare(ours, theirs, has_ranks):
    """The largest difference. If a TopK has chosen the rows of the outputs with three dimensions, two of them swap places when their
    ranks are almost the same. So each row is compared with the most similar one of the other side. All these outputs are taken
    together, because a row of each of them describes the same bird."""
    pairs = [(a / np.abs(b).max(), b / np.abs(b).max()) for a, b in zip(ours, theirs)]
    ranked = [pair for pair in pairs if has_ranks and pair[1].ndim == 3]
    # `max` of numpy returns NaN if there is one
    worst = [np.abs(a - b).max() for a, b in pairs if not has_ranks or b.ndim != 3]
    if ranked:
        mine, right = (np.concatenate(rows, axis=2)[0] for rows in zip(*ranked))
        far = np.abs(mine[:, None] - right[None]).max(2)
        worst += [far.min(0).max(), far.min(1).max()]
    return float(np.max(worst))


def main(folder, *sources):
    folder, index, known = Path(folder), {}, {}
    engine = folder / "one.wasm"
    for source in map(Path, sources):
        base, its = known.get(base_of(source), (None, None))
        converter = Converter(load(source), base)
        content = pack(converter.convert())
        digest = hashlib.sha256(content).hexdigest()
        target = folder / f"{source.stem}-{digest[:8]}.model"
        target.write_bytes(content)
        session = session_for(source)
        worst = float(
            np.max(
                [
                    difference(engine, source, target, inputs_for(session, photo), its)
                    for photo in (None, PHOTO)
                ]
            )
        )
        if not worst <= LIMIT:  # Also if it is not a number
            sys.exit(f"{target} differs from ONNX Runtime by {worst:.2g}")
        print(
            f"{target.name}: {converter.summary}, {len(content) / 1e6:.2f} MB, differs by at most {worst:.1g}"
        )
        index[f"{source.parent.name}/{source.name}"] = {
            "file": target.name,
            "bytes": len(content),
            "sha256": digest,
        }
        known[source.resolve()] = converter, target
    (folder / "models.json").write_text(json.dumps(index, indent=1) + "\n")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
