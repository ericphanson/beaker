"""Converts one of beaker's models for the engine in src: python convert.py MODEL.onnx OUTPUT

All sizes in beaker's models are known in advance, so this script does everything that does not depend on the photo: it computes
what is constant, merges operators, chooses the order of the numbers in the memory, and gives each array its place. The engine
only has to follow the list of steps.

Reshape, Transpose, Slice and so on take no step: they are another view of the same numbers (`View`). Photos have their channels
last, so that a convolution is a matrix product with one row for each pixel.
"""

import sys
from collections import defaultdict
from dataclasses import dataclass, field, replace

import numpy as np
import onnx
import onnxruntime
from onnx import helper, numpy_helper

MAGIC = 0x31424B42
NOTHING = 0xFFFFFFFF
INFINITY = float("inf")
COLUMNS = 16  # of a strip, see src/product.rs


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
        large = [(-s if n > 1 else 0, i) for i, (n, s) in enumerate(zip(self.shape, self.steps))]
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
    """Fewer dimensions with the same numbers, exactly `most` in the end."""
    order = sorted(range(len(shape)), key=lambda i: -all_steps[-1][i])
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
    return [n for n, _ in merged], [[s[k] for _, s in merged] for k in range(len(all_steps))]


@dataclass
class Weights:
    """8-bit numbers and a factor for each index of one dimension."""

    values: np.ndarray
    factors: np.ndarray


@dataclass
class After:
    """What happens to a product: + bias, * scale, and a function."""

    kind: int = 0
    low: float = -INFINITY
    high: float = INFINITY

    def words(self):
        kind = 1 if self.kind == 0 and (self.low, self.high) != (-INFINITY, INFINITY) else self.kind
        return [kind, np.float32(self.low), np.float32(self.high)]


@dataclass
class Node:
    kind: str
    inputs: list
    outputs: list
    attributes: dict = field(default_factory=dict)


class Converter:
    def __init__(self, model):
        self.steps, self.constants, self.weights = [], [], []
        self.weight_count = 0
        self.views, self.done = {}, set()
        self.load(model)
        self.find_weights()
        self.simplify()

    # Reading the model

    def load(self, model):
        graph = model.graph
        self.values = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
        self.inputs = [i.name for i in graph.input if i.name not in self.values]
        self.outputs = [o.name for o in graph.output]
        self.nodes = [
            Node(n.op_type, list(n.input), list(n.output), {a.name: helper.get_attribute_value(a) for a in n.attribute})
            for n in graph.node
        ]
        # One run finds all shapes, and the values of what does not depend on the inputs
        wanted = [o for n in self.nodes for o in n.outputs if o and o not in self.outputs]
        graph.output.extend(helper.make_empty_tensor_value_info(name) for name in wanted)
        options = onnxruntime.SessionOptions()
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
        options.log_severity_level = 3
        options.intra_op_num_threads = 2
        session = onnxruntime.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
        feeds = {i.name: np.full(i.shape, 0.5, np.float32) for i in session.get_inputs()}
        names = [o.name for o in session.get_outputs()]
        self.shapes = {name: value.shape for name, value in feeds.items()}
        constant = set(self.values) | {""}
        for node in self.nodes:
            if node.kind == "Shape" or all(i in constant for i in node.inputs):
                constant.update(node.outputs)
        for name, value in zip(names, session.run(names, feeds)):
            self.shapes[name] = value.shape
            if name in constant:
                self.values[name] = value

    def find_weights(self):
        """Finds the 8-bit numbers that the constants were made from."""
        self.eight_bits = {}
        for node in self.nodes:
            if node.kind != "Mul" or not all(i in self.values for i in node.inputs):
                continue
            for a, b in (node.inputs, node.inputs[::-1]):
                a, b = self.values[a], self.values[b]
                is_whole = a.size > 256 and np.abs(a).max() <= 127 and np.array_equal(a, np.round(a))
                if is_whole and b.ndim in (0, a.ndim) and sum(n > 1 for n in b.shape) <= 1:
                    self.eight_bits[node.outputs[0]] = (a.astype(np.int8), b.astype(np.float32))

    # Simplifying the graph

    def use(self):
        users = defaultdict(list)
        for node in self.nodes:
            for name in node.inputs:
                users[name].append(node)
        return users

    def single_user(self, name, kind):
        users = self.users[name]
        is_used_once = len(users) == 1 and name not in self.outputs and users[0].inputs.count(name) == 1
        return users[0] if is_used_once and users[0].kind == kind else None

    def scalar(self, name):
        value = self.values.get(name)
        return float(value.reshape(-1)[0]) if value is not None and value.size == 1 else None

    def simplify(self):
        needed, nodes = set(self.outputs), []
        for node in reversed(self.nodes):
            is_constant = all(o in self.values for o in node.outputs if o)
            if not is_constant and any(o in needed for o in node.outputs):
                needed.update(node.inputs)
                nodes.append(node)
        self.nodes = nodes[::-1]
        by_output = {o: n for n in self.nodes for o in n.outputs}
        # A cast between kinds of numbers changes nothing here, because the engine has only one kind
        for node in self.nodes:
            node.inputs = [self.original(i, by_output) for i in node.inputs]
        self.outputs_of = {name: self.original(name, by_output) for name in self.outputs}
        self.users = self.use()
        for node in self.nodes:
            if node.kind == "MatMul" and not any(i in self.values for i in node.inputs):
                factor = 1.0
                for k in (0, 1):
                    before = by_output.get(node.inputs[k])
                    while before and before.kind == "Mul" and len(self.users[before.outputs[0]]) == 1:
                        scalars = [self.scalar(i) for i in before.inputs]
                        if scalars.count(None) != 1:
                            break
                        factor *= scalars[scalars[0] is None]
                        node.inputs[k] = before.inputs[scalars[0] is not None]
                        before.kind = "Nothing"
                        before = by_output.get(node.inputs[k])
                node.attributes["factor"] = factor
        self.nodes = [n for n in self.nodes if n.kind not in ("Nothing", "Cast", "Identity")]
        self.users = self.use()

    @staticmethod
    def original(name, by_output):
        while name in by_output and by_output[name].kind in ("Identity", "Cast"):
            name = by_output[name].inputs[0]
        return name

    # Memory

    def constant(self, value):
        value = np.ascontiguousarray(value, dtype=np.float32)
        for buffer in self.constants:
            if buffer.value.shape == value.shape and np.array_equal(buffer.value, value):
                return buffer
        self.constants.append(Buffer(value.size, value))
        return self.constants[-1]

    def view(self, name):
        if name in self.views:
            return self.views[name]
        value = self.values[name]
        if name in self.eight_bits:
            # Unpacked in each run, which is quick, to keep the file small
            values, factors = self.eight_bits[name]
            output = self.new(values.shape)
            axis = next((i for i, n in enumerate(factors.shape) if n > 1), values.ndim - 1)
            outer = int(np.prod(values.shape[:axis]))
            inner = int(np.prod(values.shape[axis + 1 :]))
            size, steps = ([outer, values.shape[axis] * inner], [0, 1]) if inner == 1 else (None, None)
            if size is None:
                assert outer == 1
                size, steps = [values.shape[axis], inner], [1, 0]
            if factors.size == 1:
                steps = [0, 0]
            self.step(7, self.add_weights(values), output, size, View(self.constant(factors), (), ()), steps)
        else:
            buffer = self.constant(value)
            output = View(buffer, value.shape, steps_for(value.shape, range(value.ndim)))
        self.views[name] = output
        return output

    def new(self, shape, order=None):
        shape = tuple(int(n) for n in shape)
        return View(Buffer(int(np.prod(shape))), shape, steps_for(shape, order or range(len(shape))))

    def add_weights(self, values):
        self.weights.append(np.ascontiguousarray(values, dtype=np.int8).tobytes())
        self.weight_count += values.size
        return self.weight_count - values.size

    def step(self, *words):
        """Adds a step. Words are numbers, lists of them, views and buffers."""
        number, flat = len(self.steps), []
        for word in words:
            for w in word if isinstance(word, (list, tuple)) else [word]:
                if isinstance(w, View):
                    if w.buffer.value is None:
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
                if other.size > 1 and (is_limited or (other.shape + (1,) * 9)[axis - len(self.shapes[name]) + other.ndim] != count):
                    break
                other = other.reshape(-1).astype(np.float64)
                if kind == "Mul":
                    if is_limited and other[0] <= 0:
                        break
                    factors, bias = factors * other, bias * other
                    if is_limited:
                        after.low, after.high = after.low * other[0], after.high * other[0]
                else:
                    bias = bias + other
                    if is_limited:
                        after.low, after.high = after.low + other[0], after.high + other[0]
            elif kind == "BatchNormalization":
                if (after.low, after.high) != (-INFINITY, INFINITY):
                    break
                scale, shift, mean, variance = (self.values[i].astype(np.float64) for i in node.inputs[1:])
                scale = scale / np.sqrt(variance + node.attributes.get("epsilon", 1e-5))
                factors, bias = factors * scale, (bias - mean) * scale + shift
            elif kind == "Relu":
                after.low = max(after.low, 0.0)
            elif kind == "Clip":
                limits = [self.scalar(i) if i else None for i in node.inputs[1:]] + [None, None]
                after.low = max(after.low, -INFINITY if limits[0] is None else limits[0])
                after.high = min(after.high, INFINITY if limits[1] is None else limits[1])
            elif kind == "Sigmoid":
                if (after.low, after.high) != (-INFINITY, INFINITY):
                    break
                after.kind = 2
            self.done.add(id(node))
            name = node.outputs[0]
            if after.kind:
                return name, after, bias, factors
        if (after.low, after.high) == (-INFINITY, INFINITY):
            for find, kind in ((self.find_silu, 3), (self.find_gelu, 4)):
                nodes = find(name)
                if nodes:
                    self.done.update(id(n) for n in nodes)
                    after.kind = kind
                    return nodes[-1].outputs[0], after, bias, factors
        return name, after, bias, factors

    def find_silu(self, name):
        """x * sigmoid(x)"""
        kinds = {n.kind: n for n in self.users[name]}
        if set(kinds) != {"Sigmoid", "Mul"} or len(self.users[name]) != 2 or name in self.outputs:
            return None
        is_same = set(kinds["Mul"].inputs) == {name, kinds["Sigmoid"].outputs[0]}
        return [kinds["Sigmoid"], kinds["Mul"]] if is_same and self.single_user(kinds["Sigmoid"].outputs[0], "Mul") else None

    def find_gelu(self, name):
        """x * (erf(x / sqrt(2)) + 1) / 2"""
        kinds = {n.kind: n for n in self.users[name]}
        if set(kinds) != {"Div", "Mul"} or len(self.users[name]) != 2 or name in self.outputs:
            return None
        nodes = [kinds["Div"]]
        for kind in ("Erf", "Add", "Mul", "Mul"):
            nodes.append(self.single_user(nodes[-1].outputs[0], kind))
            if nodes[-1] is None:
                return None
        constants = [[self.scalar(i) for i in nodes[k].inputs] for k in (0, 2, 4)]
        constants = [b if a is None else a for a, b in constants]
        is_gelu = nodes[3] is kinds["Mul"] and None not in constants and np.allclose(constants, [2**0.5, 1, 0.5])
        return nodes if is_gelu else None

    def right_matrix(self, name, rows_first, factor=1.0):
        """The weights of a product as (values, factors of rows, factors of columns). `rows_first` brings an array into the shape
        of the matrix, with one column for each number of the output."""
        if name in self.eight_bits:
            values, factors = self.eight_bits[name]
        else:
            # Numbers without 8-bit weights: two constants whose product is close enough do not exist, so keep them
            return None
        shape = [1 if n == 1 else values.shape[i] for i, n in enumerate(factors.shape)] or [1] * values.ndim
        full = np.broadcast_to(factors.reshape(shape), values.shape)
        values, full = rows_first(values), rows_first(full).astype(np.float64)
        if (full == full[:1]).all():
            return values, None, full[0] * factor
        assert (full == full[:, :1]).all()
        return values, full[:, 0], np.full(values.shape[1], factor)

    def product(self, left, name, rows_first, bias, output_name, axis, parts, size, make_output, factor=1.0):
        """Emits a product of rows of `left` and constant weights.

        `size` is the number of rows, in two dimensions, and `left` has a view with these two dimensions and the numbers of a row.
        `make_output` gets the name of the output and returns its view, and the view with rows and columns.
        """
        values = self.values[name]
        weights = self.right_matrix(name, rows_first, factor)
        count = rows_first(values).shape[1]
        bias = np.zeros(count) if bias is None else np.broadcast_to(self.values[bias].reshape(-1), count).astype(np.float64)
        factors = weights[2] if weights else np.full(count, factor)
        merged, after, bias, factors = self.merge_after(output_name, axis, count, bias, factors)
        view, output = make_output(merged)
        whole = -(-count // COLUMNS) * COLUMNS
        padded = lambda x: np.pad(x, (0, whole - count))
        if weights:
            strips = np.zeros((values.size // count, whole), np.int8)
            strips[:, :count] = weights[0]
            strips = strips.reshape(len(strips), -1, COLUMNS).transpose(1, 0, 2)
            rows = NOTHING if weights[1] is None else View(self.constant(weights[1]), (), ())
            columns = View(self.constant(padded(factors)), (), ())
            right = [0, self.add_weights(strips), columns, rows]
        else:
            right = View(self.constant(rows_first(values) * factors), (), ())
            right = [1, right, 0, count, 1, np.float32(1)]
        has_bias = np.any(bias)
        self.step(
            0,
            [1, *size, count],
            [left, 0, left.steps[0], left.steps[1]],
            [output, 0, output.steps[0], output.steps[1]],
            View(self.constant(padded(bias)), (), ()) if has_bias else NOTHING,
            after.words(),
            len(parts),
            [n for part in parts for n in part],
            right,
        )
        self.views[merged] = view

    def matrix_product(self, node):
        """MatMul or Gemm"""
        a, b, *rest = node.inputs
        left = self.view(a)
        is_turned = node.attributes.get("transB", 0)
        assert not node.attributes.get("transA", 0)
        shape = self.shapes[node.outputs[0]]
        if b in self.values:
            values = self.values[b]
            is_vector = values.ndim == 1
            rows_first = lambda x: x.reshape(-1, 1) if is_vector else x.T if is_turned else x
            depth, count = rows_first(values).shape
            left = self.rows_of(left, depth)
            left = left.reshaped((1, -1 if left.shape[-1] == 0 else int(np.prod(left.shape[:-1])), depth)) or self.contiguous(left).reshaped(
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
            self.product(left, b, rows_first, bias, node.outputs[0], len(shape) - 1, [(0, depth)], size, make_output, node.attributes.get("factor", 1.0))
            return
        # Two arrays that the model has computed: one product for each index of the dimensions in front
        right = self.view(b)
        left = self.rows_of(left, left.shape[-1])
        name, after, bias, factors = self.merge_after(node.outputs[0], len(shape) - 1, shape[-1], np.zeros(1), np.full(1, node.attributes.get("factor", 1.0)))
        output = self.place_for(name, shape)
        front = [n for n in shape[:-2] if n > 1]
        assert len(front) <= 1 and factors.size == 1 and not np.any(bias)
        axis = next((i for i, n in enumerate(shape[:-2]) if n > 1), 0)
        batch = lambda view: view.expanded(shape[:-2] + view.shape[-2:]).steps[axis] if front else 0
        self.step(
            0,
            [front[0] if front else 1, 1, shape[-2], shape[-1]],
            [left, batch(left), 0, left.steps[-2]],
            [output, batch(output), 0, output.steps[-2]],
            NOTHING,
            after.words(),
            [1, 0, left.shape[-1]],
            [1, right, batch(right), right.steps[-2], right.steps[-1], np.float32(factors[0])],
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
        strides, dilations = attributes.get("strides", [1, 1]), attributes.get("dilations", [1, 1])
        top, left, bottom, right = attributes.get("pads", [0, 0, 0, 0])
        view = self.pad(self.channels_last(view), (top, left, bottom, right))
        shape = self.shapes[node.outputs[0]]
        assert attributes.get("group", 1) == 1
        channels = view.shape[1]
        parts = []
        for i in range(kernel[0]):
            for j in range(kernel[1]):
                start = i * dilations[0] * view.steps[2] + j * dilations[1] * view.steps[3]
                if parts and parts[-1][0] + parts[-1][1] == start:
                    parts[-1] = (parts[-1][0], parts[-1][1] + channels)
                else:
                    parts.append((start, channels))
        rows = View(view.buffer, (*shape[2:], channels), (view.steps[2] * strides[0], view.steps[3] * strides[1], 1), view.offset)

        def make_output(name):
            output = self.new(shape, (0, 2, 3, 1))
            return output, output.permuted((0, 2, 3, 1)).sliced(0, 0, 1).reshaped((*shape[2:], shape[1])) or None

        rows_first = lambda x: x.transpose(2, 3, 1, 0).reshape(-1, x.shape[0])
        self.product(rows, w, rows_first, rest[0] if rest else None, node.outputs[0], 1, parts, shape[2:], make_output)

    def channels_last(self, view):
        return view if view.steps[1] == 1 else self.contiguous(view, (0, 2, 3, 1))

    def pad(self, view, pads):
        assert not any(pads), "not yet"
        return view

    MatMul = Gemm = matrix_product

    # The other operators

    def LayerNormalization(self, node):
        view = self.contiguous(self.view(node.inputs[0]))
        count = view.shape[-1]
        assert count % 4 == 0 and node.attributes.get("axis", -1) == -1
        output = self.new(view.shape)
        scale, bias = (View(self.constant(self.values[i]), (), ()) for i in node.inputs[1:])
        self.step(6, int(np.prod(view.shape[:-1])), count, view, output, scale, bias, np.float32(node.attributes.get("epsilon", 1e-5)))
        self.views[node.outputs[0]] = output

    def Softmax(self, node):
        view = self.view(node.inputs[0])
        assert node.attributes.get("axis", -1) in (-1, len(view.shape) - 1)
        output = self.contiguous(view)
        if output.buffer is view.buffer and len(self.users[node.inputs[0]]) > 1:
            output = self.copy(view, self.new(view.shape))
        self.step(5, int(np.prod(view.shape[:-1])), view.shape[-1], output)
        self.views[node.outputs[0]] = output

    def combine(self, node):
        kind = {"Add": 0, "Sub": 1, "Mul": 2, "Div": 3, "Min": 4, "Max": 5, "Greater": 6}[node.kind]

        shape = self.shapes[node.outputs[0]]
        a, b = (self.view(i) for i in node.inputs)
        main = a if int(np.prod(a.shape)) >= int(np.prod(b.shape)) else b
        a, b = a.expanded(shape), b.expanded(shape)
        output = self.new(shape, main.expanded(shape).order)
        size, steps = merge_dimensions(shape, [a.steps, b.steps, output.steps])
        self.step(2, kind, size, a, b, output, *steps)
        self.views[node.outputs[0]] = output

    Add = Sub = Mul = Div = Min = Max = Greater = combine

    def slow_map(self, node):
        kind = {"Log": 0, "Sin": 1, "Cos": 2, "Abs": 3, "Sqrt": 4, "Exp": 5}[node.kind]
        view = self.view(node.inputs[0])
        output = self.new(view.shape, view.order)
        size, steps = merge_dimensions(view.shape, [view.steps, output.steps])
        self.step(3, kind, size, view, output, *steps)
        self.views[node.outputs[0]] = output

    Log = Sin = Cos = Abs = Sqrt = Exp = slow_map

    def Concat(self, node):
        shape, axis = self.shapes[node.outputs[0]], node.attributes["axis"]
        views = [self.view(i) for i in node.inputs]
        output = self.new(shape, max(views, key=lambda v: np.prod(v.shape)).order)
        start = 0
        for view in views:
            self.copy(view, output.sliced(axis, start, view.shape[axis]))
            start += view.shape[axis]
        self.views[node.outputs[0]] = output

    # Other views of the same numbers

    def Reshape(self, node):
        view, shape = self.view(node.inputs[0]), self.shapes[node.outputs[0]]
        self.views[node.outputs[0]] = view.reshaped(shape) or self.contiguous(view).reshaped(shape)

    Squeeze = Unsqueeze = Flatten = Reshape

    def Transpose(self, node):
        self.views[node.outputs[0]] = self.view(node.inputs[0]).permuted(node.attributes["perm"])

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
            view = view.sliced(axis, int(min(start + size if start < 0 else start, size)), count, int(step))
        self.views[node.outputs[0]] = view

    def Gather(self, node):
        view, index, axis = self.view(node.inputs[0]), self.values[node.inputs[1]], node.attributes.get("axis", 0)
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
            self.views[name] = View(inputs, shape, steps_for(shape, range(len(shape))), at)
            at += size
        for node in self.nodes:
            if id(node) in self.done:
                continue
            if not hasattr(self, node.kind):
                raise NotImplementedError(f"{node.kind} {node.outputs[0]}")
            getattr(self, node.kind)(node)
        outputs = Buffer(sum(int(np.prod(self.shapes[name])) for name in self.outputs), pinned=True)
        at = 0
        for name in self.outputs:
            shape = self.shapes[name]
            self.copy(self.view(self.outputs_of[name]), View(outputs, shape, steps_for(shape, range(len(shape))), at))
            at += int(np.prod(shape))
        outputs.last = len(self.steps)
        return self.write(inputs, outputs)

    def plan(self, start):
        """Gives each buffer a place that no other one uses at the same time: the largest buffers choose first."""
        buffers = {id(w.buffer): w.buffer for step in self.steps for w in step if isinstance(w, View) and w.buffer.value is None}
        placed = []
        for buffer in sorted(buffers.values(), key=lambda b: -b.size):
            taken = sorted((b.place, b.place + b.size) for b in placed if b.first <= buffer.last and buffer.first <= b.last)
            at = start
            for begin, end in taken:
                if at + buffer.size <= begin:
                    break
                at = max(at, -(-end // 16) * 16)
            buffer.place = at
            placed.append(buffer)
        return max(b.place + b.size for b in placed)

    def write(self, inputs, outputs):
        is_half = lambda b: np.array_equal(b.value.astype(np.float16).astype(np.float32), b.value)
        with np.errstate(over="ignore"):
            halves = [b for b in self.constants if is_half(b)]
        others = [b for b in self.constants if not any(b is h for h in halves)]
        parts, at = [], 0
        for group, kind in ((others, np.float32), (halves, np.float16)):
            values = []
            for buffer in group:
                buffer.place = at
                size = -(-buffer.size // 4) * 4  # Each constant is at a multiple of 16 bytes
                values.append(np.pad(buffer.value.reshape(-1), (0, size - buffer.size)).astype(kind))
                at += size
            parts.append(np.concatenate(values) if values else np.zeros(0, kind))
        size = self.plan(-(-at // 16) * 16)
        words = []
        for step in self.steps:
            for word in step:
                if isinstance(word, View):
                    words.append(word.buffer.place + word.offset)
                elif isinstance(word, np.float32):
                    words.append(int(word.view(np.uint32)))
                else:
                    words.append(int(word))
        weights = b"".join(self.weights)
        header = [MAGIC, len(words), parts[1].size, parts[0].size, len(weights), size, inputs.place, inputs.size, outputs.place, outputs.size]
        self.summary = f"{len(self.steps)} steps, {at / 1e6:.2f} M constants, {(size - at) * 4 / 1e6:.1f} MB for the numbers of a run"
        return np.array(header + words, np.uint32).tobytes() + parts[0].tobytes() + parts[1].tobytes() + weights


if __name__ == "__main__":
    source, target = sys.argv[1:]
    converter = Converter(onnx.load(source))
    content = converter.convert()
    with open(target, "wb") as file:
        file.write(content)
    print(target, converter.summary, f"{len(content) / 1e6:.2f} MB")
