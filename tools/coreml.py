#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["coremltools==9.0", "numpy>=2", "onnx==1.24.0", "onnxsim==0.9.0"]
# ///
"""Convert beaker's released models to Core ML "plans", which beaker uses to run them on the GPU of a Mac.

    tools/coreml.py detect|small_detect|cutout|any_subject|identify [--model FILE.onnx] [--package FOLDER]

This writes `beaker/src/engines/coreml/MODEL.plan`, which is embedded in the binary. A plan is a compiled Core ML model
without its weights. It contains the position of each weight in the released ONNX file instead, so that users don't have
to download the weights twice. `beaker/src/engines/coreml.rs` combines the plan and the weights on the user's Mac.

The file format of a plan is a line of JSON that describes the model, followed by compressed data: another line of JSON
that lists the files and the weights, the files themselves, and the weights that are not in the ONNX file.

After creating a plan, compare its output with that of ONNX Runtime on a Mac:

    cargo nextest run --cargo-profile fast --lib --run-ignored only the_gpu_says_the_same

This script needs the `coremlcompiler` from Xcode. Use `--package` to keep the .mlpackage as well, which you can open in
Xcode.

The operations are the same as in the ONNX file, but with 16-bit floats instead of 32-bit ones. Coordinates are an
exception, because 16 bits only allow a precision of about 1/2000 of the size of the photo. `evaluation/speed/` measures
how this affects the results.
"""

import argparse
import hashlib
import json
import lzma
import re
import struct
import subprocess
import tempfile
from pathlib import Path

import coremltools as ct
import numpy as np
import onnx
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.converters.mil.mil.block import curr_block
from onnx import helper, numpy_helper
from onnxsim import simplify

PLANS = Path(__file__).parent.parent / "beaker/src/engines/coreml"
CACHE = Path.home() / "Library/Caches/onnx-models"
TARGET = ct.target.macOS15  # the first version with `scaled_dot_product_attention`

# The released file, the shapes of inputs with a variable size, and the operations that need 32 bits, which are identified
# by the name of their first output. DELICATE stands for those that `Converter.is_delicate` finds without names, because
# tools/shrink.py may shorten the names.
DELICATE = "delicate"
MODELS = {
    # A preview of the next detector, so pass the file with `--model`
    "small_detect": ("small-detector-preview-672.onnx", None, DELICATE),
    "detect": (
        "bird-orientation-detector-v2.1.0-1320f5f27b3682a1837531ac303c54ea.onnx",
        None,
        r"^/transformer/[A-Z]|^/[A-Z]\w*$|^boxes$|/embeddings/"
        r"|cross_attn/(Add|Mul|Sub|Div|Slice|Unsq|Gather|Transpose_1_|Reshape_4_)"
        # The pose and the habitat, which are averages over 1296 patches
        r"|^heads/",
    ),
    "cutout": (
        "bird-cutout-768-f67809ebe33d592aea3d6ba982b127a1.onnx",
        None,
        # The bounding box, which 16 bits would move by up to 1/5 of a pixel
        r"^/model/(Unsqueeze|Split|Sub_[1-5]_|Min_|Mul_|Add_(1_)?output|Clip_)",
    ),
    "any_subject": (
        "birefnet-lite-768-8-bit-466128ea8a8ad1c282b6338b65ef0d05.onnx",
        None,
        None,
    ),
    "identify": (
        "bird-species-model-v1.0.0-d21f1df4a77821702f722920355fee03.onnx",
        {"photo": [1, 3, 336, 336], "place": [1, 3]},
        # With 16 bits, locations change by up to 7 km, which can change the most likely species
        r"^/place/|^/Slice|^/IsNaN",
    ),
}


class Rank6:
    """Removes a dimension of size 1 from a tensor with 6 dimensions, because Core ML only supports 5."""

    def __init__(self, value, one: int):
        self.value, self.one = value, one

    @property
    def shape(self) -> tuple[int, ...]:
        shape = list(self.value.shape)
        shape.insert(self.one, 1)
        return tuple(shape)


def is_known(*values) -> bool:
    return all(v is None or isinstance(v, np.ndarray) for v in values)


def constant(value):
    """Converts NumPy arrays to a type that Core ML supports. Returns anything else unchanged."""
    if not isinstance(value, np.ndarray):
        return value
    narrow = {np.dtype(np.int64): np.int32, np.dtype(np.float64): np.float32}
    value = value.astype(narrow.get(value.dtype, value.dtype))
    return value if value.ndim else value[()]


class Converter:
    """Converts the operations of an ONNX graph to a Core ML program, one by one."""

    def __init__(self, graph: onnx.GraphProto):
        self.graph = graph
        self.weights = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
        self.inputs = [v for v in graph.input if v.name not in self.weights]
        self.maker = {output: node for node in graph.node for output in node.output}
        self.chosen = set()  # names of the values that depend on a `TopK`
        self.delicate = (
            set()
        )  # the first outputs of the operations for which `is_delicate`
        self.origin = {}  # name of a Core ML operation -> first output of the ONNX operation that it comes from

    def program(self):
        def body(*arguments):
            self.values = dict(self.weights)
            self.values |= {
                v.name: a for v, a in zip(self.inputs, arguments, strict=True)
            }
            self.before_reshape = {}
            for node in self.graph.node:
                self.convert(node)
            outputs = [output.name for output in self.graph.output]
            return tuple(
                mb.identity(x=self.values[name], name=name) for name in outputs
            )

        names = ", ".join(
            v.name for v in self.inputs
        )  # Core ML gets the names of the inputs from the signature
        scope = {"body": body}
        exec(f"def main({names}): return body({names})", scope)

        def shape(v):
            return [d.dim_value for d in v.type.tensor_type.shape.dim]

        inputs = [mb.TensorSpec(shape=shape(v), dtype=types.fp32) for v in self.inputs]
        return mb.program(input_specs=inputs, opset_version=TARGET)(scope["main"])

    def convert(self, node: onnx.NodeProto) -> None:
        step = getattr(self, node.op_type, None)
        if step is None:
            raise SystemExit(f"no rule for {node.op_type} ({node.output[0]})")
        inputs = [self.values[name] if name else None for name in node.input]
        attributes = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        self.node = node
        block = curr_block()
        before = len(block.operations)
        outputs = step(*inputs, **attributes)
        for operation in list(block.operations)[before:]:
            self.origin[operation.name] = node.output[0]
        if not isinstance(outputs, (list, tuple)):
            outputs = [outputs]
        self.values |= dict(zip(node.output, outputs))
        if node.op_type == "TopK" or self.chosen & set(node.input):
            self.chosen |= set(node.output)
        if self.is_delicate(node, outputs[0], list(block.operations)[before:]):
            self.delicate.add(node.output[0])

    def is_delicate(self, node, output, operations) -> bool:
        """Whether 16 bits would noticeably change the results of a detector like D-FINE. `evaluation/speed/` has numbers."""
        # Boxes, and everything else that is computed for the chosen queries
        if node.output[0] in self.chosen:
            return True
        # The scores can reach 20,000, where 16-bit floats are 16 apart
        if any(o.op_type == "scaled_dot_product_attention" for o in operations):
            return True
        # The first layers, whose errors affect all others. Their maps have at least 1/4 of the photo's resolution
        width = self.inputs[0].type.tensor_type.shape.dim[-1].dim_value
        return len(output.shape) == 4 and output.shape[-1] * 4 >= width

    # Arithmetic ---------------------------------------------------------------------------------------

    @staticmethod
    def _two(step, same_in_numpy):
        def rule(self, x, y):
            if is_known(x, y):
                return np.asarray(same_in_numpy(x, y))
            if isinstance(x, Rank6) or isinstance(y, Rank6):
                bare = []
                for v in (x, y):
                    assert v.one == 0 if isinstance(v, Rank6) else v.size == 1
                    bare.append(
                        v.value if isinstance(v, Rank6) else constant(v.reshape(()))
                    )
                return Rank6(step(x=bare[0], y=bare[1]), 0)
            return step(x=constant(x), y=constant(y))

        return rule

    @staticmethod
    def _one(step, same_in_numpy=None):
        def rule(self, x):
            return np.asarray(same_in_numpy(x)) if is_known(x) else step(x=x)

        return rule

    Add = _two(mb.add, np.add)
    Sub = _two(mb.sub, np.subtract)
    Mul = _two(mb.mul, np.multiply)
    Div = _two(mb.real_div, lambda x, y: np.divide(x, y).astype(x.dtype))
    Min = _two(mb.minimum, np.minimum)
    Max = _two(mb.maximum, np.maximum)
    And = _two(mb.logical_and, np.logical_and)
    Greater = _two(mb.greater, np.greater)
    Not = _one(mb.logical_not, np.logical_not)
    Sqrt = _one(mb.sqrt, np.sqrt)
    Exp = _one(mb.exp, np.exp)
    Sin = _one(mb.sin, np.sin)
    Cos = _one(mb.cos, np.cos)
    Erf = _one(mb.erf)
    Relu = _one(mb.relu)
    Sigmoid = _one(mb.sigmoid)
    Abs = _one(mb.abs, np.abs)

    def Pow(self, x, y):
        if is_known(x, y):
            return np.asarray(np.power(x, y).astype(x.dtype))
        return mb.square(x=x) if float(y) == 2 else mb.pow(x=x, y=constant(y))

    def Clip(self, x, low=None, high=None):
        if is_known(x):
            return np.clip(x, low, high)
        if high is None:
            return mb.maximum(x=x, y=constant(low))
        return mb.clip(x=x, alpha=float(low), beta=float(high))

    def Log(self, x):
        return mb.log(x=x, epsilon=0.0)

    def IsNaN(self, x):
        return mb.not_equal(x=x, y=x)

    def Gelu(self, x, approximate):
        assert approximate == b"none"
        return mb.gelu(x=x, mode="EXACT")

    def Softmax(self, x, axis=-1):
        return mb.softmax(x=x, axis=axis)

    def LayerNormalization(self, x, scale, bias=None, axis=-1, epsilon=1e-5, **_):
        rank = len(x.shape)
        bias = np.zeros_like(scale) if bias is None else bias
        axes = list(range(axis % rank, rank))
        return mb.layer_norm(x=x, axes=axes, gamma=scale, beta=bias, epsilon=epsilon)

    def BatchNormalization(self, x, scale, bias, mean, variance, epsilon=1e-5, **_):
        return mb.batch_norm(
            x=x, gamma=scale, beta=bias, mean=mean, variance=variance, epsilon=epsilon
        )

    def Cast(self, x, to):
        if is_known(x):
            return x.astype(helper.tensor_dtype_to_np_dtype(to))
        kinds = {1: "fp32", 6: "int32", 7: "int32", 9: "bool", 10: "fp32"}
        is_float = x.dtype in (types.fp32, types.fp16)
        return x if is_float and to in (1, 10) else mb.cast(x=x, dtype=kinds[to])

    def Where(self, condition, x, y):
        if is_known(condition, x, y):
            return np.where(condition, x, y)
        if is_known(condition, x) and not x.any():
            return mb.mul(x=y, y=(~condition).astype(np.float32))
        x, y = (mb.const(val=constant(v)) if is_known(v) else v for v in (x, y))
        return mb.select(cond=condition, a=x, b=y)

    @staticmethod
    def _reduce(step):
        def rule(self, x, axes=None, keepdims=1, noop_with_empty_axes=0):
            axes = None if axes is None else [int(a) for a in axes]
            return step(x=x, axes=axes, keep_dims=bool(keepdims))

        return rule

    ReduceMean = _reduce(mb.reduce_mean)
    ReduceMax = _reduce(mb.reduce_max)
    ReduceSum = _reduce(mb.reduce_sum)

    # Matrices -----------------------------------------------------------------------------------------

    def MatMul(self, x, y):
        if is_known(x, y):
            return x @ y
        whole = self._attention()
        if whole is not None:
            return whole
        if is_known(y) and y.ndim == 1:
            sums = mb.linear(x=x, weight=y[None].astype(np.float32))
            return mb.squeeze(x=sums, axes=[-1])
        if is_known(y) and y.ndim == 2:
            return mb.linear(x=x, weight=y.T.astype(np.float32).copy())
        return mb.matmul(x=constant(x), y=constant(y))

    def Gemm(self, x, y, bias=None, alpha=1.0, beta=1.0, transA=0, transB=0):
        assert (alpha, beta, transA) == (1, 1, 0)
        weight = (y if transB else y.T).astype(np.float32).copy()
        source = self.before_reshape.get(x, x)
        if source.shape[-1] != x.shape[-1]:
            source = x
        extra = {}
        if bias is not None:
            extra["bias"] = np.broadcast_to(bias, weight.shape[:1]).copy()
        result = mb.linear(x=source, weight=weight, **extra)
        if source is x:
            return result
        # onnxsim flattens x for this operation. If the next one restores the shape, we can skip both
        flat = mb.reshape(x=result, shape=[x.shape[0], weight.shape[0]])
        self.before_reshape[flat] = result
        return flat

    def _attention(self):
        """Converts softmax(q k' / sqrt(d) + bias) v to a single attention operation, which is faster on the GPU."""

        def known(name):
            value = self.values[name]
            return value if is_known(value) else None

        softmax = self.maker.get(self.node.input[0])
        if softmax is None or softmax.op_type != "Softmax":
            return None
        name, bias = softmax.input[0], None
        while self.maker[name].op_type in ("Reshape", "Add"):
            step = self.maker[name]
            if step.op_type == "Add":
                more = known(step.input[1])
                if more is None:
                    return None
                more = more.reshape(more.shape[-4:]) if more.ndim == 5 else more
                bias = more if bias is None else bias + more
            name = step.input[0]
        product = self.maker[name]
        if product.op_type != "MatMul":
            return None
        scale, sides = 1.0, []
        for name in product.input:
            step = self.maker[name]
            factor = known(step.input[1]) if step.op_type == "Mul" else None
            if factor is not None and factor.size == 1:
                scale *= float(factor.reshape(-1)[0])
                name = step.input[0]
            sides.append(self.values[name])
        query, key = sides
        if abs(scale * query.shape[-1] ** 0.5 - 1) > 1e-4:
            return None
        value = constant(self.values[self.node.input[1]])
        value = mb.const(val=value) if is_known(value) else value
        extra = {} if bias is None else {"attn_mask": bias.astype(np.float32)}
        rank = len(key.shape)
        key = mb.transpose(x=key, perm=[*range(rank - 2), rank - 1, rank - 2])
        return mb.scaled_dot_product_attention(
            query=query, key=key, value=value, **extra
        )

    # Shapes -------------------------------------------------------------------------------------------

    def Reshape(self, x, shape, allowzero=0):
        shape = [x.shape[i] if s == 0 else int(s) for i, s in enumerate(shape)]
        if is_known(x):
            return x.reshape(shape)
        if -1 in shape:
            shape[shape.index(-1)] = int(np.prod(x.shape) // -np.prod(shape))
        x = x.value if isinstance(x, Rank6) else x
        source = self.before_reshape.get(x, x)
        if tuple(shape) == tuple(source.shape):
            return source
        if len(shape) == 6:
            one = shape.index(1)
            del shape[one]
            return Rank6(mb.reshape(x=source, shape=shape), one)
        result = mb.reshape(x=source, shape=shape)
        self.before_reshape[result] = source
        return result

    def Flatten(self, x, axis=1):
        return self.Reshape(x, np.array([int(np.prod(x.shape[:axis])), -1]))

    def Transpose(self, x, perm):
        if is_known(x):
            return x.transpose(perm)
        if isinstance(x, Rank6):
            inner = [p - (p > x.one) for p in perm if p != x.one]
            return Rank6(mb.transpose(x=x.value, perm=inner), perm.index(x.one))
        return mb.transpose(x=x, perm=perm)

    def Unsqueeze(self, x, axes):
        axes = [int(a) for a in axes]
        if is_known(x):
            return np.expand_dims(x, tuple(axes))
        if len(x.shape) + len(axes) == 6:
            assert x.shape[0] == 1 and min(axes) > 0
            x = mb.squeeze(x=x, axes=[0])
            return Rank6(mb.expand_dims(x=x, axes=[a - 1 for a in axes]), 0)
        return mb.expand_dims(x=x, axes=axes)

    def Squeeze(self, x, axes):
        axes = [int(a) for a in axes]
        return np.squeeze(x, tuple(axes)) if is_known(x) else mb.squeeze(x=x, axes=axes)

    def Concat(self, *values, axis):
        if is_known(*values):
            return np.concatenate(values, axis)
        values = [mb.const(val=constant(v)) if is_known(v) else v for v in values]
        return mb.concat(values=values, axis=axis)

    def Split(self, x, sizes=None, axis=0, num_outputs=None):
        parts = len(self.node.output)
        sizes = [x.shape[axis] // parts] * parts if sizes is None else sizes
        return mb.split(x=x, split_sizes=[int(s) for s in sizes], axis=axis)

    def Tile(self, x, repeats):
        if is_known(x):
            return np.tile(x, repeats)
        return mb.tile(x=x, reps=[int(r) for r in repeats])

    def Pad(self, x, pads, value=None, axes=None, mode=b"constant"):
        assert mode == b"constant" and axes is None
        rank = len(pads) // 2
        if not pads.any():
            return mb.identity(x=x)
        pads = [int(p) for i in range(rank) for p in (pads[i], pads[rank + i])]
        return mb.pad(x=x, pad=pads, mode="constant", constant_val=0.0)

    def _part(self, x, axis, start, end, step=1, squeeze=False):
        rank = len(x.shape)
        begin, stop, stride = [0] * rank, list(x.shape), [1] * rank
        begin[axis], stop[axis], stride[axis] = start, end, step
        extra = {"squeeze_mask": [i == axis for i in range(rank)]} if squeeze else {}
        return mb.slice_by_index(x=x, begin=begin, end=stop, stride=stride, **extra)

    def Slice(self, x, starts, ends, axes=None, steps=None):
        axes = range(len(starts)) if axes is None else axes
        steps = [1] * len(starts) if steps is None else steps
        for start, end, axis, step in zip(starts, ends, axes, steps, strict=True):
            axis = int(axis) % len(x.shape)
            start, end, step = slice(int(start), int(end), int(step)).indices(
                x.shape[axis]
            )
            assert step > 0
            if is_known(x):
                x = x[(slice(None),) * axis + (slice(start, end, step),)]
            elif isinstance(x, Rank6):
                assert x.one == 0 and axis > 0
                x = Rank6(self._part(x.value, axis - 1, start, end, step), 0)
            else:
                x = self._part(x, axis, start, end, step)
        return x

    def Gather(self, x, indices, axis=0):
        if is_known(x, indices):
            return np.asarray(np.take(x, indices, axis))
        if isinstance(x, Rank6):
            assert x.one == 0 and axis % 6 > 0 and indices.ndim == 0
            inner = self.Gather(x.value, indices, axis % 6 - 1)
            return mb.expand_dims(x=inner, axes=[0])
        axis %= len(x.shape)
        if not is_known(indices):
            return mb.gather(x=constant(x), indices=indices, axis=axis)
        size = x.shape[axis]
        indices = np.where(indices < 0, indices + size, indices)
        if indices.ndim == 0:
            return self._part(x, axis, int(indices), int(indices) + 1, squeeze=True)
        if indices.ndim == 1:
            first = int(indices[0])
            count = len(indices)
            if (indices == first + np.arange(count)).all():
                return self._part(x, axis, first, first + count)
            if count == size and (indices == (first + np.arange(size)) % size).all():
                # This is the cyclic shift of the windows in Swin. Two slices are faster than a gather over all rows
                parts = [self._part(x, axis, *p) for p in ((first, size), (0, first))]
                return mb.concat(values=parts, axis=axis)
        return mb.gather(x=x, indices=constant(indices), axis=axis)

    def GatherElements(self, x, indices, axis=0):
        return mb.gather_along_axis(x=x, indices=indices, axis=axis)

    def TopK(self, x, k, axis=-1, largest=1, sorted=1):
        return mb.topk(x=x, k=int(k[0]), axis=axis, ascending=not largest)[:2]

    def Constant(self, value):
        return np.asarray(numpy_helper.to_array(value))

    # Images -------------------------------------------------------------------------------------------

    def Conv(
        self,
        x,
        weight,
        bias=None,
        strides=(1, 1),
        dilations=(1, 1),
        group=1,
        pads=(0,) * 4,
        **_,
    ):
        extra = {} if bias is None else {"bias": bias}
        return mb.conv(
            x=x,
            weight=weight,
            strides=list(strides),
            dilations=list(dilations),
            groups=group,
            pad_type="custom",
            pad=[pads[0], pads[2], pads[1], pads[3]],
            **extra,
        )

    @staticmethod
    def _pool(step, x, how, **extra):
        assert how.get("dilations", [1, 1]) == [1, 1]
        pads, kernel, strides = how["pads"], how["kernel_shape"], how["strides"]
        for k in (0, 1):  # Otherwise `ceil_mode` changes the size of the output
            assert (x.shape[2 + k] + pads[k] + pads[2 + k] - kernel[k]) % strides[
                k
            ] == 0
        return step(
            x=x,
            kernel_sizes=kernel,
            strides=strides,
            pad_type="custom",
            pad=[pads[0], pads[2], pads[1], pads[3]],
            **extra,
        )

    def MaxPool(self, x, **how):
        return self._pool(mb.max_pool, x, how)

    def AveragePool(self, x, **how):
        assert not any(how["pads"])
        return self._pool(mb.avg_pool, x, how)

    def DepthToSpace(self, x, blocksize, mode):
        assert mode == b"CRD"
        return mb.pixel_shuffle(x=x, upscale_factor=blocksize)

    def Resize(self, x, _roi, scales, sizes=None, **how):
        if how["mode"] == b"nearest":
            assert how["coordinate_transformation_mode"] == b"asymmetric"
            assert how["nearest_mode"] == b"floor"
            rows, columns = (
                (int(s) for s in scales[2:])
                if sizes is None
                else (int(s) // n for s, n in zip(sizes[2:], x.shape[2:]))
            )
            return mb.upsample_nearest_neighbor(
                x=x, scale_factor_height=rows, scale_factor_width=columns
            )
        assert how["mode"] == b"linear"
        if how["coordinate_transformation_mode"] == b"half_pixel":
            assert sizes is None and (scales == [1, 1, 2, 2]).all()
            return mb.upsample_bilinear(
                x=x,
                scale_factor_height=2,
                scale_factor_width=2,
                align_corners=False,
                half_pixel_centers=True,
            )
        assert how["coordinate_transformation_mode"] == b"align_corners"
        rows, columns = (int(s) for s in sizes[2:])
        _, _, height, width = x.shape
        if (rows, columns) == (height, width):
            return x
        if (height, width) == (1, 1):
            return mb.tile(x=x, reps=[1, 1, rows, columns])
        if rows % height == 0 and columns % width == 0:
            return mb.upsample_bilinear(
                x=x,
                scale_factor_height=rows // height,
                scale_factor_width=columns // width,
                align_corners=True,
            )
        return mb.resize_bilinear(
            x=x,
            target_size_height=rows,
            target_size_width=columns,
            sampling_mode="STRICT_ALIGN_CORNERS",
        )

    def GridSample(
        self, x, grid, align_corners=0, mode=b"bilinear", padding_mode=b"zeros"
    ):
        assert (mode, padding_mode) == (b"bilinear", b"zeros")
        return mb.resample(
            x=x,
            coordinates=grid,
            sampling_mode="bilinear",
            padding_mode="constant",
            padding_value=0.0,
            coordinates_mode="normalized_minus_one_to_one",
            align_corners=bool(align_corners),
        )

    def DeformConv(self, x, weight, offsets, bias, mask, pads, **how):
        """Samples all the pixels that the kernel needs into one large image, and then applies a regular convolution."""
        assert how["strides"] == [1, 1] and how["dilations"] == [1, 1]
        assert how["group"] == how["offset_group"] == 1
        _, channels, height, width = x.shape
        count, _, *kernel = weight.shape
        points = kernel[0] * kernel[1]
        place = np.stack(
            np.meshgrid(*map(np.arange, (height, width)), indexing="ij"), -1
        )
        step = np.stack(np.meshgrid(*map(np.arange, kernel), indexing="ij"), -1)
        step = step.reshape(points, 1, 1, 2) - np.array(pads[:2])
        where = mb.reshape(x=offsets, shape=[points, 2, height, width])
        where = mb.transpose(x=where, perm=[0, 2, 3, 1])
        name = "exact_" + re.sub(r"\W", "_", self.node.output[0])
        where = mb.add(x=where, y=place[None].astype(np.float32), name=name + "_place")
        where = mb.add(x=where, y=step.astype(np.float32), name=name + "_step")
        where = mb.reverse(
            x=where, axes=[3], name=name + "_order"
        )  # from (y, x) to (x, y)
        where = mb.reshape(
            x=where, shape=[1, points * height, width, 2], name=name + "_shape"
        )
        seen = mb.resample(
            x=x,
            coordinates=where,
            sampling_mode="bilinear",
            padding_mode="constant",
            padding_value=0.0,
            coordinates_mode="unnormalized",
            align_corners=True,
        )
        seen = mb.reshape(x=seen, shape=[1, channels, points, height * width])
        mask = mb.reshape(x=mask, shape=[1, 1, points, height * width])
        seen = mb.mul(x=seen, y=mask)
        seen = mb.reshape(x=seen, shape=[1, channels * points, height, width])
        weight = weight.reshape(count, channels * points, 1, 1)
        return mb.conv(x=seen, weight=weight, bias=bias)


# The plan -------------------------------------------------------------------------------------------------


def keep_places_exact() -> None:
    """Keeps the coordinates for `resample` in 32 bits. With 16 bits, they would be off by up to 1/16 of a pixel in a
    feature map with a width of 192. `ct.convert` has no option for this, so we replace the class that it uses.
    """
    rounded = ct.transform.FP16ComputePrecision
    usual = rounded.should_cast_parameter

    def should_cast_parameter(self, op, param_name: str) -> bool:
        is_place = op.op_type == "resample" and param_name == "coordinates"
        return not is_place and usual(self, op, param_name)

    rounded.should_cast_parameter = should_cast_parameter


def compiled(program, exact, folder: Path, package: Path) -> dict[str, bytes]:
    """Reads the files of the compiled Core ML model. Returns a dict from file name to content."""
    keep_places_exact()
    model = ct.convert(
        program,
        minimum_deployment_target=TARGET,
        compute_precision=ct.transform.FP16ComputePrecision(
            op_selector=lambda step: not exact(step)
        ),
        convert_to="mlprogram",
        skip_model_load=True,
    )
    model.save(str(package))
    command = ["xcrun", "coremlcompiler", "compile", package, folder]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    root = folder / f"{package.stem}.mlmodelc"
    files = {str(p.relative_to(root)): p for p in root.rglob("*") if p.is_file()}
    # This file is not needed to run the model. It contains the time and the versions of the tools, so it would change
    # with every run
    return {
        name: p.read_bytes() for name, p in files.items() if name != "metadata.json"
    }


def unpacked(high: np.ndarray, low: np.ndarray, columns: int) -> np.ndarray:
    """The integers that `in_thirds` in tools/shrink.py has stored as digits of numbers with the base 40. Each number has
    two bytes, which are in separate tensors."""
    values = high.astype(np.int32) * 256 + low
    digits = values[..., None] // [1600, 40, 1] % 40 - 19
    return digits.reshape(len(values), -1)[:, :columns].astype(np.float32)


def tensors(model: onnx.ModelProto, file: bytes):
    """Returns the weights of the ONNX file and their positions. tools/shrink.py stores most of them as 8-bit integers with
    scales, and some as three integers from -19 to 19 in two bytes."""
    stored = {t.name: t for t in model.graph.initializer}
    kinds = {1: "f32", 2: "thirds", 3: "i8", 10: "f16"}

    def place(name):
        raw = stored[name].raw_data
        return file.index(raw) if raw else None

    uses = {}
    makers = {name: node for node in model.graph.node for name in node.output}
    for node in model.graph.node:
        for name in node.input:
            uses.setdefault(name, []).append(node)
    for name, tensor in stored.items():
        if tensor.data_type not in kinds or len(tensor.raw_data) < 256:
            continue
        values = numpy_helper.to_array(tensor)
        source = {"from": place(name), "type": kinds[tensor.data_type]}
        wide = values.astype(np.float32)
        if tensor.data_type in (2, 3):
            (times,) = uses[name]
            if tensor.data_type == 2:
                (join,) = uses[times.output[0]]
                if join.op_type != "Mul":
                    continue  # the low bytes, which are read together with the high ones
                (times,) = uses[join.output[0]]
                (low,) = (
                    makers[part].input[0]
                    for part in times.input
                    if part != join.output[0]
                )
                source["low"] = place(low)
                low = numpy_helper.to_array(stored[low])
            while times.op_type != "Mul":
                if times.op_type == "Slice":
                    columns = numpy_helper.to_array(stored[times.input[2]])
                    wide = unpacked(values, low, *columns)
                if times.op_type == "Reshape":
                    wide = wide.reshape(numpy_helper.to_array(stored[times.input[1]]))
                (times,) = uses[times.output[0]]
            scale = numpy_helper.to_array(stored[times.input[1]])
            wide = wide * scale
            source["scales"] = place(times.input[1])
            source["by_column"] = scale.shape[1] > 1
        yield source, wide


def normalisations(graph: onnx.GraphProto):
    """Returns the factors of each batch normalization, because Core ML multiplies them into the weights."""
    values = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    for node in graph.node:
        if node.op_type == "BatchNormalization":
            epsilon = helper.get_node_attr_value(node, "epsilon")
            scale, variance = values[node.input[1]], values[node.input[4]]
            yield scale / np.sqrt(variance + np.float32(epsilon))


def scaled(piece: bytes, sources, factors):
    """Finds the ONNX weights and factors that result in this part of the Core ML weights, except for rounding. Also
    returns the values that beaker will compute from them."""
    values = np.frombuffer(piece, np.float16)
    for source, wide in sources:
        if source["bits"] != 16 or wide.size != values.size:
            continue
        for factor in factors:
            if len(factor) != len(wide):
                continue
            ours = (wide * factor.reshape(-1, *[1] * (wide.ndim - 1))).astype(
                np.float16
            )
            if np.allclose(ours.reshape(-1), values, rtol=2e-3, atol=1e-7):
                return source | {
                    "factors": factor.astype(np.float32).tolist()
                }, ours.tobytes()
    return None


def recipe(
    weights: bytes, model: onnx.ModelProto, simple: onnx.ModelProto, file: bytes
):
    """Splits the Core ML weights into parts that can be computed from the ONNX file and the remaining bytes. Also returns
    the weights that result from combining both."""
    weights = bytearray(weights)
    factors = list(normalisations(simple.graph))
    known, sources = {}, []

    def digest(values):
        return hashlib.md5(values.tobytes()).digest()

    for source, wide in tensors(model, file):
        rows = wide.shape[0]
        columns = int(np.prod(wide.shape[1:2]))
        source |= {
            "rows": rows,
            "columns": columns,
            "depth": wide.size // (rows * columns),
        }
        sources.append((source | {"bits": 16}, wide))
        with np.errstate(over="ignore"):
            for to in (np.float16, np.float32):
                bits = 8 * to().nbytes
                known.setdefault(digest(wide.astype(to)), source | {"bits": bits})
                if wide.ndim == 2:
                    turned = source | {"bits": bits, "turned": True}
                    known.setdefault(digest(wide.T.astype(to)), turned)
    parts, literal, position = [], [], 0

    def copy(until):
        literal.append(bytes(weights[position:until]))

    count, _version = struct.unpack("<II", weights[:8])
    head = 64
    for _ in range(count):
        sentinel, _kind, size, start = struct.unpack("<IIQQ", weights[head : head + 24])
        assert sentinel == 0xDEADBEEF
        for pieces in (1, 3):  # queries, keys and values can be stored in one matrix
            if size % pieces:
                continue
            piece = size // pieces
            offsets = [start + k * piece for k in range(pieces)]
            found = [
                known.get(hashlib.md5(weights[at : at + piece]).digest())
                for at in offsets
            ]
            if all(found) and piece >= 256:
                for at, source in zip(offsets, found, strict=True):
                    copy(at)
                    parts.append(source | {"at": at})
                    position = at + piece
                break
        else:
            found = scaled(bytes(weights[start : start + size]), sources, factors)
            if found is not None:
                copy(start)
                source, weights[start : start + size] = found
                parts.append(source | {"at": start})
                position = start + size
        head = (start + size + 63) // 64 * 64
    copy(len(weights))
    return parts, b"".join(literal), bytes(weights)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("name", choices=MODELS)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--package", type=Path)
    parser.add_argument("--out", type=Path, default=PLANS)
    args = parser.parse_args()
    released, shapes, exact = MODELS[args.name]
    file = (args.model or CACHE / released).read_bytes()
    model = onnx.load_from_string(file)
    simple, _ = simplify(
        model,
        overwrite_input_shapes=shapes,
        skipped_optimizers=["fuse_matmul_add_bias_into_gemm"],
    )
    converter = Converter(simple.graph)
    program = converter.program()

    def is_exact(step) -> bool:
        origin = converter.origin.get(step.name, step.name)
        if step.name.startswith("exact_"):
            return True
        if exact == DELICATE:
            return origin in converter.delicate
        return bool(exact and re.search(exact, origin))

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        package = (args.package or folder) / f"{args.name}.mlpackage"
        files = compiled(program, is_exact, folder, package)
    weights = files.pop("weights/weight.bin")
    parts, literal, weights = recipe(weights, model, simple, file)

    def ranks(values):
        return [[v.name, len(v.type.tensor_type.shape.dim)] for v in values]

    sizes = [d.dim_value or -1 for d in model.graph.input[0].type.tensor_type.shape.dim]
    head = {
        "md5": hashlib.md5(file).hexdigest(),
        "shape": sizes,
        "bytes": sum(map(len, files.values())) + len(weights),
        "inputs": ranks(converter.inputs),
        "outputs": ranks(converter.graph.output),
    }
    plan = {
        "files": [[name, len(content)] for name, content in files.items()],
        "weights": len(weights),
        "weights_md5": hashlib.md5(weights).hexdigest(),
        "parts": parts,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"{args.name}.plan"
    rest = json.dumps(plan).encode() + b"\n" + b"".join(files.values()) + literal
    out.write_bytes(
        json.dumps(head).encode()
        + b"\n"
        + lzma.compress(rest, format=lzma.FORMAT_ALONE, preset=9)
    )
    print(
        f"{out}: {out.stat().st_size / 1e6:.2f} MB; {len(literal) / 1e6:.2f} of"
        f" {len(weights) / 1e6:.1f} MB of weights are not in the ONNX file"
    )


if __name__ == "__main__":
    main()
