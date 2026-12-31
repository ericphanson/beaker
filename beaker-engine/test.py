#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["numpy==2.5.2", "onnx==1.24.0", "onnxruntime==1.32.0", "pillow==12.2.0", "zstandard==0.25.0"]
# ///
"""Tests the converter, and products and convolutions of many sizes on this processor: test.py ENGINE_DIR, with the output of build.sh

The loops of src/product.rs differ in the number of rows and columns, and x86 and ARM processors use different ones, so this has to run
on both. The right results come from ONNX Runtime.
"""

import itertools
import sys
import tempfile
from pathlib import Path

import convert
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

LIMIT = 1e-5
random = np.random.default_rng(0)
x = random.normal(size=300_000).astype(np.float32)
nodes, constants, outputs, sizes = [], [], [], []


def constant(name, value):
    constants.append(numpy_helper.from_array(np.asarray(value), name))
    return name


def add(kind, inputs, name, **options):
    nodes.append(helper.make_node(kind, inputs, [name], **options))
    return name


def of_input(name, shape):
    """An array that is not known in advance"""
    size = int(np.prod(shape))
    start = int(random.integers(x.size - size + 1))
    ends = [constant(f"{name} {k}", [start + k * size]) for k in (0, 1)]
    flat = add("Slice", ["x", *ends, "first axis"], f"{name} flat")
    return add("Reshape", [flat, constant(f"{name} shape", np.array(shape))], name)


def rounded(name, shape, most, *factors):
    """Constant weights as they are in the files of beaker's models: whole numbers, and a factor for each row or column"""
    whole = add(
        "Cast",
        [
            constant(
                f"{name} whole",
                random.integers(-most, most + 1, shape).astype(np.int16),
            )
        ],
        f"{name} cast",
        to=1,
    )
    for k, of in enumerate(factors):
        factor = constant(
            f"{name} factor {k}",
            (random.uniform(0.5, 1, of) / most ** (1 / len(factors))).astype(
                np.float32
            ),
        )
        whole = add(
            "Mul", [whole, factor], name if k == len(factors) - 1 else f"{name} {k}"
        )
    return name


def output(name, size):
    outputs.append(add("Reshape", [name, "all"], f"{name} result"))
    sizes.append((name, size))


constant("all", [-1])
constant("first axis", [0])
for rows, columns, depth in itertools.product(
    (1, 2, 3, 4, 5, 6, 7, 9),
    (1, 3, 4, 7, 8, 12, 13, 16, 17, 33, 64, 150),
    (1, 5, 129, 500),
):
    size = f"{rows} x {columns} x {depth}"
    output(
        add(
            "MatMul",
            [
                of_input(f"a {size}", (rows, depth)),
                of_input(f"b {size}", (depth, columns)),
            ],
            f"inputs {size}",
        ),
        rows * columns,
    )
    many = [
        of_input(f"c {size}", (2, rows, depth)),
        of_input(f"d {size}", (2, depth, columns)),
    ]
    output(add("MatMul", many, f"batch {size}"), 2 * rows * columns)
    weights = constant(
        f"e {size}", random.normal(size=(depth, columns)).astype(np.float32)
    )
    output(
        add(
            "MatMul", [of_input(f"f {size}", (rows, depth)), weights], f"numbers {size}"
        ),
        rows * columns,
    )
    weights = rounded(f"g {size}", (depth, columns), 127, (1, columns))
    bias = constant(f"bias {size}", random.normal(size=columns).astype(np.float32))
    product = add(
        "MatMul", [of_input(f"h {size}", (rows, depth)), weights], f"product {size}"
    )
    output(
        add(
            "Relu",
            [add("Add", [product, bias], f"sum {size}")],
            f"8 bits, bias, limit {size}",
        ),
        rows * columns,
    )
    weights = rounded(f"i {size}", (columns, depth), 2000, (columns, 1), (1, depth))
    output(
        add(
            "Gemm",
            [of_input(f"j {size}", (rows, depth)), weights, bias],
            f"12 bits {size}",
            transB=1,
        ),
        rows * columns,
    )
for channels, kernel, stride in itertools.product(
    (1, 4, 15, 16, 35), (1, 3, 5), (1, 2)
):
    size = f"{channels} channels, {kernel} x {kernel}, stride {stride}"
    pads = [kernel // 2] * 4
    side = -(-9 // stride)
    for name, group, inner in (("convolution", 1, 7), ("one by one", channels, 1)):
        photo = of_input(f"photo of {name} {size}", (1, inner * group, 9, 9))
        weights = rounded(
            f"weights of {name} {size}",
            (channels, inner, kernel, kernel),
            127,
            (channels, 1, 1, 1),
        )
        options = {
            "kernel_shape": [kernel] * 2,
            "strides": [stride] * 2,
            "pads": pads,
            "group": group,
        }
        output(
            add("Conv", [photo, weights], f"{name}, {size}", **options),
            channels * side * side,
        )


# A step may only overwrite its input if it does not read that in another place
def computed(name):
    return add("Abs", [of_input(f"{name} of", (64, 64))], name)


first = [constant("start", [0]), constant("end", [1]), constant("columns", [1])]
array = computed("array 1")
column = add("Slice", [array, *first], "its first column")
output(add("Sub", [array, column], "array - its first column"), 64 * 64)
array = computed("array 2")
turned = add("Transpose", [array], "turned", perm=[1, 0])
output(add("Add", [array, turned], "array + the same turned"), 64 * 64)
# Infinity, which the engine cannot read with 16 bits
limits = constant("limits", np.float32([np.inf, 65504, 1, np.inf] * 16))
array = add("Mul", [computed("array 3"), constant("million", np.float32(1e6))], "large")
output(add("Min", [array, limits], "infinite limits"), 64 * 64)

total = sum(size for _, size in sizes)
graph = helper.make_graph(
    [*nodes, helper.make_node("Concat", outputs, ["results"], axis=0)],
    "products",
    [helper.make_tensor_value_info("x", TensorProto.FLOAT, x.shape)],
    [helper.make_tensor_value_info("results", TensorProto.FLOAT, [total])],
    constants,
)
model = helper.make_model(
    graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8
)
onnx.checker.check_model(model)
with tempfile.TemporaryDirectory() as folder:
    source, target = Path(folder, "products.onnx"), Path(folder, "products.model")
    onnx.save(model, source)
    target.write_bytes(convert.pack(convert.Converter(model).convert()))
    theirs = convert.onnxruntime.InferenceSession(
        source, providers=["CPUExecutionProvider"]
    ).run(None, {"x": x})[0]
    ends = np.cumsum([size for _, size in sizes])
    has_failed = False
    for name in ("one", "one-relaxed"):
        ours = convert.run(Path(sys.argv[1], f"{name}.wasm"), target, [x])
        wrong = []
        for (what, size), end in zip(sizes, ends):
            mine, right = ours[end - size : end], theirs[end - size : end]
            if not np.abs(mine - right).max() <= LIMIT * max(
                1, np.abs(right).max()
            ):  # Also if there is no number
                wrong.append(what)
        print(
            f"{name}.wasm: {len(sizes)} products and convolutions, {len(wrong)} of them wrong",
            *wrong[:10],
            sep="\n  ",
        )
        has_failed |= bool(wrong)


def is_unknown(kind, says, *weights, **options):
    """Whether the converter stops at an operator with these attributes and says why"""
    photo = helper.make_tensor_value_info("x", TensorProto.FLOAT, (1, 4, 9, 9))
    result = helper.make_empty_tensor_value_info("result")
    weights = {f"weights {k}": np.float32(w) for k, w in enumerate(weights)}
    node = helper.make_node(kind, ["x", *weights], ["result"], **options)
    graph = helper.make_graph(
        [node],
        kind,
        [photo],
        [result],
        [numpy_helper.from_array(value, name) for name, value in weights.items()],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8
    )
    try:
        convert.Converter(model).convert()
    except (AssertionError, NotImplementedError) as error:
        text = " ".join([str(error), *getattr(error, "__notes__", [])])
        return says in text and kind in text and "makes result" in text
    return False


# What the check of a detector sees: boxes and chances, with a row for each bird
birds = [random.normal(size=(1, 300, n)) for n in (4, 2)]
order = random.permutation(300)
mixed = [birds[0][:, order], birds[1]]
wide = {"kernel_shape": [21, 21], "pads": [10] * 4, "group": 4}
tests = {
    "birds in another order are the same": convert.compare(
        [part[:, order] for part in birds], birds, True
    )
    == 0,
    "boxes of other birds are not": convert.compare(mixed, birds, True) > 0.1,
    "nor is a missing number": not convert.compare(
        [birds[0] * np.nan, birds[1]], birds, True
    )
    <= convert.LIMIT,
    "a larger output of a pool is unknown": is_unknown(
        "MaxPool", "", kernel_shape=[2, 2], strides=[2, 2], ceil_mode=1
    ),
    "automatic pixels around a photo are unknown": is_unknown(
        "MaxPool", "auto_pad", kernel_shape=[2, 2], auto_pad="SAME_UPPER"
    ),
    "a channel with too many weights is unknown": is_unknown(
        "Conv", "", np.ones((4, 1, 21, 21)), **wide
    ),
    "two outputs for each channel are unknown": is_unknown(
        "Conv", "", np.ones((8, 1, 3, 3)), group=4
    ),
    "a cast to whole numbers is unknown": is_unknown("Cast", "to = 7", to=7),
    "an unknown operator has a name": is_unknown("Elu", "Elu", alpha=0.5),
}
for name, is_right in tests.items():
    print(f"{name}: {'ok' if is_right else 'FAILED'}")
sys.exit(has_failed or not all(tests.values()))
