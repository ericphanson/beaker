"""Matrix products of many sizes with their right results, to test our inner loop: products.py FILE.onnx

Writes FILE.onnx, its input, and the results that products.mjs expects."""

import itertools
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

random = np.random.default_rng(0)
x = random.normal(size=200_000).astype(np.float32)
nodes, constants, outputs, right = [], [], [], []


def constant(name, value):
    constants.append(numpy_helper.from_array(np.asarray(value), name))
    return name


def of_input(name, shape):
    """A matrix that is not known in advance, so that ONNX Runtime cannot repack it when it opens the model"""
    start = int(random.integers(x.size - np.prod(shape) + 1))
    ends = [constant(f"{name} {k}", [start + k * np.prod(shape)]) for k in (0, 1)]
    nodes.append(helper.make_node("Slice", ["x", *ends], [f"{name} flat"]))
    shape_of = constant(f"{name} shape", np.array(shape))
    nodes.append(helper.make_node("Reshape", [f"{name} flat", shape_of], [name]))
    return x[start : start + np.prod(shape)].reshape(shape).astype(float)


sizes = itertools.product(
    (1, 2, 3, 4, 5, 6, 7, 9),
    (1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 64, 150),
    (1, 2, 3, 5, 129, 300),
)
for size in sizes:
    rows, columns, depth = size
    # ONNX Runtime replaces the result for MatMul, and adds to it for Gemm with a bias
    for kind in ("MatMul", "MatMul of a batch", "MatMul of inputs", "Gemm"):
        name = f"{kind} {size}"
        if kind == "Gemm":
            a = of_input(f"a {name}", (depth, rows)).T
        elif kind == "MatMul of a batch":
            a = of_input(f"a {name}", (2, rows, depth))
        else:
            a = of_input(f"a {name}", (rows, depth))
        if kind == "MatMul of inputs":
            b = of_input(f"b {name}", (depth, columns))
        else:
            b = random.normal(size=(depth, columns)).astype(np.float32)
            constant(f"b {name}", b)
        inputs, options = [f"a {name}", f"b {name}"], {}
        result = a @ b
        if kind == "Gemm":
            bias = random.normal(size=columns).astype(np.float32)
            inputs.append(constant(f"bias {name}", bias))
            options = {"alpha": 0.5, "transA": 1}
            result = 0.5 * result + bias
        nodes.append(helper.make_node(kind.split()[0], inputs, [name], **options))
        nodes.append(helper.make_node("Reshape", [name, "flat"], [f"{name} flat"]))
        outputs.append(f"{name} flat")
        right.append(result.ravel())
constant("flat", [-1])
nodes.append(helper.make_node("Concat", outputs, ["products"], axis=0))
right = np.concatenate(right).astype(np.float32)
graph = helper.make_graph(
    nodes,
    "products",
    [helper.make_tensor_value_info("x", TensorProto.FLOAT, x.shape)],
    [helper.make_tensor_value_info("products", TensorProto.FLOAT, right.shape)],
    constants,
)
model = helper.make_model(
    graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8
)
onnx.checker.check_model(model)
onnx.save(model, sys.argv[1])
x.tofile(f"{sys.argv[1]}.input")
right.tofile(f"{sys.argv[1]}.right")
print(len(outputs), "products")
