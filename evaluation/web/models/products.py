"""Models that multiply matrices of many sizes, with the right results, to test our inner loop: products.py FILE.onnx"""

import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

random = np.random.default_rng(0)
nodes, constants, outputs = [], [], []
a = random.normal(size=(9, 300)).astype(np.float32)
for rows in (1, 2, 3, 4, 5, 6, 7, 9):
    for columns in (1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 64):
        for depth in (1, 2, 3, 5, 129, 300):
            name = f"{rows}x{columns}x{depth}"
            b = random.normal(size=(depth, columns)).astype(np.float32)
            bias = random.normal(size=columns).astype(np.float32)
            right = 0.5 * (a[:rows, :depth].astype(float) @ b) + bias
            for part, value in {
                "b": b,
                "bias": bias,
                "right": right.astype(np.float32),
                "ends": np.array([rows, depth]),
            }.items():
                constants.append(numpy_helper.from_array(value, f"{part} {name}"))
            nodes += [
                helper.make_node("Slice", ["a", "zero", f"ends {name}"], [f"a {name}"]),
                helper.make_node(
                    "Gemm",
                    [f"a {name}", f"b {name}", f"bias {name}"],
                    [f"c {name}"],
                    alpha=0.5,
                ),
                helper.make_node(
                    "Sub", [f"c {name}", f"right {name}"], [f"off {name}"]
                ),
                helper.make_node(
                    "Mul", [f"off {name}", f"off {name}"], [f"size {name}"]
                ),
                helper.make_node(
                    "ReduceMax", [f"size {name}"], [f"most {name}"], keepdims=0
                ),
                helper.make_node(
                    "Unsqueeze", [f"most {name}", "first"], [f"last {name}"]
                ),
            ]
            outputs.append(f"last {name}")
nodes.append(helper.make_node("Concat", outputs, ["squared errors"], axis=0))
constants += [
    numpy_helper.from_array(np.array([0, 0]), "zero"),
    numpy_helper.from_array(np.array([0]), "first"),
]
graph = helper.make_graph(
    nodes,
    "products",
    [helper.make_tensor_value_info("a", TensorProto.FLOAT, a.shape)],
    [
        helper.make_tensor_value_info(
            "squared errors", TensorProto.FLOAT, [len(outputs)]
        )
    ],
    constants,
)
model = helper.make_model(
    graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8
)
onnx.checker.check_model(model)
onnx.save(model, sys.argv[1])
a.tofile(f"{sys.argv[1]}.input")
print(len(outputs), "products")
