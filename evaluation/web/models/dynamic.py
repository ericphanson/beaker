# /// script
# requires-python = ">=3.12"
# dependencies = ["onnx", "onnxruntime==1.31.1", "sympy"]
# ///
"""Dynamic quantization of a released model: dyn.py IN OUT OPS (MatMul,Conv) [least share of the multiplications]"""
import sys, collections, os, numpy as np, onnx, onnxruntime as ort
from onnx import numpy_helper as nh, helper as h
from onnxruntime.quantization import quantize_dynamic, QuantType
src, out, ops = sys.argv[1:4]
so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC; so.optimized_model_filepath = out + ".pre"; so.log_severity_level = 3
ort.InferenceSession(src, so, providers=["CPUExecutionProvider"])
m = onnx.load(out + ".pre"); g = m.graph
consts = {i.name: i for i in g.initializer}; nodes = []
for n in g.node:
    a = {x.name: h.get_attribute_value(x) for x in n.attribute}
    if n.op_type == "Gemm" and n.input[1] in consts and a.get("alpha", 1) == 1 and a.get("beta", 1) == 1 and not a.get("transA"):
        w = nh.to_array(consts[n.input[1]]); w = w.T if a.get("transB") else w
        name = n.output[0] + ".w"; g.initializer.append(nh.from_array(w.copy(), name))
        nodes.append(h.make_node("MatMul", [n.input[0], name], [n.output[0] + ".p"], name=n.output[0] + ".mm"))
        nodes.append(h.make_node("Add", [n.output[0] + ".p", n.input[2]], [n.output[0]], name=n.output[0] + ".add"))
    else: nodes.append(n)
used = {i for n in nodes for i in n.input}
keep = [i for i in g.initializer if i.name in used]; del g.initializer[:]; g.initializer.extend(keep)
nodes = [onnx.NodeProto.FromString(n.SerializeToString()) for n in nodes]; del g.node[:]; g.node.extend(nodes); del g.value_info[:]
for k, n in enumerate(g.node): n.name = n.name or f"n{k}"
# Depthwise convolutions are slower with integers
skip = [n.name for n in g.node if n.op_type == "Conv" and next((x.i for x in n.attribute if x.name == "group"), 1) > 1]
dims = {i.name: len(i.dims) for i in g.initializer}
skip += [n.name for n in g.node if n.op_type == "MatMul" and dims.get(n.input[1], 2) != 2]
m = onnx.shape_inference.infer_shapes(m); onnx.save(m, out + ".pre")
quantize_dynamic(out + ".pre", out, op_types_to_quantize=ops.split(","), nodes_to_exclude=skip, per_channel=True, weight_type=QuantType.QInt8, extra_options=dict(MatMulConstBOnly=True))
m = onnx.load(out)
ort.InferenceSession(out, providers=["CPUExecutionProvider"])
print(out, [(k, v) for k, v in collections.Counter(n.op_type for n in m.graph.node).items() if "Integer" in k or k in ("Conv", "Gemm", "MatMul")], os.path.getsize(out) / 1e6)
os.remove(out + ".pre")
