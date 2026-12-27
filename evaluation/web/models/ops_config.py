"""Lists the operators that a set of models needs, for a custom build of ONNX Runtime: ops_config.py OUT FILE...

Includes the operators that ONNX Runtime's own graph optimizations introduce.
"""

import sys
import collections
import tempfile
import onnx
import onnxruntime as ort

need = collections.defaultdict(set)


def add(m):
    v = {o.domain or "ai.onnx": o.version for o in m.opset_import}

    def walk(g):
        for n in g.node:
            d = n.domain or "ai.onnx"
            if "nchwc" in d:
                continue
            need[d, v.get(d, 1)].add(n.op_type)
            [walk(a.g) for a in n.attribute if a.type == onnx.AttributeProto.GRAPH]

    walk(m.graph)


for f in sys.argv[2:]:
    add(onnx.load(f))
    with tempfile.TemporaryDirectory() as t:
        for level in ("ORT_ENABLE_BASIC", "ORT_ENABLE_EXTENDED"):
            so = ort.SessionOptions()
            so.log_severity_level = 3
            so.graph_optimization_level = getattr(ort.GraphOptimizationLevel, level)
            so.optimized_model_filepath = t + "/o.onnx"
            ort.InferenceSession(f, so, providers=["CPUExecutionProvider"])
            add(onnx.load(t + "/o.onnx"))
with open(sys.argv[1], "w") as o:
    for (d, v), ops in sorted(need.items()):
        o.write(f"{d};{v};{','.join(sorted(ops))}\n")
        print(d, v, len(ops))
