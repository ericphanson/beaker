"""Removes wrong shape declarations from the released quality model: fix_quality.py IN.onnx OUT.onnx

The file declares shapes for intermediate values that contradict its operators. Native ONNX Runtime only logs a warning, but the wasm
build refuses to open the file. Nothing needs these declarations.
"""

import onnx
import sys

m = onnx.load(sys.argv[1])
print(
    "value_info",
    len(m.graph.value_info),
    [(v.name, len(v.type.tensor_type.shape.dim)) for v in m.graph.value_info][:4],
)
del m.graph.value_info[:]
onnx.save(m, sys.argv[2])
