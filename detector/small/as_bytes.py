#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "onnx>=1.19"]
# ///
"""Store the 5-bit weights of a model as bytes, so that ONNX Runtime Web can open the file with WebGPU.

    detector/small/as_bytes.py model.onnx model-bytes.onnx

`tools/shrink.py` packs three weights with 5 bits into a 16-bit integer. The WebGPU engine of ONNX Runtime Web 1.31 has no
conversion from UINT16 to INT32, and then no part of the model can run. This script splits each integer into two bytes, and the
model joins them again when it is loaded. The outputs stay identical, and the file grows by a few kilobytes.
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def as_bytes(model: onnx.ModelProto) -> int:
    graph, count = model.graph, 0
    tensors = {t.name: t for t in graph.initializer}
    graph.initializer.append(numpy_helper.from_array(np.int32(256), "half"))
    nodes = []
    for node in graph.node:
        tensor = tensors.get(node.input[0]) if node.op_type == "Cast" else None
        if tensor is None or tensor.data_type != TensorProto.UINT16:
            nodes.append(node)
            continue
        count += 1
        name, values = tensor.name, numpy_helper.to_array(tensor)
        graph.initializer.remove(tensor)
        for part, some in ((".high", values >> 8), (".low", values & 255)):
            some = numpy_helper.from_array(some.astype(np.uint8), name + part)
            graph.initializer.append(some)
        to = {"to": TensorProto.INT32}
        nodes += [
            helper.make_node("Cast", [f"{name}.high"], [f"{name}.h"], **to),
            helper.make_node("Cast", [f"{name}.low"], [f"{name}.l"], **to),
            helper.make_node("Mul", [f"{name}.h", "half"], [f"{name}.m"]),
            helper.make_node("Add", [f"{name}.m", f"{name}.l"], [node.output[0]]),
        ]
    del graph.node[:]
    graph.node.extend(nodes)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    model = onnx.load(args.model)
    print(as_bytes(model), "tensors")
    onnx.save(model, args.out)


if __name__ == "__main__":
    main()
