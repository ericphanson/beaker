#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["numpy==2.5.2", "onnx==1.24.0"]
# ///
"""Join the detector and the head for the joints into one ONNX file, which finds the joints of up to eight birds in a photo.

    tools/with_joints.py DETECTOR.onnx HEAD.onnx OUT.onnx
    tools/finish.py joints OUT.onnx --name NAME --out DIR

Browsers run this file, because their engines can't hand the inner maps of the detector to another model. The second command gives
the file short names and the outputs for two photos, with which beaker checks a GPU.

The inputs are the photo, as for the detector, and the boxes of the birds that the detector has found in it: left, top, right and
bottom, as fractions of the photo. For fewer birds, a box is repeated. The outputs for the 16 joints of each bird are `joints`, with
x, y (fractions of the photo) and how sure the place is, and `seen`, the chance that the joint can be seen. If the detector has no
such box, nothing is sure. `beaker/src/joints.rs` does the same with the two files.
"""

import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

# The same as in beaker/src/joints.rs
INNER = ["c30", "653", "784", "7aa", "7d0"]
GRID, ROOM, REACH = 32, 1.15, 0.09
BIRDS, JOINTS = 8, 16
SAME = 0.1


class Graph:
    """New nodes and their constants."""

    def __init__(self):
        self.nodes, self.constants = [], {}

    def add(self, kind, *inputs, name=None, outputs=1, **attributes):
        names = [
            name or f"joints/{len(self.nodes)}" + f".{k}" * (k > 0)
            for k in range(outputs)
        ]
        inputs = [i if isinstance(i, str) else self.constant(i) for i in inputs]
        self.nodes.append(helper.make_node(kind, inputs, names, **attributes))
        return names[0] if outputs == 1 else names

    def constant(self, value):
        value = np.asarray(value)
        value = value.astype(np.float32 if value.dtype.kind == "f" else np.int64)
        key = (value.dtype.str, value.shape, value.tobytes())
        if key not in self.constants:
            name = f"joints/constant {len(self.constants)}"
            self.constants[key] = numpy_helper.from_array(value, name)
        return self.constants[key].name

    def part(self, x, axis, start, end):
        return self.add("Slice", x, [start], [end], [axis])


def prune(model, outputs):
    """Leaves out what these values don't need."""
    needed, nodes = set(outputs), []
    for node in reversed(model.graph.node):
        if needed & set(node.output):
            needed |= set(node.input)
            nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes[::-1])
    weights = [w for w in model.graph.initializer if w.name in needed]
    del model.graph.initializer[:]
    model.graph.initializer.extend(weights)


def heads(graph, head, its_query, its_box):
    """The head for each bird. All of them have the same weights."""
    places, seen = [], []
    for bird in range(BIRDS):
        known = {w.name: f"joints/{w.name}" for w in head.graph.initializer}
        known |= {f"map {name}": name for name in INNER[1:]}
        known["queries"] = graph.add("Gather", its_query, np.int64(bird), axis=1)
        known["boxes"] = graph.add("Gather", its_box, np.int64(bird), axis=1)
        for node in head.graph.node:
            copy = onnx.NodeProto()
            copy.CopyFrom(node)
            copy.name = ""
            for k, name in enumerate(node.input):
                copy.input[k] = known[name] if name else ""
            for k, name in enumerate(node.output):
                copy.output[k] = known[name] = f"joints/{bird}/{name}"
            graph.nodes.append(copy)
        places.append(known["places"])
        seen.append(known["seen"])
    return graph.add("Concat", *places, axis=1), graph.add("Concat", *seen, axis=1)


def join(detector, head):
    assert detector.opset_import[0] == head.opset_import[0]
    prune(detector, ["boxes", *INNER])
    g = Graph()

    # The query of the detector from which each box comes. Boxes of birds end at the edge of the photo.
    middle, size = g.part("boxes", 2, 0, 2), g.part("boxes", 2, 2, 4)
    half = g.add("Mul", size, 0.5)
    sides = [
        g.add("Clip", g.add(kind, middle, half), 0.0, 1.0) for kind in ("Sub", "Add")
    ]
    sides = g.add("Unsqueeze", g.add("Concat", *sides, axis=2), [1])
    away = g.add("Abs", g.add("Sub", sides, g.add("Unsqueeze", "birds", [2])))
    away = g.add("ReduceSum", away, [3], keepdims=0)
    nearest, query = g.add("TopK", g.add("Mul", away, -1.0), [1], outputs=2, axis=-1)
    rows = lambda values, count: g.add(
        "GatherElements", values, g.add("Tile", query, [1, 1, count]), axis=1
    )
    its_query, its_box = rows("c30", 256), rows("boxes", 4)
    place, seen = heads(g, head, its_query, its_box)

    # The mean place around the most likely cell, and how likely it is that the joint is there
    at = ((np.arange(GRID) + 0.5) / GRID - 0.5) * ROOM
    y, x = np.meshgrid(at, at, indexing="ij")
    centers = np.stack([x, y], -1).reshape(1, -1, 2)
    _, top = g.add("TopK", place, [1], outputs=2, axis=-1)
    top = g.add("GatherElements", centers, g.add("Tile", top, [1, 1, 2]), axis=1)
    off = g.add("Abs", g.add("Sub", centers[:, None], g.add("Unsqueeze", top, [2])))
    off = g.add("ReduceMax", off, axes=[3], keepdims=0)
    is_near = g.add("Cast", g.add("Greater", REACH, off), to=TensorProto.FLOAT)
    chance = g.add("Mul", g.add("Softmax", place, axis=-1), is_near)
    sure = g.add("ReduceSum", chance, [2], keepdims=1)
    sums = [
        g.add(
            "ReduceSum",
            g.add("Mul", chance, centers[:, :, k][:, None]),
            [2],
            keepdims=1,
        )
        for k in (0, 1)
    ]
    at = g.add("Div", g.add("Concat", *sums, axis=2), sure)

    # From fractions of the box to those of the photo
    each = lambda values: g.add("Unsqueeze", values, [2])
    at = g.add("Reshape", at, [1, BIRDS, JOINTS, 2])
    at = g.add(
        "Add",
        g.add("Mul", at, each(g.part(its_box, 2, 2, 4))),
        each(g.part(its_box, 2, 0, 2)),
    )
    span = g.add("Sub", g.part("birds", 2, 2, 4), g.part("birds", 2, 0, 2))
    least = g.add("Mul", g.add("ReduceSum", span, [2], keepdims=1), -SAME)
    is_same = g.add("Cast", g.add("Greater", nearest, least), to=TensorProto.FLOAT)
    sure = g.add("Mul", g.add("Reshape", sure, [1, BIRDS, JOINTS, 1]), each(is_same))
    g.add("Concat", at, sure, axis=3, name="joints")
    # As chances, because those of a joint that is clearly seen or clearly hidden are about the same on each device
    g.add("Sigmoid", g.add("Reshape", seen, [1, BIRDS, JOINTS]), name="seen")

    graph = detector.graph
    graph.node.extend(g.nodes)
    graph.initializer.extend(g.constants.values())
    for weight in head.graph.initializer:
        copy = graph.initializer.add()
        copy.CopyFrom(weight)
        copy.name = f"joints/{weight.name}"
    value = lambda name, shape: helper.make_tensor_value_info(
        name, TensorProto.FLOAT, shape
    )
    graph.input.append(value("birds", [1, BIRDS, 4]))
    del graph.output[:], graph.value_info[:]
    # The rest describes the outputs of the detector.
    license = [p for p in detector.metadata_props if p.key == "beaker.license"]
    del detector.metadata_props[:]
    detector.metadata_props.extend(license)
    graph.output.extend(
        [value("joints", [1, BIRDS, JOINTS, 3]), value("seen", [1, BIRDS, JOINTS])]
    )
    onnx.checker.check_model(detector)
    return detector


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    detector, head, out = sys.argv[1:]
    onnx.save(join(onnx.load(detector), onnx.load(head)), out)
