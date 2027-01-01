#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["numpy==2.5.2", "onnx==1.24.0", "onnxruntime==1.32.0", "pillow==12.2.0"]
# ///
"""Make an add-on for the detector from a head that reads its inner maps.

    tools/add_on.py joints DETECTOR.onnx HEAD.onnx --name NAME --out DIR
    tools/add_on.py surfaces DETECTOR.onnx HEAD.onnx --name NAME --out DIR

An add-on is the part of an ONNX file that comes after the file of the detector: `cat DETECTOR.onnx ADD_ON.onnx` is a model with the
outputs of the detector and those of the head. This works because an ONNX file is a Protocol Buffers message, and if a message
comes twice, readers append the lists of the second one to those of the first. So the detector's file stays as it is, and nobody
has to download its weights again. The head only works with this detector, so the add-on has its name and its MD5, which beaker compares.

`joints` finds the joints of eight birds at a time. Its input `birds` has the boxes that the detector has found, in one row: left, top,
right and bottom of each, as fractions of the photo. For fewer birds, a box is repeated. The outputs for the 16 joints of each bird are `joints`,
with x, y (fractions of the photo) and how sure the place is, and `seen`, the chance that the joint can be seen. If the detector
has no such box, nothing is sure.

`surfaces` has the chances of sky, water, ground and the rest in 40 x 40 cells, and `stage` is how likely the photo is a good stage.

The metadata is in `joints.name`, `joints.base` and so on, next to that of the detector. Like tools/finish.py, this script stores the
outputs for two photos there, in `joints.check`. At the end, it compares the outputs with those of the two files one after the other.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx
from finish import BOXES, CHECK_PHOTOS, EXAMPLES, answers, is_same, packed, session
from onnx import TensorProto, helper, numpy_helper

# The same as in beaker/src/joints.rs
INNER = ["c30", "653", "784", "7aa", "7d0"]
GRID, ROOM, REACH = 32, 1.15, 0.09
BIRDS, JOINTS = 8, 16
SAME = 0.1
# The middle of each cell from that of the box, as a fraction of its size
AT = ((np.arange(GRID) + 0.5) / GRID - 0.5) * ROOM
CENTERS = np.stack([np.tile(AT, GRID), np.repeat(AT, GRID)], -1)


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


def joints(head):
    """The graph that finds the joints."""
    g = Graph()
    birds = g.add("Reshape", "birds", [1, BIRDS, 4])

    # The query of the detector from which each box comes. Boxes of birds end at the edge of the photo.
    middle, size = g.part("boxes", 2, 0, 2), g.part("boxes", 2, 2, 4)
    half = g.add("Mul", size, 0.5)
    sides = [
        g.add("Clip", g.add(kind, middle, half), 0.0, 1.0) for kind in ("Sub", "Add")
    ]
    sides = g.add("Unsqueeze", g.add("Concat", *sides, axis=2), [1])
    away = g.add("Abs", g.add("Sub", sides, g.add("Unsqueeze", birds, [2])))
    away = g.add("ReduceSum", away, [3], keepdims=0)
    nearest, query = g.add("TopK", g.add("Mul", away, -1.0), [1], outputs=2, axis=-1)
    rows = lambda values, count: g.add(
        "GatherElements", values, g.add("Tile", query, [1, 1, count]), axis=1
    )
    its_query, its_box = rows("c30", 256), rows("boxes", 4)
    place, seen = heads(g, head, its_query, its_box)

    # The mean place around the most likely cell, and how likely it is that the joint is there
    centers = CENTERS[None]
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
    span = g.add("Sub", g.part(birds, 2, 2, 4), g.part(birds, 2, 0, 2))
    least = g.add("Mul", g.add("ReduceSum", span, [2], keepdims=1), -SAME)
    is_same = g.add("Cast", g.add("Greater", nearest, least), to=TensorProto.FLOAT)
    sure = g.add("Mul", g.add("Reshape", sure, [1, BIRDS, JOINTS, 1]), each(is_same))
    g.add("Concat", at, sure, axis=3, name="joints")
    # As chances, because those of a joint that is clearly seen or clearly hidden are about the same on each device
    g.add("Sigmoid", g.add("Reshape", seen, [1, BIRDS, JOINTS]), name="seen")

    value = lambda name, shape: helper.make_tensor_value_info(
        name, TensorProto.FLOAT, shape
    )
    weights = [
        onnx.TensorProto.FromString(w.SerializeToString())
        for w in head.graph.initializer
    ]
    for weight in weights:
        weight.name = f"joints/{weight.name}"
    return helper.make_graph(
        g.nodes,
        "joints",
        [value("birds", [1, BIRDS * 4])],
        [value("joints", [1, BIRDS, JOINTS, 3]), value("seen", [1, BIRDS, JOINTS])],
        [*g.constants.values(), *weights],
    )


def surfaces(head):
    """The graph of the head, which reads the maps of the detector, with chances instead of logits."""
    graph = head.graph
    for node in graph.node:
        for k, name in enumerate(node.input):
            node.input[k] = name.removeprefix("map ")
        for k, name in enumerate(node.output):
            if name in ("surfaces", "stage"):
                node.output[k] = f"{name} logits"
    last, first = [0, 2, 3, 1], [0, 3, 1, 2]
    chances = [
        # The engine for browsers only has this function for the last axis.
        helper.make_node("Transpose", ["surfaces logits"], ["by cell"], perm=last),
        helper.make_node("Softmax", ["by cell"], ["chances"], axis=-1),
        helper.make_node("Transpose", ["chances"], ["surfaces"], perm=first),
        helper.make_node("Sigmoid", ["stage logits"], ["stage"]),
    ]
    graph.node.extend(chances)
    del graph.input[:]
    return graph


def shorten(graph, letter, others):
    """Gives the values short names that the detector doesn't have."""
    kept = {v.name for v in [*graph.input, *graph.output]} | others | {""}
    names = {name: name for name in kept}
    short = lambda name: names.setdefault(name, f"{letter}{len(names) - len(kept):x}")
    for tensor in graph.initializer:
        tensor.name = short(tensor.name)
    for node in graph.node:
        node.ClearField("name")
        node.ClearField("doc_string")
        for values in (node.input, node.output):
            new = [short(name) for name in values]
            del values[:]
            values.extend(new)
    del graph.value_info[:]
    assert not others & (set(names.values()) - kept)


def one_after_the_other(kind, base, head, photo):
    """The boxes of the first birds in a photo, and the outputs for them, from the detector and then the head."""
    detector = onnx.load_from_string(base)
    for name in INNER:
        detector.graph.output.append(helper.make_empty_tensor_value_info(name))
    detector = session(detector.SerializeToString())
    [outputs] = answers(detector, "detect", [photo])
    values = dict(zip([o.name for o in detector.get_outputs()], outputs))
    head = session(head.SerializeToString())
    feeds = {f"map {name}": values[name] for name in INNER[1:]}
    if kind == "surfaces":
        places, stage = head.run(None, feeds)
        chances = np.exp(places - places.max(1, keepdims=True))
        return None, [chances / chances.sum(1, keepdims=True), 1 / (1 + np.exp(-stage))]
    best = np.argsort(-values["logits"][0, :, 0])[:BIRDS]
    boxes, joints, seen = values["boxes"][0, best], [], []
    for query, box in zip(best, boxes):
        feeds |= {"queries": values["c30"][:, query], "boxes": box[None]}
        places, logits = head.run(None, feeds)
        seen.append(1 / (1 + np.exp(-logits[0])))
        for logits in places[0]:
            chances = (
                np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum()
            )
            near = np.abs(CENTERS - CENTERS[logits.argmax()]).max(1) < REACH
            at = chances[near] @ CENTERS[near] / chances[near].sum()
            joints.append([*(box[:2] + at * box[2:]), chances[near].sum()])
    sides = np.concatenate(
        [boxes[:, :2] - boxes[:, 2:] / 2, boxes[:, :2] + boxes[:, 2:] / 2], 1
    )
    found = [np.reshape(joints, (1, BIRDS, JOINTS, 3)), np.array([seen])]
    return np.float32([sides.clip(0, 1).ravel()]), found


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("kind", choices=["joints", "surfaces"])
    parser.add_argument("detector", type=Path)
    parser.add_argument("head", type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    base = args.detector.read_bytes()
    detector, head = onnx.load_from_string(base), onnx.load(args.head)
    assert detector.opset_import[0] == head.opset_import[0]
    graph = {"joints": joints, "surfaces": surfaces}[args.kind](onnx.load(args.head))
    others = {name for node in detector.graph.node for name in node.output}
    others |= {w.name for w in detector.graph.initializer} | {"photo"}
    shorten(graph, args.kind[0], others)
    facts = {p.key: p.value for p in detector.metadata_props}
    metadata = {
        "name": args.name,
        "base": facts["beaker.name"],
        "base_md5": hashlib.md5(base).hexdigest(),
        "license": facts["beaker.license"],
        "outputs": ",".join(output.name for output in graph.output),
    }

    def content(metadata):
        model = onnx.ModelProto(graph=graph)
        # Names of their own, because the detector has its own name, license and check
        helper.set_model_props(
            model, {f"{args.kind}.{k}": v for k, v in metadata.items()}
        )
        return model.SerializeToString()

    def found(add_on, photos, boxes=None, noise=0):
        given = answers(
            session(base + add_on), "detect", photos, noise, others_of=boxes
        )
        return [outputs[len(detector.graph.output) :] for outputs in given]

    # Where the bird is in the two photos
    boxes = np.tile(BOXES, BIRDS)
    first, second = check = found(content(metadata), CHECK_PHOTOS, boxes)
    assert not is_same(first, second), "the photos are too similar"
    noisy = found(content(metadata), CHECK_PHOTOS, boxes, noise=1)
    assert all(map(is_same, noisy, check)), "the outputs for a photo are not stable"
    file = args.out / f"{args.name}.onnx"
    args.out.mkdir(parents=True, exist_ok=True)
    file.write_bytes(content(metadata | {"check": packed(check)}))

    onnx.checker.check_model(onnx.load_from_string(base + file.read_bytes()))
    gaps = []
    for photo in [*CHECK_PHOTOS, *EXAMPLES]:
        boxes, theirs = one_after_the_other(args.kind, base, head, photo)
        [ours] = found(file.read_bytes(), [photo], boxes)
        gaps += [abs(a - b).max() for a, b in zip(ours, theirs)]
    assert max(gaps) < 1e-4, f"the outputs differ by {max(gaps)}"
    content = file.read_bytes()
    print(
        f"{file.name}: {len(content):_} bytes, outputs differ by at most {max(gaps):.1g}"
    )
    print(f"  MD5 {hashlib.md5(content).hexdigest()}")
    print(f"  SHA-256 {hashlib.sha256(content).hexdigest()}")


if __name__ == "__main__":
    main()
