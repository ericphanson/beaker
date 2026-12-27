"""Add the pose and habitat heads to a finished ONNX file of the detector, as two more outputs.

    python add_heads.py --model bird-orientation-detector-v2.0.0.onnx --heads heads.npz \\
        --name bird-orientation-detector-v2.1.0 --thresholds 0.5 0.42 0.36 0.25 --out DIR

The new nodes only read tensors that the network computes anyway, and all existing weights and nodes stay the same. The
file gets two more outputs:

- `pose` [1, queries, 6]: the probability of each pose, for the bird of each query
- `habitat` [1, 10]: the probability of each habitat, for the photo

The names of the classes are stored in the metadata, along with the thresholds from `heads.json`.

The average of a region's features times the first layer's weights is the average of the features times the weights. So
the weights come first, which leaves a few channels to average instead of hundreds and makes the heads nearly free.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from features import GRID, MAPS, MARGIN, REST, WIDTHS
from heads import HIDDEN, name_of
from onnx import TensorProto, helper, numpy_helper


class Graph:
    """Adds nodes, with names that nothing else in the file uses."""

    def __init__(self, model: onnx.ModelProto):
        self.graph = model.graph
        self.count = 0

    def constant(self, values, kind=np.float32) -> str:
        self.count += 1
        name = f"heads/constant_{self.count}"
        self.graph.initializer.append(
            numpy_helper.from_array(np.asarray(values, kind), name)
        )
        return name

    def __call__(
        self, kind: str, *inputs, output: str | None = None, **attributes
    ) -> str:
        """A node; numbers and arrays among its inputs become constants."""
        self.count += 1
        name = output or f"heads/{kind}_{self.count}"
        names = [x if isinstance(x, str) else self.constant(x) for x in inputs]
        self.graph.node.append(
            helper.make_node(
                kind, names, [name], name=f"heads/node_{self.count}", **attributes
            )
        )
        return name

    def whole(self, *numbers: int) -> str:
        return self.constant(numbers, np.int64)

    def publish(self, name: str, shape: list) -> None:
        self.graph.output.append(
            helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
        )


class Regions:
    """The weights of the patches for the regions of `features.py`, one row for each query."""

    def __init__(self, g: Graph):
        self.g = g
        boxes = g("Reshape", "boxes", g.whole(-1, 4))
        middle = g("Slice", boxes, g.whole(0), g.whole(2), g.whole(1))
        size = g("Slice", boxes, g.whole(2), g.whole(4), g.whole(1))
        half = g("Mul", size, 0.5)
        self.low = g("Clip", g("Sub", middle, half), 0.0, 1.0)
        self.high = g("Clip", g("Add", middle, half), 0.0, 1.0)
        self.longer = g(
            "ReduceMax", g("Sub", self.high, self.low), axes=[1], keepdims=1
        )
        self.made: dict[str, str] = {}

    def side(self, box: str, axis: int) -> str:
        return self.g(
            "Slice", box, self.g.whole(axis), self.g.whole(axis + 1), self.g.whole(1)
        )

    def along(self, low: str, high: str) -> str:
        """The share of each row or column between two edges: (queries, 36)."""
        g, edges = self.g, np.arange(GRID + 1, dtype=np.float32) / GRID
        share = g("Sub", g("Min", high, edges[1:]), g("Max", low, edges[:-1]))
        return g("Clip", g("Mul", share, float(GRID)), 0.0, 1.0)

    def area(self, across: str, down: str) -> str:
        """(queries, 36 rows, 36 columns)"""
        g = self.g
        return g(
            "Mul",
            g("Unsqueeze", down, g.whole(2)),
            g("Unsqueeze", across, g.whole(1)),
        )

    def window(self, margin: float) -> tuple[str, str]:
        border = self.g("Mul", self.longer, margin)
        return self.g("Sub", self.low, border), self.g("Add", self.high, border)

    def get(self, name: str) -> str:
        if name not in self.made:
            self.made[name] = self.make(name)
        return self.made[name]

    def make(self, name: str) -> str:
        g = self.g
        if name == "inside":
            sides = [
                self.along(self.side(self.low, k), self.side(self.high, k))
                for k in (0, 1)
            ]
            return self.area(*sides)
        if name == "rest":
            return g("Mul", self.get("inside"), REST)
        if name == "box":
            return self.get("inside")
        if name in ("under", "over", "around"):
            low, high = self.window(MARGIN)
            across = self.along(self.side(low, 0), self.side(high, 0))
            top = self.side(self.high if name == "under" else low, 1)
            bottom = self.side(self.low if name == "over" else high, 1)
            return self.area(across, self.along(top, bottom))
        if name == "ring":
            ring = g("Sub", self.get("around"), self.get("inside"))
            return g("Add", g("Clip", ring, 0.0, 1.0), self.get("rest"))
        if name == "beside":
            some = g("Sub", self.get("ring"), self.get("under"))
            some = g("Clip", g("Sub", some, self.get("over")), 0.0, 1.0)
            return g("Add", some, self.get("rest"))
        if name in ("below", "above"):
            part = self.get({"below": "under", "above": "over"}[name])
            return g("Add", part, self.get("rest"))
        raise ValueError(f"no region {name}")


def first_layer(heads: dict[str, np.ndarray], task: str):
    """For inputs that are not standardized: the weights of each region and map, and the bias."""
    weight = heads[f"{task}_weight0"] / heads[f"{task}_scale"][:, None]
    bias = heads[f"{task}_bias0"] - heads[f"{task}_mean"] @ weight
    regions, maps = str(heads[f"{task}_inputs"]).split(":")
    parts, at = {}, 0
    for region in regions.split("+"):
        for name in maps.split("+"):
            parts[region, name] = weight[at : at + WIDTHS[name]]
            at += WIDTHS[name]
    assert at == len(weight), f"the inputs of the {task} head have another size"
    return parts, bias


def add_head(g: Graph, regions: Regions, heads: dict, task: str) -> None:
    parts, bias = first_layer(heads, task)
    names = list(dict.fromkeys(region for region, _ in parts))
    maps = list(dict.fromkeys(name for _, name in parts))
    width = len(bias)
    # What the first layer makes of every patch, for each region: (1296 patches, regions x width)
    made = None
    for name in maps:
        tokens = MAPS[name]
        if name == "map":
            tokens = g("Transpose", tokens, perm=[0, 2, 3, 1])
        tokens = g("Reshape", tokens, g.whole(GRID * GRID, WIDTHS[name]))
        some = g("MatMul", tokens, np.concatenate([parts[r, name] for r in names], 1))
        made = some if made is None else g("Add", made, some)
    total = None
    for k, region in enumerate(names):
        some = made
        if len(names) > 1:
            low, high = g.whole(k * width), g.whole((k + 1) * width)
            some = g("Slice", made, low, high, g.whole(1))
        if region == "all":
            mean = g("ReduceMean", some, axes=[0], keepdims=1)
        else:
            share = g("Reshape", regions.get(region), g.whole(-1, GRID * GRID))
            share = g("Add", share, 1e-6)
            sums = g("ReduceSum", share, g.whole(1), keepdims=1)
            mean = g("Div", g("MatMul", share, some), sums)
        total = mean if total is None else g("Add", total, mean)
    values = g("Add", total, bias)
    if f"{task}_weight1" in heads:
        # GELU, which this version of ONNX does not have
        bent = g("Add", g("Erf", g("Mul", values, 0.5**0.5)), 1.0)
        values = g("Mul", g("Mul", values, 0.5), bent)
        values = g("MatMul", values, heads[f"{task}_weight1"])
        values = g("Add", values, heads[f"{task}_bias1"])
    chance = g("Softmax", values, axis=-1)
    classes = len(heads[f"{task}_classes"])
    shape = [1, 300, classes] if task == "pose" else [1, classes]
    whole = g.whole(1, -1, classes) if task == "pose" else g.whole(1, classes)
    g("Reshape", chance, whole, output=task)
    g.publish(task, shape)


def add_heads(
    model: onnx.ModelProto, heads: dict, choices: dict[str, dict], facts: dict[str, str]
) -> None:
    """`choices` has the settings from `heads.json` for each head to add. `facts` replaces values in the metadata."""
    g = Graph(model)
    regions = Regions(g)
    for task in choices:
        add_head(g, regions, heads, task)
    for fact in model.metadata_props:
        fact.value = facts.get(fact.key, fact.value)
    for task, choice in choices.items():
        classes = [str(c) for c in heads[f"{task}_classes"]]
        new = {
            task: ",".join(map(name_of, classes)),
            f"{task}_hidden": ",".join(name_of(c) for c in classes if c in HIDDEN),
            f"{task}_threshold": f"{choice['threshold']:g}",
        }
        for label in classes:
            if f"{label}_threshold" in choice:
                least = choice[f"{label}_threshold"]
                new[f"{task}_{name_of(label)}_threshold"] = f"{least:g}"
        for key, value in new.items():
            model.metadata_props.add(key=f"beaker.{key}", value=value)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--heads", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", default=["pose", "habitat"])
    parser.add_argument("--name", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs=4,
        help="for birds, heads, eyes and beaks (default: those of the model)",
    )
    args = parser.parse_args()
    facts = {"beaker.name": args.name}
    if args.thresholds:
        facts["beaker.thresholds"] = ",".join(f"{t:g}" for t in args.thresholds)
    choices = json.loads((Path(__file__).parent / "heads.json").read_text())
    choices = {task: choices[task] for task in args.tasks}
    model = onnx.load(args.model)
    before = args.model.stat().st_size
    add_heads(model, dict(np.load(args.heads)), choices, facts)
    onnx.checker.check_model(model)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.name}.onnx"
    onnx.save(model, path)
    print(f"{path}: {(path.stat().st_size - before) / 1e3:.0f} kB more")


if __name__ == "__main__":
    main()
