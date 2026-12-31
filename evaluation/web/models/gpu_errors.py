# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.2", "onnx==1.24.0", "onnxruntime==1.32.0", "pillow==12.2.0"]
# ///
"""How many errors of a GPU does beaker's check of the detector notice (beaker/src/agree.rs)?

    uv run gpu_errors.py run DETECTOR.onnx ANSWERS.npz    # the answers of a detector that is broken on purpose, in many ways
    uv run gpu_errors.py report ANSWERS.npz [OUT.json]    # what the check says with several limits

The check compares the detector's answers for two photos with stored ones. A right GPU rounds in another way than a CPU, so the check
must accept small differences, but not the errors that shaders and conversions have made."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

PHOTOS = Path(__file__).resolve().parents[3] / "beaker/src/engines"
MEAN, SPREAD = np.float32([0.485, 0.456, 0.406]), np.float32([0.229, 0.224, 0.225])
LAYERS = 20  # for each kind of error
SMALL = "small differences in the photo"


def normal(photo):
    return ((photo.astype(np.float32) / 255 - MEAN) / SPREAD).transpose(2, 0, 1)[None]


class Detector:
    def __init__(self, path: Path):
        self.model = onnx.load(path)
        self.nodes = self.model.graph.node
        self.values = {
            t.name: numpy_helper.to_array(t) for t in self.model.graph.initializer
        }
        self.made = {
            name: k for k, node in enumerate(self.nodes) for name in node.output
        }
        self.products = [k for k, n in enumerate(self.nodes) if n.op_type in ("Conv", "Gemm", "MatMul")]  # fmt: skip
        # The products with weights from 8-bit numbers: number * size of the row * size of the column
        self.weights = [w for k in self.products if (w := self.parts(k))]

    def parts(self, k: int):
        """The names of a layer's 8-bit numbers and of the last scale."""
        last = self.made.get(self.nodes[k].input[1])
        if last is None or self.nodes[last].op_type != "Mul":
            return None
        scale, name = self.nodes[last].input[1], self.nodes[last].input[0]
        while name in self.made:
            name = self.nodes[self.made[name]].input[0]
        is_8_bit = name in self.values and self.values[name].dtype == np.int8
        return (name, scale) if is_8_bit and scale in self.values else None

    def answers(self, photos, change=None):
        """`change` gets a copy of the model."""
        model = onnx.ModelProto()
        model.CopyFrom(self.model)
        if change:
            change(model)
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads, options.log_severity_level = 3, 3
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        run = onnxruntime.InferenceSession(model.SerializeToString(), options, ["CPUExecutionProvider"])  # fmt: skip
        # Copies, because the arrays of ONNX Runtime keep the memory of the session
        return [
            [output.copy() for output in run.run(None, {"photo": normal(photo)})]
            for photo in photos
        ]

    def shapes(self, photo):
        """Of the output of each product."""
        names = [self.nodes[k].output[0] for k in self.products]
        model = onnx.ModelProto()
        model.CopyFrom(self.model)
        model.graph.output.extend(onnx.ValueInfoProto(name=name) for name in names)
        run = onnxruntime.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])  # fmt: skip
        found = run.run(names, {"photo": normal(photo)})
        return {
            k: (v.shape, float(abs(v).max()))
            for k, v in zip(self.products, found)
            if v.ndim > 1
        }


def after(k: int, steps):
    """Puts steps between a node and those that use its output: (kind, more inputs, attributes)."""

    def change(model) -> None:
        graph = model.graph
        node, name = graph.node[k], graph.node[k].output[0]
        node.output[0] = value = "broken.0"
        new = []
        for i, (kind, more, how) in enumerate(steps, 1):
            inputs = []
            for j, item in enumerate(more):
                if not isinstance(item, str):
                    graph.initializer.append(
                        numpy_helper.from_array(np.asarray(item), f"broken.{i}.{j}")
                    )
                    item = f"broken.{i}.{j}"
                inputs.append(item)
            out = name if i == len(steps) else f"broken.{i}"
            # "" stands for the value so far
            inputs = [v or value for v in inputs]
            new.append(helper.make_node(kind, inputs, [out], **how))
            value = out
        rest = list(graph.node[k + 1 :])
        del graph.node[k + 1 :]
        graph.node.extend(new + rest)

    return change


def set_values(**values):
    def change(model) -> None:
        for tensor in model.graph.initializer:
            if tensor.name in values:
                tensor.CopyFrom(
                    numpy_helper.from_array(values[tensor.name], tensor.name)
                )

    return change


def broken_layers(detector: Detector, shapes, rng):
    """Yields the kind of each error, the layer, and the change of the model."""

    def some(items):
        chosen = rng.choice(len(items), min(LAYERS, len(items)), replace=False)
        return [items[i] for i in sorted(chosen)]

    for k in some(list(shapes)):
        shape = shapes[k][0]
        rows, columns = min(32, shape[-2]), min(32, shape[-1])
        inside = np.zeros((1,) * (len(shape) - 2) + shape[-2:], np.float32)
        inside[..., :rows, :columns] = 1
        if len(shape) == 4:  # in one channel only
            channels = np.zeros((1, shape[1], 1, 1), np.float32)
            channels[0, 0] = 1
            inside = inside * channels
        yield (
            "a tile of 32 × 32 values is 0",
            k,
            after(k, [("Mul", ["", 1 - inside], {})]),
        )
        order = np.roll(np.arange(shape[-1]), columns)
        steps = [
            ("Gather", ["broken.0", order], {"axis": len(shape) - 1}),
            ("Sub", ["", "broken.0"], {}),
            ("Mul", ["", inside], {}),
            ("Add", ["", "broken.0"], {}),
        ]
        yield "a tile has the values of another one", k, after(k, steps)
    for k in some(
        [k for k, (shape, _) in shapes.items() if len(shape) == 4 and shape[2] > 1]
    ):
        n, c, h, w = shapes[k][0]
        steps = [("Reshape", ["", np.int64([n, h, w, c])], {}), ("Transpose", [""], {"perm": [0, 3, 1, 2]})]  # fmt: skip
        yield "channels last, read as channels first", k, after(k, steps)
    for k in some(list(shapes)):
        # Half of the largest value would be the largest 16-bit float
        factor = np.float32(2 * 65504 / shapes[k][1])
        steps = [("Mul", ["", factor], {}), ("Cast", [""], {"to": TensorProto.FLOAT16}), ("Cast", [""], {"to": TensorProto.FLOAT}), ("Mul", ["", 1 / factor], {})]  # fmt: skip
        yield "16-bit floats overflow to infinity", k, after(k, steps)
        most = np.float32(shapes[k][1] / 2)
        yield "16-bit floats stop at the largest value", k, after(k, [("Clip", ["", -most, most], {})])  # fmt: skip
    for number, scale in some(detector.weights):
        whole, size = detector.values[number], detector.values[scale]
        even = np.full_like(size, size.mean())
        yield (
            "weights without the scales of their columns",
            number,
            set_values(**{scale: even}),
        )
        yield "weights twice as large", number, set_values(**{scale: 2 * size})
        yield (
            "weights 10% too large",
            number,
            set_values(**{scale: np.float32(1.1) * size}),
        )
        unsigned = whole.astype(np.uint8).astype(np.int16)
        yield (
            "signed bytes read as unsigned ones",
            number,
            set_values(**{number: unsigned}),
        )


def run(path: Path, out: Path) -> None:
    detector = Detector(path)
    photos = [
        np.asarray(
            Image.open(PHOTOS / name)
            .convert("RGB")
            .resize((640, 640), Image.Resampling.BILINEAR)
        )
        for name in ("check.jpg", "check2.jpg")
    ]
    right = detector.answers(photos)
    rows = [("right", "", right)]

    def note(kind, where, answers) -> None:
        rows.append((kind, str(where), answers))
        if len(rows) % 20 == 0:
            print(len(rows), kind, flush=True)

    for seed in range(40):  # each value of a pixel changes by at most 1 of 255
        rng = np.random.default_rng(seed)
        noisy = [p.astype(int) + rng.integers(-1, 2, p.shape) for p in photos]
        note(SMALL, seed, detector.answers([p.clip(0, 255) for p in noisy]))
    note("red and blue swapped", "", detector.answers([p[..., ::-1] for p in photos]))
    note("photo upside down", "", detector.answers([p[::-1] for p in photos]))
    note("always the answer for the first photo", "", [right[0], right[0]])
    large = [[a.copy() for a in answer] for answer in right]
    for answer in large:
        answer[0][..., 2:] *= 1.1
    note("boxes 10% too large", "", large)

    known = onnx.shape_inference.infer_shapes(detector.model).graph.value_info
    floats = {
        v.name for v in known if v.type.tensor_type.elem_type == TensorProto.FLOAT
    }

    def in_16_bits(model) -> None:
        for k in reversed(range(len(model.graph.node))):
            if model.graph.node[k].output[0] in floats:
                steps = [("Cast", [""], {"to": TensorProto.FLOAT16}), ("Cast", [""], {"to": TensorProto.FLOAT})]  # fmt: skip
                after(k, steps)(model)
                for node in model.graph.node[k : k + 3]:
                    for names in (node.input, node.output):
                        for i, name in enumerate(names):
                            if name.startswith("broken."):
                                names[i] = f"{k}.{name}"

    note("all layers in 16 bits", "", detector.answers(photos, in_16_bits))
    shapes = detector.shapes(photos[0])
    for kind, where, change in broken_layers(
        detector, shapes, np.random.default_rng(0)
    ):
        note(kind, where, detector.answers(photos, change))
    outputs = {
        f"output_{i}": np.stack(
            [np.stack([a[i][0] for a in answers]) for _, _, answers in rows]
        )
        for i in range(5)
    }
    np.savez_compressed(
        out, kind=[r[0] for r in rows], where=[r[1] for r in rows], **outputs
    )


def is_same(ours, theirs, turn=0.1, sure=-1.2, long=0.0, relative=False) -> bool:
    """`agree` in beaker/src/agree.rs: each row whose score is high enough needs one like it on the other side. Directions may differ by
    `turn`, or by this part of their length if they are longer than 1. They do not matter if both are shorter than `long`."""
    gaps = [abs(a[:, None] - b[None]).max(2) for a, b in zip(ours[:4], theirs[:4])]
    if relative:
        gaps[2] = gaps[2] / np.linalg.norm(theirs[2], axis=1).clip(1)
    short = [np.linalg.norm(x[2], axis=1) < long for x in (ours, theirs)]
    gaps[2][np.logical_and.outer(*short)] = 0
    alike = np.logical_and.reduce(
        [g <= most for g, most in zip(gaps, (0.01, 0.5, turn, 0.2))]
    )
    a, b = ((x[1] > sure).any(1) | np.isnan(x[1]).any(1) for x in (ours, theirs))
    habitat = (abs(ours[4] - theirs[4]) <= 0.05).all()
    return bool(habitat and b.any() and alike.any(1)[a].all() and alike.any(0)[b].all())


def is_worse(ours, theirs) -> bool:
    """Would somebody see it? A box with a score over 0.5 is new, gone, or moves by a tenth of its size, or a bird or head turns by 15°."""
    for a, b in ((ours, theirs), (theirs, ours)):
        for row in np.flatnonzero((a[1] > 0).any(1) | np.isnan(a[1]).any(1)):
            kind, box = a[1][row].argmax(), a[0][row]
            near = (b[1][:, kind] > -0.85) & (
                abs(b[0] - box).max(1) <= 0.1 * box[2:].max()
            )
            if not near.any():
                return True
            way, others = a[2][row], b[2][near]
            if kind < 2 and (others @ way <= np.cos(np.pi / 12) * np.linalg.norm(others, axis=1) * np.linalg.norm(way)).all():  # fmt: skip
                return True
    return False


RULES = {
    "0.1, 0.23 (before)": {},
    "0.1, 0.38": {"sure": -0.49},
    "0.2, 0.23": {"turn": 0.2},
    "0.2, 0.38 (now)": {"turn": 0.2, "sure": -0.49},
    "0.1 if longer than 0.5, 0.38": {"long": 0.5, "sure": -0.49},
    "0.1 of the length, 0.38": {"relative": True, "sure": -0.49},
}  # how much a direction may differ, and the lowest score that counts


def report(path: Path, out: Path | None) -> None:
    data = np.load(path)
    outputs = [data[f"output_{i}"] for i in range(5)]
    photos = range(outputs[0].shape[1])
    right = [[o[0, photo] for o in outputs] for photo in photos]
    result = {}
    for row, kind in enumerate(data["kind"].tolist()):
        ours = [[o[row, photo] for o in outputs] for photo in photos]
        worse = any(is_worse(a, b) for a, b in zip(ours, right))
        counts = result.setdefault(kind, {"tries": 0, "worse": 0, "refused": dict.fromkeys(RULES, 0), "missed": dict.fromkeys(RULES, 0)})  # fmt: skip
        counts["tries"] += 1
        counts["worse"] += worse
        for name, limits in RULES.items():
            same = all(is_same(a, b, **limits) for a, b in zip(ours, right))
            counts["refused"][name] += not same
            counts["missed"][name] += same and worse
    print("| Change | Tries | Worse answers |", " | ".join(RULES), "|")
    print("|---" * (3 + len(RULES)) + "|")
    for kind, c in result.items():
        cells = (f"{c['refused'][r]} ({c['missed'][r]})" for r in RULES)
        print(f"| {kind} | {c['tries']} | {c['worse']} |", " | ".join(cells), "|")
    if out:
        out.write_text(json.dumps(result, indent=1) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("run")
    command.add_argument("detector", type=Path)
    command.add_argument("answers", type=Path)
    command = commands.add_parser("report")
    command.add_argument("answers", type=Path)
    command.add_argument("out", type=Path, nargs="?")
    args = parser.parse_args()
    if args.command == "run":
        run(args.detector, args.answers)
    else:
        report(args.answers, args.out)


if __name__ == "__main__":
    main()
