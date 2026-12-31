#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["numpy==2.5.2", "onnx==1.24.0", "onnxruntime==1.32.0", "pillow==12.2.0"]
# ///
"""Make the file that beaker downloads from a model with rounded weights.

    tools/finish.py ROLE ROUNDED.onnx --name NAME [--like RELEASED.onnx] [--set KEY=VALUE ...] --out DIR

ROLE is detect, identify, cutout or quality, and ROUNDED.onnx comes from tools/fewer_bits/quantize.py. The weights stay as they are.
What changes:

- The names inside the graph become short.
- The metadata comes from RELEASED.onnx if there is one. `--set` changes single values, for example `--set version=2.1.0`.
- `beaker.check` has the outputs for the two photos in `beaker/src/engines/`. In a browser, beaker compares them with its own before it
  uses a GPU. For the cutout model, they are in `beaker/src/engines/check-masks.png` instead, which is part of beaker.
- In the species model, an unknown value of the place is -9999 instead of NaN, and no step computes a shape. ONNX Runtime Web has no
  WebGPU shaders for these steps: it would run them on the CPU and copy the data back and forth. A graph that stays on the GPU can
  also be recorded once and replayed ("graph capture"), which is the fastest way to run it. The number of birds stays free.

At the end, the script compares the outputs of the new file with those of ROUNDED.onnx, on these photos and on the example photos.
"""

import argparse
import hashlib
import tempfile
import zlib
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import ModelProto, NodeProto, TensorProto, helper, numpy_helper
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CHECK_PHOTOS = [ROOT / f"beaker/src/engines/{name}.jpg" for name in ("check", "check2")]
# Where the bird is in each photo, as in `beaker/src/session_web.rs`
BOXES = np.float32([[0.27, 0.38, 0.8, 0.82], [0.2, 0.1, 0.8, 0.86]])
EXAMPLES = [ROOT / "example.jpg", ROOT / "example-2-birds.jpg"]
# What is known of the place in each: latitude, longitude and day of the year
PLACES = np.float32([[np.nan] * 3, [-33.87, 151.21, 98]])
UNKNOWN = -9999.0
# Mean and standard deviation of each channel
IMAGENET = [[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]]
AS_IT_IS = [[0, 0, 0], [1, 1, 1]]
# How each model wants its photos, and its second input
INPUTS = {
    "detect": (IMAGENET, None),
    "identify": (IMAGENET, PLACES),
    "cutout": (AS_IT_IS, BOXES),
    "quality": (AS_IT_IS, None),
}
# Sizes that are free in the 32-bit model
SHAPES = {"identify": {"photo": [1, 3, 280, 280], "place": [1, 3]}}

node = helper.make_node


# Graphs -------------------------------------------------------------------------------------------------------------


def copies(messages) -> list:
    """Protocol Buffers empties messages that are deleted from a list, also those that are still in use."""
    return [type(m).FromString(m.SerializeToString()) for m in messages]


def set_nodes(model: ModelProto, nodes: list[NodeProto]) -> None:
    nodes = copies(nodes)
    del model.graph.node[:]
    model.graph.node.extend(nodes)


def constants(model: ModelProto) -> dict[str, np.ndarray]:
    return {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}


def add_constant(model: ModelProto, name: str, value: np.ndarray) -> str:
    model.graph.initializer.append(numpy_helper.from_array(value, name))
    return name


def prune(model: ModelProto) -> ModelProto:
    """Remove steps and weights that no output depends on."""
    graph = model.graph
    maker = {output: n for n in graph.node for output in n.output}
    needed, to_do = set(), [output.name for output in graph.output]
    while to_do:
        name = to_do.pop()
        if name not in needed:
            needed.add(name)
            to_do += maker[name].input if name in maker else []
    weights = copies(t for t in graph.initializer if t.name in needed)
    set_nodes(model, [n for n in graph.node if needed & set(n.output)])
    del graph.initializer[:], graph.value_info[:]
    graph.initializer.extend(weights)
    return model


def replace(model: ModelProto, *new: NodeProto) -> ModelProto:
    """Put new steps in place of those with the same outputs, and each step after those that it needs."""
    graph = model.graph
    made = {output for n in new for output in n.output}
    to_do = [n for n in graph.node if not made & set(n.output)] + list(new)
    ready = {t.name for t in graph.initializer} | {i.name for i in graph.input} | {""}
    nodes = []
    while to_do:
        now = [n for n in to_do if ready.issuperset(n.input)]
        assert now, "the steps depend on each other"
        nodes += now
        ready.update(output for n in now for output in n.output)
        to_do = [n for n in to_do if not ready.issuperset(n.output)]
    set_nodes(model, nodes)
    return prune(model)


def session_options() -> ort.SessionOptions:
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = 4
    return options


def fold(model: ModelProto, shapes: dict[str, list[int]]) -> ModelProto:
    """Fix the sizes, and let ONNX Runtime work out what is constant.

    It leaves everything alone that would take 4 kB or more, so weights stay in 8 bits. The browser does the rest while
    it loads the model. ONNX Runtime must not fuse steps, because that changes the weights."""
    for value in model.graph.input:
        for dim, size in zip(
            value.type.tensor_type.shape.dim, shapes.get(value.name, [])
        ):
            dim.dim_value = size
    options = session_options()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.add_session_config_entry(
        "optimization.constant_folding_max_output_size_in_bytes", "4095"
    )
    fusions = ["ConvBNFusion", "ConvMulFusion", "ConvAddFusion", "MatMulAddFusion"]
    fusions += ["MatMul_BatchNormalization_Fusion", "ReshapeFusion"]
    with tempfile.TemporaryDirectory() as folder:
        before, after = f"{folder}/before.onnx", f"{folder}/after.onnx"
        options.optimized_model_filepath = after
        onnx.save(model, before)
        ort.InferenceSession(
            before, options, ["CPUExecutionProvider"], disabled_optimizers=fusions
        )
        model = onnx.load(after)
    for number, n in enumerate(model.graph.node):
        n.name = n.name or f"step{number}"
        n.ClearField("doc_string")
    return onnx.shape_inference.infer_shapes(model)


# What is rewritten ----------------------------------------------------------------------------------------------------


def identify(model: ModelProto) -> ModelProto:
    weights = constants(model)

    def constant(name: str, value) -> str:
        return add_constant(model, name, np.float32(value))

    def known_or_not(output: str, unknown: float, known: float) -> list[NodeProto]:
        """One of two constants, by `both`: whether latitude and longitude are known."""
        step = constant(f"{output}.step", [known - unknown])
        start = constant(f"{output}.start", [unknown])
        return [
            node("Mul", ["both", step], [f"{output}.more"]),
            node("Add", [f"{output}.more", start], [output]),
        ]

    of = {k: add_constant(model, f"index{k}", np.int32(k)) for k in range(3)}
    return replace(
        model,
        node("Greater", ["place", constant("unknown", UNKNOWN / 2)], ["is_known"]),
        node("Cast", ["is_known"], ["known"], to=TensorProto.FLOAT),
        node("Mul", ["place", "known"], ["/place/Where_output_0"]),
        node("Gather", ["known", of[0]], ["north"], axis=1),
        node("Gather", ["known", of[1]], ["east"], axis=1),
        node("Gather", ["known", of[2]], ["/place/Cast_1_output_0"], axis=1),
        node("Mul", ["north", "east"], ["both"]),
        node("Identity", ["both"], ["/place/Cast_output_0"]),
        *known_or_not("/answer/Gather_2_output_0", *weights["answer.weight"]),
        *known_or_not("/answer/Gather_1_output_0", *weights["/answer/Exp_output_0"]),
    )


def for_any_number(model: ModelProto) -> ModelProto:
    """Let the first dimension free, which `fold` had set to 1, without steps that compute shapes."""
    graph, weights = model.graph, constants(model)
    # Zero for each bird, which gives the constant tokens a copy for each of them
    zero = [
        node("Mul", ["both", add_constant(model, "zero", np.float32(0))], ["none"]),
        node(
            "Unsqueeze",
            ["none", add_constant(model, "last", np.int64([1, 2]))],
            ["zeros"],
        ),
    ]
    changed, varying = [], {value.name for value in graph.input}
    for step in graph.node:
        tokens = [name for name in step.input if name not in varying]
        if len(tokens) < len(step.input):
            varying.update(step.output)
        if step.op_type == "Reshape":
            shape = weights[step.input[1]].copy()
            assert shape[0] == 1
            shape[0] = 0  # as in the input
            step.input[1] = add_constant(model, f"{step.output[0]}.shape", shape)
        elif step.op_type == "Concat" and tokens:
            changed += [node("Add", [t, "zeros"], [f"{t}.each"]) for t in tokens]
            inputs = [f"{t}.each" if t in tokens else t for t in step.input]
            changed.append(node("Concat", inputs, step.output, axis=1))
    model = replace(model, *zero, *changed)
    for value in [*graph.input, *graph.output]:
        value.type.tensor_type.shape.dim[0].dim_param = "birds"
    return model


# Answers --------------------------------------------------------------------------------------------------------------


def session(path: Path) -> ort.InferenceSession:
    return ort.InferenceSession(path, session_options(), ["CPUExecutionProvider"])


def answers(
    runs: ort.InferenceSession,
    role: str,
    photos: list[Path],
    noise: int = 0,
    unknown: float = np.nan,
) -> list[list[np.ndarray]]:
    """The outputs for each photo, with the first box or place for the first photo and so on. `noise` changes each value of a
    pixel by at most that much, of 255."""
    (mean, sd), facts = INPUTS[role]
    first, *others = runs.get_inputs()
    size = SHAPES[role]["photo"][2:] if role in SHAPES else first.shape[2:]
    result = []
    for k, photo in enumerate(photos):
        pixels = (
            Image.open(photo).convert("RGB").resize(size, Image.Resampling.BILINEAR)
        )
        changes = np.random.default_rng(0).integers(-noise, noise + 1, (*size, 3))
        image = np.clip(np.asarray(pixels) + changes, 0, 255).astype(np.float32)
        image = (image / 255 - np.float32(mean)) / np.float32(sd)
        feeds = {first.name: image.transpose(2, 0, 1)[None]}
        for other in others:
            feeds[other.name] = np.nan_to_num(facts[k][None], nan=unknown)
        result.append(runs.run(None, feeds))
    return result


def packed(photos: list[list[np.ndarray]]) -> str:
    """Outputs in 16 bits, compressed, as hexadecimal digits. `beaker/src/session_web.rs` reads them."""
    values = np.concatenate([output.ravel() for photo in photos for output in photo])
    return zlib.compress(np.round(values, 6).astype("<f2").tobytes(), 9).hex()


def is_same(ours: list[np.ndarray], theirs: list[np.ndarray]) -> bool:
    """`agree` in `beaker/src/agree.rs`."""
    if len(ours) < 5:
        pairs = zip(ours, theirs)
        return all(abs(a - b).sum() <= 0.05 * abs(b).sum() for a, b in pairs)
    # A detector, whose rows may come in another order. Each row that counts needs one like it on the other side.
    pairs = zip(ours[:4], theirs[:4], [0.01, 0.5, 0.2, 0.2])
    gaps = [abs(a[0][:, None] - b[0][None]).max(2) <= most for a, b, most in pairs]
    alike = np.logical_and.reduce(gaps)
    ours_count, theirs_count = ((x[1][0] > -0.49).any(1) for x in (ours, theirs))
    return bool(
        abs(ours[4] - theirs[4]).max() <= 0.05
        and theirs_count.any()
        and alike.any(1)[ours_count].all()
        and alike.any(0)[theirs_count].all()
    )


def shorten(model: ModelProto) -> None:
    """Gives the values inside the graph short names, and the nodes none."""
    graph = model.graph
    names = {v.name: v.name for v in [*graph.input, *graph.output]} | {"": ""}
    for tensor in graph.initializer:
        tensor.name = names.setdefault(tensor.name, f"{len(names):x}")
    for step in graph.node:
        step.ClearField("name")
        for values in (step.input, step.output):
            short = [names.setdefault(v, f"{len(names):x}") for v in values]
            del values[:]
            values.extend(short)
    del graph.value_info[:]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("role", choices=INPUTS)
    parser.add_argument("rounded", type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--like", type=Path, help="the released file with the metadata")
    parser.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    model, runs = onnx.load(args.rounded), session(args.rounded)
    facts = onnx.load(args.like) if args.like else model
    metadata = {p.key: p.value for p in facts.metadata_props}
    metadata |= {f"beaker.{k}": v for k, v in (one.split("=", 1) for one in args.set)}
    if args.role == "detect":
        metadata["beaker.name"] = args.name

    first, second = stored = answers(runs, args.role, CHECK_PHOTOS)
    # The two scores of the quality model are always near each other
    assert args.role == "quality" or not is_same(first, second), (
        "the photos are too similar"
    )
    # The browser decodes and resizes the photos with other code, so the last bit of a pixel may differ
    noisy = answers(runs, args.role, CHECK_PHOTOS, noise=1)
    assert all(map(is_same, noisy, stored)), "the outputs for a photo are not stable"
    if args.role == "cutout":
        masks = np.vstack([mask[0, 0] for (mask,) in stored])
        file = ROOT / "beaker/src/engines/check-masks.png"
        Image.fromarray(np.uint8(np.round(masks * 255))).save(file, optimize=True)
    else:
        metadata["beaker.check"] = packed(stored)

    if args.role == "identify":
        model = for_any_number(identify(fold(model, SHAPES["identify"])))
    shorten(model)
    del model.metadata_props[:]
    helper.set_model_props(model, metadata)
    onnx.checker.check_model(model)
    args.out.mkdir(parents=True, exist_ok=True)
    file = args.out / f"{args.name}.onnx"
    onnx.save(model, file)

    finished, gaps = session(file), []
    for photos in (CHECK_PHOTOS, EXAMPLES):
        ours = answers(finished, args.role, photos, unknown=UNKNOWN)
        theirs = answers(runs, args.role, photos)
        gaps += [abs(a - b).max() for x, y in zip(ours, theirs) for a, b in zip(x, y)]
    most = 1e-5 if args.role == "identify" else 0  # only its steps are different
    assert max(gaps) <= most, f"the outputs differ by {max(gaps)}"
    content = file.read_bytes()
    print(
        f"{file.name}: {len(content):_} bytes, outputs differ by at most {max(gaps):.1g}"
    )
    print(f"  MD5 {hashlib.md5(content).hexdigest()}")
    print(f"  SHA-256 {hashlib.sha256(content).hexdigest()}")


if __name__ == "__main__":
    main()
