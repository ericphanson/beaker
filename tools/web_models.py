#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["numpy==2.5.2", "onnx==1.24.0", "onnxruntime==1.32.0", "pillow==12.2.0"]
# ///
"""Make the model files that beaker uses in a browser.

    tools/web_models.py --out DIR [detect] [identify] [cutout] [quality]

They are the released models with the same weights, still stored in 8 bits, and the same arithmetic. Some steps are
rewritten because ONNX Runtime Web has no WebGPU shader for them: it would run them on the CPU and copy the data back
and forth, which made a cutout take 3.4 s instead of 0.2 s. A graph that stays on the GPU can also be recorded once and
replayed ("graph capture"), which is the fastest way to run it.

- detect: `Gather` instead of `Tile` and `GatherElements` of 64-bit integers. No `Reshape` at the end, because ONNX Runtime
  Web does not record one there, and every later photo would get the output of the first.
- identify: one bird at a time. Unknown values of the place are -9999 instead of NaN, which shaders cannot test for.
- cutout: `GridSample` and 1x1 convolutions instead of `DeformConv`, as in tools/coreml.py. The largest one is computed in
  parts, which needs less memory.
- quality: ordinary convolutions instead of integer ones, which leaves out the rounding of the activations. It scores
  only the whole photo, not the 400 blocks that beaker does not use.

Each file also contains the outputs of the released model for the two photos in `beaker/src/engines/`. Beaker compares
them with the outputs in the browser before it uses a GPU.

The script compares the new files with the released ones, on these photos and on the example photos. It needs the
released models in beaker's cache: `beaker models --download`.
"""

import argparse
import hashlib
import tempfile
import zlib
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import ModelProto, NodeProto, TensorProto, helper, numpy_helper
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CACHE = Path.home() / ".cache/onnx-models"
CHECK_PHOTOS = [ROOT / f"beaker/src/engines/{name}.jpg" for name in ("check", "check2")]
EXAMPLES = [ROOT / "example.jpg", ROOT / "example-2-birds.jpg"]
# What is known of the place in each: latitude, longitude and day of the year
PLACES = np.float32([[np.nan] * 3, [-33.87, 151.21, 98]])
UNKNOWN = -9999.0
# In bytes. A convolution whose points take more than this is computed in parts. That saves 0.4 GB on the CPU.
LARGEST = 128 * 2**20
IMAGENET = [[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]]

node = helper.make_node


@dataclass
class Model:
    released: str
    # Name of the file for browsers
    name: str
    rewrite: Callable[[ModelProto], ModelProto]
    side: int
    # Shapes of inputs whose size is free
    shapes: dict[str, list[int]] = field(default_factory=dict)
    # Mean and standard deviation of each channel
    scale: list[list[float]] = field(default_factory=lambda: IMAGENET)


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


def detect(model: ModelProto) -> ModelProto:
    best, boxes = (f"/transformer/{x}_output_0" for x in ("GatherElements", "Concat_8"))
    count = add_constant(model, "count", np.int64([300]))
    maker = {output: n for n in model.graph.node for output in n.output}
    last = []
    for output in ("pose", "habitat"):
        reshape = maker[output]
        softmax = maker[reshape.input[0]]
        inputs = [softmax.input[0], reshape.input[1]]
        last += [
            node("Reshape", inputs, [f"{output}.scores"]),
            node("Softmax", [f"{output}.scores"], [output], axis=-1),
        ]
    return replace(
        model,
        *last,
        node("Cast", ["/transformer/TopK_output_1"], ["best.32"], to=TensorProto.INT32),
        node("Reshape", ["best.32", count], ["best"]),
        node("Gather", [boxes, "best"], [best], axis=1),
    )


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


def cutout(model: ModelProto) -> ModelProto:
    graph = model.graph
    weights = constants(model)
    shape = {
        v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
        for v in graph.value_info
    }
    nodes = []

    def constant(name: str, value: np.ndarray) -> str:
        if name not in weights:
            weights[add_constant(model, name, value)] = value
        return name

    def deform_conv(n: NodeProto) -> None:
        """Look up the points that the kernel wants, some at a time, weigh them, and add up the results."""
        image, kernel, offsets, bias, mask = n.input
        output = n.output[0]
        attributes = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        assert attributes["strides"] == attributes["dilations"] == [1, 1]
        assert attributes["group"] == attributes["offset_group"] == 1
        out, channels, rows, columns = shape[kernel]
        points = rows * columns
        _, _, height, width = shape[offsets]

        # The pixel (y, x) that each point starts from. Then to -1..1, where the center of pixel p is (2p + 1) / size - 1
        top, left = attributes["pads"][:2]
        ys, xs = np.mgrid[:rows, :columns]
        y, x = np.mgrid[:height, :width]
        size = np.float32([height, width])
        pixel = np.float32((2 * np.stack([y, x], -1)[None] + 1) / size - 1)
        point = np.stack([ys - top, xs - left], -1).reshape(points, 1, 1, 2)
        # Two parts, because the sum would add 14 MB to the file. It is worked out while loading.
        grid = f"grid.{height}.{width}.{rows}"
        if grid not in weights:
            parts = (
                constant(f"{grid}.pixel", pixel),
                constant(f"{grid}.point", np.float32(2 * point / size)),
            )
            nodes.append(node("Add", parts, [grid]))
            weights[grid] = None

        def step(kind: str, inputs: list[str], name: str, **attributes) -> str:
            nodes.append(node(kind, inputs, [f"{output}.{name}"], **attributes))
            return f"{output}.{name}"

        def reshape(value: str, name: str, *shape: int) -> str:
            shape = constant("shape." + ".".join(map(str, shape)), np.int64(shape))
            return step("Reshape", [value, shape], name)

        def part(value: str, start: int, end: int, axis: int, name: str) -> str:
            bounds = [constant(f"index.{i}", np.int64([i])) for i in (start, end, axis)]
            return step("Slice", [value, *bounds], name)

        at = reshape(offsets, "offsets", points, 2, height, width)
        at = step("Transpose", [at], "offsets2", perm=[0, 2, 3, 1])
        at = step("Mul", [at, constant(f"unit.{height}.{width}", 2 / size)], "offsets3")
        at = step("Add", [at, grid], "yx")
        at = [part(at, 1, 2, 3, "x"), part(at, 0, 1, 3, "y")]
        at = step("Concat", at, "xy", axis=3)
        mask = reshape(mask, "mask", 1, 1, points, height * width)
        kernel = reshape(kernel, "kernel", out, channels, points)

        # Equal parts, because ONNX Runtime keeps the buffers of each size
        size = 4 * channels * height * width
        count = max(
            n for n in range(1, points + 1) if points % n == 0 and n * size <= LARGEST
        )
        total = None
        for first in range(0, points, count):
            end = first + count
            here = part(at, first, end, 0, f"at{first}")
            here = reshape(here, f"at{first}.flat", 1, count * height, width, 2)
            seen = step(
                "GridSample",
                [image, here],
                f"seen{first}",
                mode="bilinear",
                padding_mode="zeros",
                align_corners=0,
            )
            shape_here = (1, channels, count, height * width)
            seen = reshape(seen, f"seen{first}.points", *shape_here)
            weight = part(mask, first, end, 2, f"mask{first}")
            seen = step("Mul", [seen, weight], f"seen{first}.masked")
            shape_here = (1, channels * count, height, width)
            seen = reshape(seen, f"seen{first}.channels", *shape_here)
            weight = part(kernel, first, end, 2, f"kernel{first}")
            weight = reshape(weight, f"kernel{first}.flat", out, channels * count, 1, 1)
            inputs = [seen, weight] if total else [seen, weight, bias]
            sum_here = step("Conv", inputs, f"sum{first}", kernel_shape=[1, 1])
            total = step("Add", [total, sum_here], f"to{end}") if total else sum_here
        nodes[-1].output[0] = output

    def gelu(n: NodeProto) -> None:
        """The operator came with opset 20. ONNX Runtime makes one of these steps again."""
        x, output = n.input[0], n.output[0]
        root, one, half = (
            constant(f"number.{v:.3}", np.float32(v)) for v in (2**0.5, 1.0, 0.5)
        )
        nodes.extend([
            node("Div", [x, root], [f"{output}.1"]),
            node("Erf", [f"{output}.1"], [f"{output}.2"]),
            node("Add", [f"{output}.2", one], [f"{output}.3"]),
            node("Mul", [x, f"{output}.3"], [f"{output}.4"]),
            node("Mul", [f"{output}.4", half], [output]),
        ])  # fmt: skip

    for n in list(graph.node):
        {"DeformConv": deform_conv, "Gelu": gelu}.get(n.op_type, nodes.append)(n)
    set_nodes(model, nodes)
    # ONNX Runtime Web's GridSample is that of opset 16 to 19
    for opset in model.opset_import:
        if opset.domain == "":
            opset.version = 19
    return prune(model)


def quality(model: ModelProto) -> ModelProto:
    maker = {output: n for n in model.graph.node for output in n.output}
    users = defaultdict(list)
    for n in model.graph.node:
        for name in n.input:
            users[name].append(n)
    new = []
    for n in model.graph.node:
        if n.op_type in ("ConvInteger", "MatMulInteger"):
            # DynamicQuantizeLinear, ConvInteger, Cast, Mul -> Conv
            rounded = maker[n.input[0]]
            (cast,) = users[n.output[0]]
            (scaled,) = users[cast.output[0]]
            _, weight, _, zero = n.input
            scale = maker[scaled.input[1]].input[1]
            step = node(
                n.op_type.removesuffix("Integer"),
                [rounded.input[0], f"{weight}.wide"],
                scaled.output,
            )
            step.attribute.extend(n.attribute)
            new += [
                node("Cast", [weight], [f"{weight}.32"], to=TensorProto.FLOAT),
                node("Cast", [zero], [f"{zero}.32"], to=TensorProto.FLOAT),
                node("Sub", [f"{weight}.32", f"{zero}.32"], [f"{weight}.centered"]),
                node("Mul", [f"{weight}.centered", scale], [f"{weight}.wide"]),
                step,
            ]
        elif n.op_type == "MaxRoiPool":
            # The first region is the whole photo: 7 x 7 places, of which rows 0 to 3 and 4 to 6 are taken together
            pool = {"kernel_shape": [4, 4], "strides": [4, 4], "pads": [0, 0, 1, 1]}
            new.append(node("MaxPool", [n.input[0]], n.output, **pool))
    model = replace(model, *new)
    # The last step is a Reshape, as in the detector. The shape is right without it.
    score = maker["output"].input[0]
    set_nodes(model, [n for n in model.graph.node if n.output[0] != "output"])
    for n in model.graph.node:
        if n.output[0] == score:
            n.output[0] = "output"
    shape = model.graph.output[0].type.tensor_type.shape.dim
    shape[0].dim_value = shape[1].dim_value = 1
    return prune(model)


# Answers --------------------------------------------------------------------------------------------------------------


def session(path: Path) -> ort.InferenceSession:
    return ort.InferenceSession(path, session_options(), ["CPUExecutionProvider"])


def answers(
    model: Model,
    runs: ort.InferenceSession,
    photos: list[Path],
    unknown: float = np.nan,
    noise: int = 0,
) -> list[list[np.ndarray]]:
    """The outputs for each photo, with the first place for the first photo and so on. `noise` changes each value of a
    pixel by at most that much, of 255."""
    mean, sd = np.float32(model.scale)
    result = []
    for photo, place in zip(photos, PLACES):
        size = (model.side, model.side)
        pixels = (
            Image.open(photo).convert("RGB").resize(size, Image.Resampling.BILINEAR)
        )
        changes = np.random.default_rng(0).integers(-noise, noise + 1, (*size, 3))
        image = np.clip(np.asarray(pixels) + changes, 0, 255).astype(np.float32)
        image = (image / 255 - mean) / sd
        inputs = [
            image.transpose(2, 0, 1)[None],
            np.where(np.isnan(place), np.float32(unknown), place)[None],
        ]
        feeds = {i.name: value for i, value in zip(runs.get_inputs(), inputs)}
        result.append(runs.run(None, feeds))
    return result


def packed(photos: list[list[np.ndarray]], decimals: int) -> str:
    """Outputs in 16 bits, compressed, as hexadecimal digits. `beaker/src/session_web.rs` reads them."""
    values = np.concatenate([output.ravel() for photo in photos for output in photo])
    return zlib.compress(np.round(values, decimals).astype("<f2").tobytes(), 9).hex()


def is_same(ours: list[np.ndarray], theirs: list[np.ndarray]) -> bool:
    """`agree` in `beaker/src/agree.rs`, but the detector's boxes have to be in the same order."""
    if len(ours) == 5:
        *ours, our_habitat = ours
        *theirs, their_habitat = theirs
        sure = (ours[1] > -1.2).any(2) | (theirs[1] > -1.2).any(2)
        gaps = [abs(a[sure] - b[sure]).max() for a, b in zip(ours, theirs)]
        gaps.append(abs(our_habitat - their_habitat).max())
        return bool(
            sure.any() and np.all(np.less_equal(gaps, [0.01, 0.5, 0.1, 0.2, 0.05]))
        )
    return all(abs(a - b).sum() <= 0.05 * abs(b).sum() for a, b in zip(ours, theirs))


MODELS = {
    "detect": Model(
        "bird-orientation-detector-v2.1.0-1320f5f27b3682a1837531ac303c54ea",
        "bird-orientation-detector-v2.1.0-web",
        detect,
        576,
    ),
    "identify": Model(
        "bird-species-model-v1.0.0-d21f1df4a77821702f722920355fee03",
        "bird-species-model-v1.0.0-web",
        identify,
        336,
        {"photo": [1, 3, 336, 336], "place": [1, 3]},
    ),
    "cutout": Model(
        "birefnet-lite-768-8-bit-466128ea8a8ad1c282b6338b65ef0d05",
        "birefnet-lite-768-web",
        cutout,
        768,
    ),
    "quality": Model(
        "quality-model-v1-8691fda05ee55c8552c412e5e62551cb",
        "quality-model-v1-web",
        quality,
        224,
        {"input": [1, 3, 224, 224]},
        [[0, 0, 0], [1, 1, 1]],
    ),
}


def make(role: str, folder: Path) -> None:
    model = MODELS[role]
    path = CACHE / f"{model.released}.onnx"
    released = session(path)

    def expected(photos: list[Path], noise: int = 0) -> list[list[np.ndarray]]:
        theirs = answers(model, released, photos, noise=noise)
        if role == "quality":
            return [[scores[:, :1]] for (scores,) in theirs]
        return theirs

    rewritten = onnx.load(path)
    metadata = {p.key: p.value for p in rewritten.metadata_props}
    del rewritten.graph.value_info[:]  # those of the quality model are wrong
    rewritten = model.rewrite(fold(rewritten, model.shapes))
    first, second = stored = expected(CHECK_PHOTOS)
    assert not is_same(first, second), "the photos are too similar to find errors"
    # The browser decodes and resizes the photos with other code, so the last bit of a pixel may differ
    noisy = expected(CHECK_PHOTOS, noise=1)
    assert all(map(is_same, noisy, stored)), "the outputs for a photo are not stable"
    metadata["beaker.check"] = packed(stored, 2 if role == "cutout" else 6)
    del rewritten.metadata_props[:]
    helper.set_model_props(rewritten, metadata)
    onnx.checker.check_model(rewritten)
    file = folder / f"{model.name}.onnx"
    onnx.save(rewritten, file)

    for photos in (CHECK_PHOTOS, EXAMPLES):
        ours, theirs = answers(model, session(file), photos, UNKNOWN), expected(photos)
        if not all(map(is_same, ours, theirs)):
            raise SystemExit(f"{file} and {path} give different outputs")
        gaps = [abs(a - b).max() for x, y in zip(ours, theirs) for a, b in zip(x, y)]
        print(f"{role}: the outputs differ by at most {max(gaps):.1g}")
    content = file.read_bytes()
    print(f"{file.name}: {len(content):_} bytes")
    print(f"  MD5 {hashlib.md5(content).hexdigest()}")
    print(f"  SHA-256 {hashlib.sha256(content).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("roles", nargs="*", choices=[*MODELS, []], metavar="ROLE")
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.out.mkdir(parents=True, exist_ok=True)
    for role in arguments.roles or MODELS:
        make(role, arguments.out)
