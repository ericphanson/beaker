"""Tests for quantize.py. Run them with `uv run --with pytest,numpy,onnx,torch,zstandard pytest tools/fewer_bits`."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import onnx.reference
import pytest
import torch
from collect import Collector
from onnx import TensorProto, helper, numpy_helper
from quantize import entropy, in_8_bits

SCRIPT = Path(__file__).with_name("quantize.py")
SIDE = 6


def network(rng) -> onnx.ModelProto:
    """A convolution, a matrix product with a bias, and a layer that ends in the chances of a species."""

    def values(*shape):
        return rng.normal(size=shape).astype(np.float32)

    # The weights of some outputs are much smaller than those of others
    sizes = np.geomspace(0.02, 1, 32, dtype=np.float32)
    weights = {
        "conv": values(32, 4, 3, 3) * sizes[:, None, None, None],
        "conv.bias": values(32) * sizes,
        "matmul": values(32, 40) / sizes[:, None] / 40,
        "add": values(40),
        "gemm": values(30, 40) / 40,
        "gemm.bias": values(30),
        "axes": np.int64([2, 3]),
    }
    nodes = [
        helper.make_node(
            "Conv",
            ["photo", "conv", "conv.bias"],
            ["a"],
            kernel_shape=[3, 3],
            pads=[1] * 4,
        ),
        helper.make_node("Relu", ["a"], ["b"]),
        helper.make_node("ReduceMean", ["b"], ["c"], axes=[2, 3], keepdims=0),
        helper.make_node("MatMul", ["c", "matmul"], ["d"]),
        helper.make_node("Add", ["d", "add"], ["e"]),
        helper.make_node("Relu", ["e"], ["f"]),
        helper.make_node("Gemm", ["f", "gemm", "gemm.bias"], ["g"], transB=1),
        helper.make_node("Softmax", ["g"], ["species"], axis=1),
    ]
    graph = helper.make_graph(
        nodes,
        "network",
        [
            helper.make_tensor_value_info(
                "photo", TensorProto.FLOAT, ["n", 4, SIDE, SIDE]
            )
        ],
        [helper.make_tensor_value_info("species", TensorProto.FLOAT, ["n", 30])],
        [numpy_helper.from_array(v, k) for k, v in weights.items()],
    )
    opset = [helper.make_opsetid("", 17)]
    return helper.make_model(graph, opset_imports=opset, ir_version=8)


def run(model, photos):
    return onnx.reference.ReferenceEvaluator(model).run(None, {"photo": photos})[0]


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """The network, photos, and its files by their name, with the report of each."""
    folder, rng = tmp_path_factory.mktemp("models"), np.random.default_rng(0)
    model = network(rng)
    onnx.save(model, folder / "full.onnx")
    # Channels that go together, so that one can make up for the error of another
    mix = rng.normal(size=(4, 4)) + 2
    photos = np.einsum("cd,ndhw->nchw", mix, rng.normal(size=(600, 4, SIDE, SIDE)))
    photos = photos.astype(np.float32)
    collector = Collector(model)
    for batch in np.split(photos[:500], 20):
        collector.see("identify", {"photo": torch.from_numpy(batch)})
    torch.save(collector.result(500), folder / "statistics.pt")
    files = {}
    for name, more in {
        "plain": [],
        "fine": ["--statistics", folder / "statistics.pt", "--effect", "1e-7"],
        "coarse": ["--statistics", folder / "statistics.pt", "--effect", "1e-5"],
    }.items():
        out = folder / f"{name}.onnx"
        command = [sys.executable, SCRIPT, folder / "full.onnx", "--out", out, *more]
        subprocess.run([str(part) for part in command], check=True)
        report = out.with_suffix(".json")
        files[name] = onnx.load(out), json.loads(report.read_text()) if more else {}
    return model, photos[500:], files


def distance(model, rounded, photos) -> float:
    a, b = (run(m, photos).astype(np.float64) for m in (model, rounded))
    return float((a * np.log(a / b)).sum(1).mean())


def test_the_effect_is_as_large_as_predicted(made):
    model, photos, files = made
    for name in ("fine", "coarse"):
        rounded, report = files[name]
        predicted = sum(layer["effect"] for layer in report.values())
        assert 0.3 < distance(model, rounded, photos) / predicted < 3, name


def test_more_effect_needs_fewer_bits(made):
    _, _, files = made
    bits = [
        {k: v["bits"] for k, v in files[name][1].items()} for name in ("fine", "coarse")
    ]
    assert set(bits[0]) == {"matmul", "gemm", "conv"}
    assert all(bits[0][k] > bits[1][k] + 1 for k in bits[0])


def test_without_statistics_every_weight_has_8_bits(made):
    model, photos, files = made
    assert distance(model, files["plain"][0], photos) < 1e-4


def test_files_only_need_operators_of_our_onnx_runtime(made):
    model, _, files = made
    known = {node.op_type for node in model.graph.node} | {"Cast", "Mul", "Add"}
    for rounded, _ in files.values():
        assert {node.op_type for node in rounded.graph.node} <= known
        # WebGPU can't convert UINT16
        types = {t.data_type for t in rounded.graph.initializer}
        assert types <= {
            TensorProto.INT8,
            TensorProto.FLOAT,
            TensorProto.FLOAT16,
            TensorProto.INT64,
        }


def test_the_bias_takes_the_mean_error(made):
    model, photos, files = made

    def product(source):
        """The weights and the bias of the matrix product, as numbers with 32 bits."""
        found = onnx.ModelProto.FromString(source.SerializeToString())
        names = [n.input[1] for n in found.graph.node if n.op_type == "MatMul"]
        names += [n.input[1] for n in found.graph.node if n.op_type == "Add"]
        outputs = [
            helper.make_tensor_value_info(n, TensorProto.FLOAT, None)
            for n in ["c", *names]
        ]
        found.graph.output.extend(outputs)
        return onnx.reference.ReferenceEvaluator(found).run(
            ["c", *names], {"photo": photos}
        )

    # The same inputs for both, without the errors of the layer before
    inputs, weights, bias = product(model)
    _, rounded_weights, rounded_bias = product(files["coarse"][0])
    error = inputs @ (rounded_weights - weights)
    left = error + rounded_bias - bias
    assert abs(error.mean(0)).mean() > error.std(0).mean()
    assert abs(left.mean(0)).mean() < 0.3 * error.std(0).mean()
