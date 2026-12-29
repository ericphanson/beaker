"""Tests for shrink.py. Run them with `uv run --with pytest,numpy,onnx pytest tools/test_shrink.py`."""

import gzip

import numpy as np
import onnx.reference
import pytest
from onnx import TensorProto, helper, numpy_helper
from shrink import in_8_bits, rename, shrink, widen


@pytest.mark.parametrize("shape", [(64, 32), (8, 32, 3, 3)])
def test_shrunk_weights_stay_close(shape):
    values = np.random.default_rng(0).normal(size=shape).astype(np.float32)
    # The columns have very different magnitudes, so each of them needs its own scale.
    scales = np.geomspace(0.01, 10, 32, dtype=np.float32)
    values *= scales.reshape(-1, *[1] * (len(shape) - 2))
    node = helper.make_node("Identity", ["w"], ["y"])
    out = helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)
    tensors = [numpy_helper.from_array(values, "w")]
    graph = helper.make_graph([node], "g", [], [out], tensors)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    # In the second case, the weights are already stored with 16 bits.
    for bits, most in ((16, 0.001), (8, 0.01)):
        widen(model)
        shrink(model, bits)
        found = onnx.reference.ReferenceEvaluator(model).run(None, {})[0]
        others = tuple(k for k in range(len(shape)) if k != 1)
        gap = np.abs(found - values).max(others) / np.abs(values).max(others)
        assert gap.max() < most


def test_levels_make_the_download_smaller():
    values = np.random.default_rng(0).normal(size=(256, 256)).astype(np.float32)
    sizes, gaps = [], []
    for levels in (None, 8, 4):
        whole, scale = in_8_bits(values, levels)
        sizes.append(len(gzip.compress(whole.tobytes())))
        gaps.append(np.sqrt(np.square(whole * scale - values).mean()))
    assert sizes[0] > sizes[1] > sizes[2]
    assert gaps[1] == pytest.approx(1 / 8 / 12**0.5, rel=0.05)


@pytest.mark.parametrize("shape", [(64, 32), (8, 32, 3, 3)])
def test_three_weights_share_two_bytes(shape):
    values = np.random.default_rng(0).normal(size=shape).astype(np.float32)
    node = helper.make_node("Identity", ["w"], ["y"])
    out = helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)
    tensors = [numpy_helper.from_array(values, "w")]
    graph = helper.make_graph([node], "g", [], [out], tensors)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    shrink(model, 8, fewer={"w"})
    rename(model)
    found = onnx.reference.ReferenceEvaluator(model).run(None, {})[0]
    assert np.sqrt(np.square(found - values).mean()) < 0.07
    # WebGPU can't convert UINT16.
    assert TensorProto.UINT16 not in {t.data_type for t in model.graph.initializer}
    size = sum(np.prod(t.dims) for t in model.graph.initializer if t.data_type == TensorProto.UINT8)  # fmt: skip
    assert size < 0.7 * values.size
