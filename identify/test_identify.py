"""uv run --with pytest pytest test_identify.py"""

import math

import numpy as np
import onnx.reference
import torch
from check import crop
from data import MEAN, RUN_MARGIN, STD, as_run
from evaluate import threshold
from export import numbers, shrink
from model import Answer, Place
from onnx import TensorProto, helper, numpy_helper
from pack import GREY, MARGIN, SIDE, square


def test_threshold_holds_and_is_the_lowest():
    dice = np.random.default_rng(0)
    sure = dice.random(20000)
    right = dice.random(20000) < sure
    cut = threshold(sure, right, 0.9)
    assert right[sure >= cut].mean() >= 0.9
    # Calibrated confidences above c are right (1 + c) / 2 of the time.
    assert abs(cut - 0.8) < 0.03


def test_beaker_and_training_see_the_same_bird():
    """The crop from the whole photo, and the middle of the stored crop."""
    steps = np.linspace(0, 1, 600, dtype=np.float32)
    photo = np.stack(np.meshgrid(steps, steps[:500]), -1)
    photo = np.uint8(255 * np.dstack([photo, photo[..., :1] * 0.5]))
    facts = {"input_size": "224", "crop_margin": str(RUN_MARGIN)}
    facts |= {"pad_rgb": numbers(GREY), "mean": numbers(MEAN), "std": numbers(STD)}
    facts = {f"beaker.{key}": value for key, value in facts.items()}
    # The second box is so close to the edge that a part of the square is outside.
    for box in ([200, 150, 400, 300], [5, 10, 300, 200]):
        box = np.array(box, np.float32)
        direct = crop(photo, box, facts)
        stored = torch.from_numpy(square(photo, box, MARGIN, SIDE))[None]
        assert abs(direct - as_run(stored, 224).numpy()).mean() < 0.03


def test_unknown_places():
    network, nan = Place(5).eval(), math.nan
    places = [[50, 8, 100], [50, 8, nan], [nan, 8, 100], [nan, nan, nan]]
    with torch.inference_mode():
        logits = network(torch.tensor(places))
    assert logits.isfinite().all()
    assert not torch.allclose(logits[0], logits[1])
    assert torch.allclose(logits[2], logits[3])


def test_no_place_rules_a_species_out():
    place = torch.tensor([[0.0, -1000.0]])
    scores = Answer()(torch.zeros(1, 2), place, torch.tensor([True]))
    assert scores.softmax(-1).min() > 0.01


def test_shrunk_weights_stay_close():
    values = np.random.default_rng(0).normal(size=(64, 32)).astype(np.float32)
    values *= np.geomspace(0.01, 10, 32, dtype=np.float32)
    node = helper.make_node("Identity", ["w"], ["y"])
    out = helper.make_tensor_value_info("y", TensorProto.FLOAT, values.shape)
    tensors = [numpy_helper.from_array(values, "w")]
    graph = helper.make_graph([node], "g", [], [out], tensors)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    for bits, most in ((16, 0.001), (8, 0.01)):
        run = onnx.reference.ReferenceEvaluator(shrink(model, bits))
        found = run.run(None, {})[0]
        gap = np.abs(found - values).max(0) / np.abs(values).max(0)
        assert gap.max() < most
