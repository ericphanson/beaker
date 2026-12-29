"""Tests for errors that would otherwise go unnoticed. Run them with `uv run --with pytest pytest test_identify.py`."""

import math

import numpy as np
import torch
from check import crop
from data import MEAN, RUN_MARGIN, STD, as_run
from evaluate import threshold
from export import numbers
from model import Answer, Place
from pack import GREY, MARGIN, SIDE, square


def test_threshold_holds_and_is_the_lowest():
    dice = np.random.default_rng(0)
    sure = dice.random(20000)
    right = dice.random(20000) < sure
    cut = threshold(sure, right, 0.9)
    assert right[sure >= cut].mean() >= 0.9
    # With calibrated confidences, the accuracy of all answers above c is (1 + c) / 2.
    assert abs(cut - 0.8) < 0.03


def test_beaker_and_training_see_the_same_bird():
    """Compares the crop from the original photo with the center of the stored crop."""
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
