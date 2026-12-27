# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "opencv-python-headless", "pillow", "polars", "pytest", "scikit-learn>=1.6"]
# ///
"""uv run --with-requirements test_hidden.py python -I -m pytest -q --rootdir . -p no:cacheprovider test_hidden.py"""

import importlib.util
from pathlib import Path

import numpy as np

SPEC = importlib.util.spec_from_file_location(
    "hidden", Path(__file__).with_name("hidden.py")
)
hidden = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(hidden)


def test_shape_of_a_square_at_the_edge():
    opacity = np.zeros((100, 100), np.uint8)
    opacity[20:60, 0:40] = 255
    opacity[30:40, 10:20] = 0
    fill, solid, pieces, outside, holes, _, at_edge, soft = hidden.shape(
        opacity, np.array([0, 20, 40, 60]), True
    )
    assert np.isclose(fill, 15 / 16) and pieces == 1 and holes == 1
    assert outside == 0 and soft == 0 and np.isclose(at_edge, 40 / 156)
    opacity[80:90, 80:88] = 255
    shape = hidden.shape(opacity, np.array([0, 20, 40, 60]), False)
    assert shape[2] == 2 and np.isclose(shape[3], 80 / 1580) and len(shape) == 7
    assert np.isnan(hidden.shape(opacity * 0, np.array([0, 20, 40, 60]), True)).all()


def test_numbers_of_a_perfect_and_a_constant_score():
    truth = np.arange(100) < 20
    ones = np.ones(100)
    assert np.allclose(hidden.numbers(truth.astype(float), truth, ones), 1)
    assert np.allclose(hidden.numbers(ones, truth, ones), [0, 0, 0.5])
    # Half of the wanted come first, the others last
    score = np.where(truth, np.where(np.arange(100) < 10, 2, 0), 1)
    assert np.allclose(hidden.numbers(score, truth, ones), 0.5)


def test_free_numbers_with_and_without_a_head():
    box = {"x1": 10, "y1": 20, "x2": 50, "y2": 40}
    bird = {"bbox": box, "confidence": 0.9, "angle_degrees": 180.0}
    without = hidden.free(bird, 100, 80)
    assert np.allclose(without[3:9], [0.25, 1, 1.25, 2, -1, 0]) and without[9] == 0
    head = {"bbox": {"x1": 10, "y1": 20, "x2": 20, "y2": 30}, "confidence": 0.8}
    whole = hidden.free(bird | {"head": head}, 100, 80)
    assert len(whole) == len(without)
    assert np.allclose(whole[9:14], [1, 0.8, 0.125, 0.25, np.sqrt(100 / 800)])
