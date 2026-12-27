# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "opencv-python-headless", "pytest"]
# ///
"""uv run --with-requirements test_grouping.py python -I -m pytest -q --rootdir . -p no:cacheprovider test_grouping.py"""

import importlib.util
from pathlib import Path

import numpy as np

SPEC = importlib.util.spec_from_file_location(
    "grouping", Path(__file__).with_name("grouping.py")
)
grouping = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(grouping)
X = np.nan


def similar(*rows):
    return np.array(rows, float)


def sequence(shots, alike=()):
    """`shots`: (second, focal length, pose or None, width of the edges) each"""
    rows = [
        {
            "uuid": f"s{i}",
            "original_filename": f"{i:03}",
            "capture_time": f"2026-05-01T06:00:{second:06.3f}",
            "focal_mm": str(focal),
        }
        for i, (second, focal, _, _) in enumerate(shots)
    ]
    entry = {
        "poses": {f"s{i}": s[2] for i, s in enumerate(shots) if s[2] is not None},
        "alike": alike,
    }
    seen = {f"s{i}": {"rank": (False, s[3])} for i, s in enumerate(shots) if s[3]}
    return grouping.Sequence("unit", entry, rows, seen)


def test_every_two_shots_of_a_group_are_similar():
    chain = similar([1, 0.9, 0.2], [0.9, 1, 0.8], [0.2, 0.8, 1])
    assert grouping.linked(chain, 0.7) == [[0, 1], [2]]
    assert grouping.linked(chain, 0.1) == [[0, 1, 2]]
    assert grouping.linked(chain, 0.95) == [[0], [1], [2]]


def test_what_is_not_known_does_not_split():
    blank = similar([1, 0.9, X], [0.9, 1, X], [X, X, X])
    assert grouping.linked(blank, 0.7) == [[0, 1, 2]]
    apart = similar([1, 0.1, X], [0.1, 1, X], [X, X, X])
    assert sorted(map(len, grouping.linked(apart, 0.7))) == [1, 2]


def test_series_as_in_the_program():
    s = sequence([(0, 400, 0, 1), (1.9, 400, 0, 1), (3.8, 190, 1, 1), (9, 190, 1, 1)])
    assert s.series(2) == [[0, 1], [2], [3]]
    assert s.series(10) == [[0, 1], [2, 3]]
    assert s.series(0) == [[0], [1], [2], [3]]


def test_an_unjudged_shot_goes_on_with_the_series():
    s = sequence([(0, 400, 0, 1), (1.5, 400, None, 1), (3, 400, 1, 1)])
    assert s.series(2) == [[0, 1]] and s.names == ["s0", "s2"]


def test_poses_hidden():
    shots = [(0, 400, 0, 2.0), (1, 400, 1, 1.0), (2, 400, 2, 3.0)]
    s = sequence(shots)
    assert s.score([[0, 1, 2]]) == (2, 1)
    assert s.score([[0, 1, 2]], keep=2) == (1, 2)
    assert s.score([[0], [1], [2]]) == (0, 3)
    assert sequence(shots, [["s1", "s2"]]).score([[0, 1, 2]]) == (1, 1)


def test_a_shot_without_a_bird_is_left_out():
    s = sequence([(0, 400, 0, 2.0), (1, 400, 1, None)])
    assert s.names == ["s0"] and s.missed == 1 and s.score([[0]]) == (0, 1)


def test_time_alone_at_a_length_between_two_pauses():
    line = np.array([[0, 100], [10, 60], [20, 40]])
    assert grouping.at_length(line, 50) == 15
    assert grouping.at_length(line, 100) == 0


def test_directions_turn_the_short_way_round():
    assert np.isclose(grouping.turned(np.radians(350), np.radians(10)), np.radians(20))


def test_a_sequence_without_any_bird(tmp_path):
    (tmp_path / "pose").mkdir()
    (tmp_path / "pose/readings.jsonl").write_text("")
    empty, count = sequence([]), 2
    look = {
        "uuid": np.array(["a", "b"]),
        "seen": {},
        "whole_thumbnail": np.ones((count, 32, 32)),
    }
    fit = {"scales": np.ones(4)}
    for which in ("whole", "close"):
        look |= {f"{which}_{k}": np.ones((count, 4)) for k in ("box", "head")}
        look |= {f"{which}_{k}": np.ones(count) for k in ("angle", "head_angle")}
        look |= {
            f"{which}_{k}": np.ones((count, 256)) for k in ("vector", "head_vector")
        }
        fit |= {f"{which}_{k}": np.ones(256) for k in ("vector", "head_vector")}
    grouping.measure_all([empty], look, tmp_path, fit)
    for name, setting in grouping.frozen().items():
        assert setting.counts([empty]).tolist() == [[0, 0]], name
