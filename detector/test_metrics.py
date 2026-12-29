"""Tests for the metrics and the label handling, where a bug would lead to wrong results instead of an error."""

import numpy as np
from data import BIRD, HEAD, Labels
from metrics import auc, average_precision, best_threshold, bird_report, match


def photo(boxes, scores, truth, ignore=()):
    n, m = len(boxes), len(ignore)
    return {
        "boxes": np.array(boxes, float).reshape(-1, 4),
        "scores": np.array(scores, float),
        "classes": np.zeros(n, int),
        "labels": Labels(
            truth, [BIRD] * len(truth), [np.nan] * len(truth), ignore, [-1] * m
        ),
        "width": 100,
        "height": 100,
    }


def test_perfect_boxes_score_one():
    truth = [[0, 0, 10, 10], [20, 20, 40, 40]]
    report = bird_report([photo(truth, [0.9, 0.8], truth)], 0.5)
    assert (
        report["AP50"] == report["AP"] == report["recall"] == report["precision"] == 1
    )


def test_second_box_on_a_bird_is_wrong_but_one_in_an_ignored_region_is_not():
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 9], [50, 50, 60, 60]], float)
    truth, ignore = np.array([[0, 0, 10, 10.0]]), np.array([[45, 45, 70, 70.0]])
    verdict, found = match(boxes, np.array([0.9, 0.8, 0.7]), truth, ignore, 0.5)
    assert verdict.tolist() == [1, 0, -1]
    assert found.tolist() == [0, -1, -1]


def test_average_precision_by_hand():
    # Correct, wrong, correct, with 2 labels: 0.5 * 1 + 0.5 * 2/3
    assert np.isclose(
        average_precision(np.array([3, 2, 1.0]), np.array([1, 0, 1]), 2), 0.5 + 1 / 3
    )


def test_auc_counts_ties_as_half():
    assert auc(np.array([1.0, 2]), np.array([0.0, 0])) == 1
    assert auc(np.array([1.0]), np.array([1.0])) == 0.5


def test_flip_and_squash_move_angles_with_the_pixels():
    labels = Labels([[10, 20, 30, 40]], [BIRD], [np.pi / 4], [], [])
    flipped = labels.flip(100)
    assert flipped.boxes.tolist() == [[70, 20, 90, 40]]
    assert np.isclose(flipped.orient[0], 3 * np.pi / 4)
    squashed = labels.map(np.array([0.5, 1.0]), np.zeros(2))
    assert np.isclose(np.tan(squashed.orient[0]), 2)


def test_a_box_cut_by_the_edge_becomes_an_ignored_region():
    labels = Labels([[-80, 0, 20, 10], [0, 0, 50, 50]], [BIRD, BIRD], [0, 0], [], [])
    cut = labels.clip(100, 100, smallest=3)
    assert cut.boxes.tolist() == [[0, 0, 50, 50]]
    assert cut.ignore.tolist() == [[0, 0, 20, 10]]


def test_each_class_gets_its_own_threshold():
    truth = [[0, 0, 10, 10], [20, 20, 40, 40]]
    one = photo([*truth, [60, 60, 70, 70]], [0.7, 0.5, 0.4], truth)
    assert 0.4 < best_threshold([one]) <= 0.5
    one["classes"][:] = one["labels"].classes[:] = HEAD
    assert 0.4 < best_threshold([one], HEAD) <= 0.5
