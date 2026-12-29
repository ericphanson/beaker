"""Tests of thin.py on a drawn bird: an ellipse with a beak and two legs."""

import cv2
import numpy as np

import thin


def bird(legs=(180, 230), beak=True) -> np.ndarray:
    picture = np.zeros((420, 460), np.uint8)
    cv2.ellipse(picture, (200, 180), (130, 70), 0, 0, 360, 1, -1)
    for x in legs:
        cv2.rectangle(picture, (x, 230), (x + 5, 340), 1, -1)
    if beak:
        cv2.rectangle(picture, (320, 176), (365, 182), 1, -1)
    return picture


BOX = [[60, 100, 370, 345, 0.9]]


def judged(
    cutout: np.ndarray, label: np.ndarray | None = None, boxes=BOX, complete=True
):
    return thin.judge(bird() if label is None else label, cutout * 255, complete, boxes)


def test_everything_is_kept():
    (row,) = judged(bird())
    assert row["parts"] == 3
    assert row["kept"] == 1 and not row["lost"] and not row["legs"]
    assert row["added"] == 0 and not row["extra"]


def test_a_lost_leg():
    (row,) = judged(bird(legs=(180,)))
    assert row["lost"] and row["legs"]
    assert 0.5 < row["kept"] < 0.7
    assert row["there"] > 0.97  # the failure rate would not see it


def test_a_lost_beak_is_not_a_leg():
    (row,) = judged(bird(beak=False))
    assert row["lost"] and not row["legs"]


def test_a_shift_by_a_pixel_is_no_error():
    (row,) = judged(np.roll(bird(), 1, axis=1))
    assert row["kept"] > 0.99 and row["added"] == 0


def test_a_twig():
    cutout = bird()
    cv2.rectangle(cutout, (330, 300), (440, 305), 1, -1)
    cv2.rectangle(cutout, (330, 200), (335, 300), 1, -1)
    cv2.rectangle(cutout, (260, 195), (335, 200), 1, -1)
    (row,) = judged(cutout)
    assert row["extra"] and row["added"] > 1
    (row,) = judged(cutout, complete=False)
    assert row["extra"] is None


def test_birds_that_do_not_count():
    assert not judged(bird(), boxes=[])  # not detected
    small = cv2.resize(bird(), None, fx=0.4, fy=0.4, interpolation=cv2.INTER_NEAREST)
    assert not judged(small, small, [[0, 0, 200, 200, 0.9]])
    strips = bird()
    strips[:, ::12] = strips[:, 1::12] = strips[:, 2::12] = 0  # behind grass
    assert not judged(strips, strips)
