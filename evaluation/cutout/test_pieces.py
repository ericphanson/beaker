"""Tests of pieces.py on a drawn bird: a body, the end of a tail behind a branch, and things that do not belong to it."""

import cv2
import numpy as np
import pieces
import pytest

BOX = [[50, 50, 370, 260, 0.9]]


def drawn(*things: str) -> np.ndarray:
    """The body has 16,000 pixels and the tail 800, which is 4.8% of the bird."""
    picture = np.zeros((300, 420), np.uint8)
    places = dict(
        body=(60, 60, 200, 80), tail=(280, 90, 40, 20), leaf=(150, 200, 20, 10),
        sliver=(100, 141, 100, 2), far=(395, 280, 10, 10),
    )  # fmt: skip
    for thing in things:
        x, y, width, height = places[thing]
        cv2.rectangle(picture, (x, y), (x + width - 1, y + height - 1), 1, -1)
    return picture


def judged(*cutouts, label=None, boxes=BOX, complete=True) -> list[dict]:
    label = drawn("body", "tail") if label is None else label
    return pieces.judge(label, [cut > 0 for cut in cutouts], complete, boxes)


def test_a_lost_tail_and_a_leaf():
    everything = drawn("body", "tail", "leaf")
    first, without = judged(everything, drawn("body"))
    assert first["lost"] == 0 and first["loose"] == pytest.approx(200 / 16800)
    assert without["lost"] == pytest.approx(800 / 16800) and without["loose"] == 0


def test_what_the_first_run_does_not_have_is_not_lost():
    _, second = judged(drawn("body"), drawn("body", "leaf"))
    assert second["lost"] == 0 and second["loose"] > 0.01


def test_a_piece_next_to_the_outline_is_not_loose():
    cutout = drawn("body", "sliver")
    cutout[140] = 0
    (row,) = judged(cutout)
    assert row["loose"] == 0


def test_a_piece_belongs_to_the_nearest_bird():
    label = drawn("body")
    label[250:290, 300:380] = 2
    boxes = [*BOX, [300, 250, 380, 290, 0.9]]
    big, small = judged(drawn("body", "far"), label=label, boxes=boxes)
    assert big["loose"] == 0 and small["loose"] == pytest.approx(100 / 3200)


def test_birds_without_a_box_or_photos_with_open_birds():
    assert judged(drawn("body"), boxes=[]) == []
    (row,) = judged(drawn("body", "leaf"), complete=False)
    assert row["loose"] is None and row["lost"] == 0
