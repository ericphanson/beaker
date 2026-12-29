"""uv run --with-requirements score.py --with pytest python -m pytest test_strips.py"""

import numpy as np
import strips


def test_a_box_near_the_edge_reaches_it():
    # The same numbers as in the test of cutout.rs.
    old, new = strips.at_edge([3.2, 4.0, 302.5, 196.4, 0.9], (200, 1000), 0.01)
    assert (old, new) == ([3, 4, 303, 197], [0, 4, 303, 200])
    old, new = strips.at_edge([4, 4, 304, 196], (200, 308), 0.01)
    assert old == new


def test_a_strip_at_the_edge_is_seen_and_filled():
    label = np.zeros((200, 400), np.uint8)
    label[100:, 50:250] = 1  # cut off below
    unclipped = np.where(label > 0, 255, 0).astype(np.uint8)
    after = unclipped.copy()
    after[196:] = 0
    assert strips.strips(label, unclipped, unclipped) == (True, False)
    assert strips.strips(label, unclipped, after) == (True, True)
    box = [50, 100, 250, 198, 0.9]
    assert (strips.filled(after, unclipped, [box], 0.01) == unclipped).all()
    assert (strips.filled(after, unclipped, [box], 0.0) == after).all()
    whole = np.zeros_like(label)
    whole[50:150, 50:250] = 1
    assert strips.strips(whole, whole * 255, whole * 255) == (False, False)
