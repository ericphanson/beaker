# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "opencv-python-headless", "pillow", "polars", "pytest", "scipy"]
# ///
"""What follows from made-up results: `uv run test_order.py`. Apart from test_rules.py, because ../series and
../sharpness both have a score.py."""

import sys

import numpy as np
import pytest

import order


@pytest.mark.parametrize(
    "share, spoilt, marked, expected",
    [
        ([1] * 10 + [0] * 90, 0.0, 0.0, "W replaces A"),
        ([1] * 45 + [0] * 55, 0.0, 0.0, "A stays: W is not clearly preferred"),
        ([1] * 10 + [0] * 90, -0.1, 0.0, "A stays: the shot of W is clearly more"),
        ([1] * 10 + [0] * 90, 0.0, 0.1, "A stays: people's own choices"),
    ],
)
def test_the_order_by_the_plan(share, spoilt, marked, expected):
    preference = order.second.Share(share, np.ones(100), np.arange(100))
    around = [(gap, gap - 0.05, gap + 0.05) for gap in (spoilt, marked)]
    assert order.decision(preference, *around[:1], around[1:]).startswith(expected)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
