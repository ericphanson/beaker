# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2"]
# ///
"""Compares rules for the birds in the background with the judgments in background.csv (see PLAN.md).

    uv run evaluation/collage/background.py

The columns `area`, `side` and `height` are relative to the largest bird area, the longest shorter side, and the tallest
box in the photo.
"""

import csv
from pathlib import Path

import numpy as np

RULES = {
    "area": (1 / 4, 1 / 5, 1 / 6, 1 / 8),
    "side": (1 / 2, 0.45, 0.4, 1 / 3),
    "height": (1 / 2, 0.4, 1 / 3),  # not in the plan
}


def main() -> None:
    with open(Path(__file__).with_name("background.csv")) as file:
        rows = [row for row in csv.DictReader(file) if row["answer"][:4] != "none"]
    for title, some in (
        ("all", rows),
        ("without question marks", [r for r in rows if r["answer"][-1] != "?"]),
    ):
        belongs = np.array([row["answer"].startswith("with") for row in some])
        draws = np.random.default_rng(0).integers(0, len(some), (10000, len(some)))
        print(f"{title}: {belongs.sum()} belong, {(~belongs).sum()} in the background")
        today = None
        for measure, limits in RULES.items():
            values = np.array([float(row[measure]) for row in some])
            for limit in limits:
                kept = values >= limit
                agrees = 100.0 * (kept == belongs)
                today = agrees if today is None else today
                low, high = np.percentile((agrees - today)[draws].mean(1), [2.5, 97.5])
                print(
                    f"  {measure} {limit:.2f}: agrees {agrees.mean():.0f}%, "
                    f"{(agrees - today).mean():+.0f} [{low:+.0f}, {high:+.0f}], "
                    f"{(belongs & ~kept).sum()} missing, {(~belongs & kept).sum()} too many"
                )


if __name__ == "__main__":
    main()
