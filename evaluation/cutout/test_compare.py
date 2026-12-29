"""Tests of compare.py: do the answers count for the right run?"""

from argparse import Namespace

import compare
import numpy as np
import polars as pl
import pytest


def graded(folder, better, capsys) -> list[str]:
    key = pl.DataFrame({"item": [1, 2, 3], "group": [7, 8, 9]})
    key = key.with_columns(
        left=pl.Series(["new", "old", "new"]), right=pl.Series(["old", "new", "old"])
    )
    key.write_csv(folder / "key.csv")
    answers = pl.DataFrame({"item": range(1, len(better) + 1), "better": better})
    answers.write_csv(folder / "answers.csv")
    compare.grade(Namespace(out=folder, runs=[]))
    return capsys.readouterr().out.splitlines()


def test_answers_count_for_the_run_on_that_side(tmp_path, capsys):
    new, old = graded(tmp_path, ["left", "right", "same"], capsys)
    assert new.startswith("new: better 2, as good 1, worse 0")
    assert old.startswith("old: better 0, as good 1, worse 2")


def test_all_items_need_an_answer(tmp_path, capsys):
    with pytest.raises(SystemExit):
        graded(tmp_path, ["left", "right"], capsys)


def test_sheets_hold_all_cells():
    cells = [np.full((2, 3, 3), k, np.uint8) for k in range(11)]
    first, second = compare.on_sheets(cells)
    assert first.shape == second.shape == (10, 6, 3)
    assert first[8, 3, 0] == 9 and second[0, 0, 0] == 10 and second[0, 3, 0] == 255
