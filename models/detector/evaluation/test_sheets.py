"""Checks of sheets.py on made-up items and answers whose result is known.

uv run --with-requirements sheets.py --with pytest pytest models/detector/evaluation/test_sheets.py
"""

import argparse
import json
import random
from dataclasses import asdict

import pandas as pd
import pytest
import sheets
from sheets import Item

A, B, HEAD = [0, 0, 100, 100], [50, 0, 150, 100], [60, 10, 80, 30]


def item(n, question, boxes, copy=0, kind="", **truth):
    made = Item(question, f"p{n}", "made", boxes, kind, truth, "known" if truth else "")
    made.sheet, made.item, made.copy = f"{n:03d}", 1, copy
    return asdict(made)


KEY = [
    item(1, "owner", [HEAD, A, B], kind="head"),
    item(2, "owner", [HEAD, A, B], kind="head", a="B"),
    item(3, "pair", [A, B]),
    item(4, "photo", [A]),
    item(5, "photo", [A], a="neither", b="1"),
    item(6, "whole", [A, B, HEAD]),
    # The first item again, with the letters the other way round
    item(1, "owner", [HEAD, B, A], copy=1, kind="head") | {"sheet": "007"},
]
SAID = ["B,,", "B,,", "two,,", "living,2,", "neither,1,", "3,-,1", "A,,"]


def collect(tmp_path, *judges):
    (tmp_path / "keys").mkdir(exist_ok=True)
    (tmp_path / "labels").mkdir(exist_ok=True)
    (tmp_path / "keys" / "dev.json").write_text(json.dumps(KEY))
    paths = []
    for n, said in enumerate(judges):
        rows = [f"{k['sheet']},1,{a}" for k, a in zip(KEY, said, strict=True) if a]
        paths.append(tmp_path / f"{n}.csv")
        paths[-1].write_text("\n".join(["sheet,item,a,b,c", *rows]))
    out = tmp_path / "judged.csv"
    sheets.collect(
        argparse.Namespace(data=tmp_path, part="dev", answers=paths, out=out)
    )
    if not out.exists():
        return None
    return pd.read_csv(out, dtype=str, keep_default_na=False).set_index("id")


def test_two_judges_who_agree(tmp_path, capsys):
    found = collect(tmp_path, SAID, SAID)
    assert found.answer["p1"] == "B" and found.answer["p3"] == "two"
    assert (found.answer["p4"], found.more["p4"]) == ("living", "2")
    told = json.loads(found.answer["p6"])
    boxes = json.loads(found.boxes["p6"])
    assert told["missing"] == 1 and [boxes[n - 1] for n in told["wrong"]] == [HEAD]
    assert len(found) == 4  # neither controls nor copies
    text = capsys.readouterr().out
    assert "judge 1: 1 of 1 controls right" in text
    assert "judge 1: 1 of 1 items answered alike twice" in text


def test_a_third_judge_decides(tmp_path, capsys):
    other = ["A,,", *SAID[1:]]
    assert collect(tmp_path, SAID, other) is None
    assert "1 items need a third judge" in capsys.readouterr().out
    assert collect(tmp_path, SAID, other, SAID).answer["p1"] == "B"


def test_three_judges_who_all_differ(tmp_path):
    judges = [[f"{x},,", *SAID[1:]] for x in ("A", "B", "none")]
    assert collect(tmp_path, *judges).answer["p1"] == "unsure"


def test_whole_photos_are_decided_box_by_box(tmp_path):
    judges = [[*SAID[:5], x, SAID[6]] for x in ("3,-,1", "3,2,4", "-,2,2")]
    found = collect(tmp_path, *judges)
    told, boxes = json.loads(found.answer["p6"]), json.loads(found.boxes["p6"])
    assert [boxes[n - 1] for n in told["wrong"]] == [HEAD]
    assert [boxes[n - 1] for n in told["extra"]] == [B]
    assert told["missing"] == 2


def test_a_third_judge_may_answer_only_what_is_open(tmp_path):
    unsure = [*SAID[:5], "-,unsure,1", SAID[6]]
    said = [None] * 5 + ["3,-,1", None]
    told = json.loads(collect(tmp_path, SAID, unsure, said).answer["p6"])
    assert told["unsure"] == [] and len(told["wrong"]) == 1


def test_boxes_that_nobody_can_judge(tmp_path):
    judges = [[*SAID[:5], x, SAID[6]] for x in ("3,-,1", "-,3,1", "-,-,1")]
    told = json.loads(collect(tmp_path, *judges).answer["p6"])
    assert len(told["unsure"]) == 1 and told["wrong"] == told["extra"] == []


def test_an_answer_that_is_not_allowed_is_named(tmp_path):
    for n, bad in ((0, "D,,"), (2, "yes,,"), (3, "living,,"), (5, "7,-,0")):
        said = [*SAID[:n], bad, *SAID[n + 1 :]]
        with pytest.raises(SystemExit, match=KEY[n]["sheet"]):
            collect(tmp_path, SAID, said)


def test_other_letters_keep_the_truth():
    made = Item("owner", "p", "made", [HEAD, B, A], "head", {"a": 0})
    whole = Item("whole", "p", "made", [A, B, HEAD], "", {"wrong": [3], "missing": 0})
    for seed in range(20):
        new = sheets.letters_drawn(made, random.Random(seed))
        assert new.boxes["ABCDE".index(new.truth["a"]) + 1] == B
        new = sheets.letters_drawn(whole, random.Random(seed))
        assert new.boxes[new.truth["wrong"][0] - 1] == HEAD


def test_mixed():
    assert sheets.mixed([1, 2, 3, 4, 5], "ab") == [1, 2, "a", 3, 4, "b", 5]


def test_copies_of_a_pair_are_dropped():
    near = [1, 0, 100, 100]
    assert len(sheets.different([[A, B], [B, near], [A, HEAD]])) == 2


def test_cut_boxes():
    left = {"x": 0, "y": 0, "width": 600, "height": 600}
    assert sheets.is_cut([500, 100, 600, 200], left, 1000, 600)
    assert not sheets.is_cut([500, 100, 590, 200], left, 1000, 600)
    assert not sheets.is_cut([0, 100, 90, 600], left, 1000, 600)
