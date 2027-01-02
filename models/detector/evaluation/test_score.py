"""Checks of score.py on made-up answers whose result is known.

uv run --with-requirements score.py --with pytest pytest models/detector/evaluation/test_score.py
"""

import json

import numpy as np
import pandas as pd
import pytest
import score
from score import Answer, Truth, boxes_of

PHOTO = {
    "source": "made",
    "width": 1000,
    "height": 1000,
    "count": 2,
    "light": 100,
    "grey": False,
}
LEFT, RIGHT = [100, 100, 300, 300], [600, 100, 800, 300]
HEAD, EYE, BEAK = [100, 100, 160, 160], [120, 120, 130, 130], [100, 125, 110, 135]


def truth(birds, parts=(), complete=True, **photo):
    return Truth(
        boxes_of(birds),
        np.zeros(len(birds), bool),
        [(kind, bird, np.array(box, float)) for kind, bird, box in parts],
        complete,
        True,
        PHOTO | photo,
    )


def answer(birds, parts=()):
    return Answer(
        boxes_of(birds), [(k, b, np.array(box, float)) for k, b, box in parts]
    )


def measure(name, truth_, answer_, subgroup="all"):
    files = pd.DataFrame([{"group": "g", "source": "made"}])
    rows = {"it": score.tables({"p": truth_}, {"p": answer_})}
    table = score.show_table(files, rows, "each")
    found = table[(table.measure == name) & (table.subgroup == subgroup)]
    return found.value.item() if len(found) else None


def test_a_right_answer_has_no_fault():
    parts = [(1, 0, HEAD), (2, 0, EYE), (3, 0, BEAK)]
    it = (
        truth([LEFT, RIGHT], parts),
        answer([RIGHT, LEFT], [(k, 1, b) for k, _, b in parts]),
    )
    for name in (
        "birds missed, %",
        "false birds per 100 photos",
        "doubles per 100 birds",
        "pieces per 100 birds",
        "reported heads wrong, %",
        "reported eyes wrong, %",
        "beaks missed, %",
    ):
        assert measure(name, *it) == 0, name
    assert measure("birds, F1", *it) == 100
    assert measure("eyes, F1", *it) == 100
    assert measure("birds with a visible eye that get a right one, %", *it) == 100


def test_a_missed_and_a_false_bird():
    it = truth([LEFT, RIGHT]), answer([LEFT, [100, 700, 300, 900]])
    assert measure("birds missed, %", *it) == 50
    assert measure("false birds per 100 photos", *it) == 100
    assert measure("birds, F1", *it) == 50
    assert measure("doubles per 100 birds", *it) == 0


def test_doubles_and_pieces():
    twice = [100, 100, 300, 260]
    piece = [100, 100, 160, 160]
    it = truth([LEFT]), answer([LEFT, twice, piece])
    assert measure("doubles per 100 birds", *it) == 100
    assert measure("pieces per 100 birds", *it) == 100
    assert measure("false birds per 100 photos", *it) == 200


def test_a_box_that_judges_call_a_second_bird_is_no_double():
    twice = [100, 100, 300, 260]
    it = truth([LEFT], complete=False)
    it.pairs.append({"boxes": boxes_of([LEFT, twice]), "answer": "two"})
    said = answer([LEFT, twice])
    assert measure("doubles per 100 birds", it, said) == 0
    assert measure("judged pairs of two birds, both reported, %", it, said) == 100
    it.pairs[0]["answer"] = "same"
    assert measure("doubles per 100 birds", it, said) == 100


def test_false_birds_count_only_where_all_birds_are_boxed():
    it = truth([LEFT], complete=False), answer([LEFT, RIGHT])
    assert measure("false birds per 100 photos", *it) is None


def test_skipped_birds_are_neither_missed_nor_wrong():
    it = truth([LEFT, RIGHT])
    it.skip[1] = True
    assert measure("birds missed, %", it, answer([LEFT])) == 0
    assert measure("false birds per 100 photos", it, answer([LEFT, RIGHT])) == 0


def test_as_many_birds_as_possible_are_paired():
    # The second box fits both birds, the first one only the first.
    a, b = [0, 0, 100, 100], [0, 40, 100, 140]
    said = [[0, 20, 100, 120], [0, -30, 100, 70]]
    assert measure("birds missed, %", truth([a, b]), answer(said)) == 0


def test_parts():
    labels = [(1, 0, HEAD), (2, 0, EYE)]
    far = [150, 150, 160, 160]
    near = [128, 120, 132, 130]  # its centre is within a tenth of the head
    for eye, wrong in ((far, 100), (near, 0)):
        it = truth([LEFT], labels), answer([LEFT], [(1, 0, HEAD), (2, 0, eye)])
        assert measure("reported eyes wrong, %", *it) == wrong
        assert measure("eyes missed, %", *it) == wrong
    two = answer([LEFT], [(1, 0, HEAD), (2, 0, EYE), (2, 0, far)])
    name = "birds with one visible eye that get two, %"
    assert measure(name, truth([LEFT], labels), two) == 100
    assert measure("reported eyes wrong, %", truth([LEFT], labels), two) == 50


def test_a_contested_head_with_the_wrong_owner():
    behind = [80, 80, 280, 280]
    it = truth([LEFT, behind], [(1, 0, HEAD)])
    name = "contested heads given to the wrong bird, %"
    assert measure(name, it, answer([LEFT, behind], [(1, 0, HEAD)])) == 0
    assert measure(name, it, answer([LEFT, behind], [(1, 1, HEAD)])) == 100
    assert (
        measure("reported heads wrong, %", it, answer([LEFT, behind], [(1, 1, HEAD)]))
        == 0
    )
    name = "contested heads with the right bird, %"
    assert measure(name, it, answer([LEFT, behind])) == 0


def judged(question, boxes, said, kind="", more=""):
    row = [question, kind, json.dumps(boxes), said, more]
    return pd.DataFrame([row], columns=["question", "kind", "boxes", "answer", "more"])


def test_judged_owners():
    behind = [80, 80, 280, 280]
    it = truth([], complete=False, count=-1)
    score.correct(it, judged("owner", [HEAD, LEFT, behind], "B", "head"))
    name = "contested heads given to the wrong bird, %"
    assert measure(name, it, answer([LEFT, behind], [(1, 1, HEAD)])) == 0
    assert measure(name, it, answer([LEFT, behind], [(1, 0, HEAD)])) == 100
    it.contested[0]["answer"] = "none"
    assert measure(name, it, answer([LEFT, behind], [(1, 0, HEAD)])) is None


def test_judged_photos():
    told = json.dumps({"missing": 1, "wrong": [2], "extra": [], "unsure": []})
    it = truth([], complete=False)
    score.correct(it, judged("whole", [LEFT, RIGHT], told))
    assert measure("birds missed, %", it, answer([LEFT])) == 50
    assert measure("false birds per 100 photos", it, answer([LEFT, RIGHT])) == 100
    name = "photos without birds that get one, %"
    empty = truth([], count=0)
    assert measure(name, empty, answer([LEFT])) == 100
    assert measure(name, empty, answer([])) == 0
    score.correct(empty, judged("photo", [LEFT], "living", more="0"))
    assert measure(name, empty, answer([LEFT])) is None
    assert measure("false birds per 100 photos", empty, answer([LEFT])) is None


def test_an_unlabeled_bird_excuses_the_photo():
    piece, other = [110, 110, 200, 200], [600, 600, 700, 700]
    for box, said, complete in (
        (other, "neither", True),
        (piece, "living", True),
        (other, "living", False),
    ):
        it = truth([LEFT])
        score.correct(it, judged("extra", [box], said, more="1"))
        assert it.birds_complete == complete


def test_intervals_come_from_groups():
    # 40 groups of 5 equal photos: the interval is that of 40 draws, not of 200.
    files = pd.DataFrame(
        [{"group": g, "source": "made"} for g in range(40) for _ in range(5)]
    )
    right = {i: truth([LEFT]) for i in range(200)}
    said = {i: answer([LEFT] if (i // 5) % 2 else []) for i in range(200)}
    all_found = {i: answer([LEFT]) for i in range(200)}
    rows = {"a": score.tables(right, said), "b": score.tables(right, all_found)}
    table = score.show_table(files, rows, "all")
    a, b = table[table.measure == "birds missed, %"].to_dict("records")
    assert a["value"] == 50 and b["value"] == 0
    assert a["high"] - a["low"] == pytest.approx(2 * 196 * (0.25 / 40) ** 0.5, abs=4)
    assert b["change"] == -50 and b["change high"] < -30
    assert (b["only first"], b["only this"]) == (100, 0)


def test_variants_are_compared_with_the_rules_that_they_change():
    lists = score.comparisons("test1")
    assert lists[1] == ["new:plain", "new:tiles", "new:close"]
    for names in lists[2:]:
        old = names[0].startswith("base:")
        assert all(name.startswith("new-") != old for name in names[1:])
    assert "new:tiles" in lists[3]


def test_a_sealed_part_stays_shut(monkeypatch, tmp_path, capsys):
    command = ["score.py", "show", "--data", str(tmp_path), "--part", "test1", "x"]
    monkeypatch.setattr("sys.argv", command)
    with pytest.raises(SystemExit, match="sealed"):
        score.main()
    assert not capsys.readouterr().out
