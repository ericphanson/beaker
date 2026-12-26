# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "pillow", "polars", "pytest", "scipy"]
# ///
"""Made-up photos and answers with a known result: `uv run test_second.py`"""

import csv
import sys
from types import SimpleNamespace

import pytest

import second
from score import Report
from test_score import Shots, bird, question


class Made(second.Choices):
    """The program's answers by its rules, because it never saw these photos."""

    def __init__(self, facts, gap=2):
        super().__init__(None, "dev", facts, gap)


def test_which_bird_is_judged():
    """A takes the small sharp bird, G the large one, which has more pixels."""
    birds = [bird(50, side=900.0), bird(10, pixels=40, side=100.0)]
    choices = Made(Shots([("flickr", "p", [{"birds": birds}, {}])]))
    judged = [choices.judges_the_largest(letter, "0-0") for letter in "AG"]
    assert judged == [False, True]


def pair(facts, k, best, reject="-", **more):
    said = {"bird": "yes", "one": "yes", "best": best, "reject": reject}
    shots = (f"{k}-0", f"{k}-1")
    return question(facts, "two", "flickr to 2 s", shots, [said, said], **more)


def small_and_sharp(count, source="flickr"):
    """The program keeps b, whose head is small and sharp; G, B, C and the first shot say a."""
    shots = [{"birds": [bird(50)]}, {"birds": [bird(10, pixels=20)]}]
    for shot, whole in zip(shots, (10, 50)):
        shot["birds"][0]["whole_sharpness"] = bird(whole)["sharpness"]
    alone = ("flickr", "another", [{}])
    return Shots([(source, f"p{k}", shots) for k in range(count)] + [alone])


def test_who_keeps_what():
    choices = Made(small_and_sharp(1))
    assert choices.cases["A"] == [(x, "flickr", "0-1", "0-0") for x in "GBCEF"]
    assert choices.cases["G"] == [("D", "flickr", "0-0", "0-1")]
    assert choices.pairs() == {("0-0", "0-1"): "flickr"}
    bare = [{"birds": [bird(50)]}, {"birds": [bird(10, part="bird")]}]
    choices = Made(Shots([("pairs", "p", bare)]))
    assert ("D", "pairs", "0-0", "0-1") in choices.cases["A"]
    assert not any(Made(small_and_sharp(1), gap=0.5).cases.values())


def test_preferences():
    facts = small_and_sharp(4)
    choices = Made(facts)
    labels = [
        pair(facts, 0, "b"),
        pair(facts, 1, "a", "b"),
        pair(facts, 2, "ab"),
        pair(facts, 3, "b", bird_1="no", best_2=""),
    ]
    rows = second.preferences(labels, choices, "B")
    assert [row[0] for row in rows] == [1, 1, 0, 0, 0.5, 0.5]
    assert second.preferred(rows).value == 0.5
    assert second.spoilt(rows)[0] == pytest.approx(1 / 3)
    assert second.preferences(labels, choices, "D") == []
    with pytest.raises(SystemExit, match="nobody was asked"):
        second.preferences(labels[1:], choices, "B")


def test_shots_of_commons_have_to_be_alike():
    facts = small_and_sharp(2, "commons")
    labels = [pair(facts, 0, "b"), pair(facts, 1, "b", one_1="no")]
    assert len(second.preferences(labels, Made(facts), "B")) == 3


def of(best, reject="-", count=40):
    """What follows if all say the same, or as many as `best` has letters in turn"""
    facts = small_and_sharp(count)
    said = best if isinstance(best, list) else [best]
    rows = second.preferences(
        [pair(facts, k, said[k % len(said)], reject) for k in range(count)],
        Made(facts),
        "B",
    )
    return second.preferred(rows), second.spoilt(rows)


NOTHING = [(0.0, -0.1, 0.1)] * 2  # what people marked or finished is as high by either
LEANS = ["a", "a", "a", "b", "b"]  # to the shot that A does not keep


@pytest.mark.parametrize(
    "best, reject, letter, says",
    [
        ("a", "-", "G", "replaces A: better"),
        (LEANS, "-", "G", "replaces A: preferred, but not clearly"),
        (LEANS, "a", "G", "A stays"),
        ("ab", "-", "G", "A stays, undecided"),
        ("a", "-", "B", "replaces A: better"),
        (LEANS, "-", "B", "A stays, undecided"),
        ("ab", "b", "B", "replaces A: fewer spoilt shots"),
        ("ab", "b", "C", "A stays, undecided"),
        ("b", "-", "B", "A stays"),
        ("ab", "-", "B", "A stays, undecided"),
        ("ab", "-", "D", "replaces A: simpler and no worse"),
        ("ab", "a", "D", "A stays"),
    ],
)
def test_decisions(best, reject, letter, says):
    share, gap = of(best, reject)
    found = second.decision(letter, "A", share, share, gap, gap, NOTHING, NOTHING)
    assert found == says


def test_the_new_part_must_not_disagree():
    (bad, none), (good, _), (leaning, _) = of("a"), of("b"), of(LEANS)
    for letter, both in (("B", bad), ("G", bad), ("G", leaning)):
        found = second.decision(letter, "A", both, good, none, none, NOTHING, NOTHING)
        assert found == "A stays, undecided"


def test_what_people_chose_can_stop_every_rule():
    share, none = of("a")
    lower = [NOTHING[0], (0.1, 0.01, 0.2)]
    for letter in second.ALTERNATIVES:
        found = second.decision(letter, "A", share, share, none, none, lower, NOTHING)
        assert found == "A stays: people's own choices rank clearly lower"


def test_the_first_shot_has_to_please_the_photographer_too():
    even, none = of("ab")
    worse, same = [(-0.1, -0.2, 0.1), (0.0, -0.1, 0.1)], [NOTHING[0], (0.1, -0.1, 0.3)]
    says = [
        second.decision("E", "A", even, even, none, none, NOTHING, marked)
        for marked in (worse, same)
    ]
    assert "replaces" in says[0] and "stays" in says[1]


@pytest.mark.parametrize("best, chosen", [("a", "G"), ("b", "A")])
def test_the_others_are_held_against_what_remains_of_a_and_g(best, chosen):
    """G, B, C, E and F say a. If the judges do too, G replaces A, and then only D differs from it."""
    facts = small_and_sharp(40)
    made = [pair(facts, k, best) for k in range(40)], Made(facts)
    report = Report()
    assert second.question_1(report, made, made, made) == chosen
    says = {(r["question"], r["verdict"]) for r in with_heads(report) if r["verdict"]}
    decided = [question for question, _ in says if question.startswith("1.")]
    assert len(decided) == 6
    assert sum(f"1. {chosen} against" in question for question in decided) >= 5


def test_what_stopped_g_without_people_who_are_known(monkeypatch, tmp_path):
    """Of two people, the known one marked the shot that A prefers, the other one that of G."""
    facts = small_and_sharp(2, "commons")
    for name, photo in facts.photos.items():
        photo["kept"] = name in ("0-1", "1-0")
    labels = [pair(facts, k, "ab") | {"stratum": "commons two"} for k in range(2)]
    made = Made(facts)
    monkeypatch.setattr(second, "Choices", lambda *_: made)
    monkeypatch.setattr(second, "read_labels", lambda *_: labels)
    monkeypatch.setattr(second, "known_people", lambda: {"p0"})
    second.after(SimpleNamespace(dir=None, labels=tmp_path))
    with open(tmp_path / f"after-{second.NEW}.csv", newline="") as lines:
        rows = [row for row in csv.DictReader(lines) if row["what"] == "commons"]
    found = {row["variant"]: float(row["value"]) for row in rows}
    assert found == {"all": 0, "not known to ../sharpness": -1}


def with_heads(report):
    head = ""
    for row in report.rows:
        if "head" in row:
            head = row["head"]
        elif row.get("group") == "all":
            yield row | {"question": head}


def test_no_series_counts_twice():
    shots = [{"at": 0}, {"at": 1}, {"at": 5}]
    facts = Shots(
        [("flickr", "p", shots), ("flickr", "q", [{"at": k} for k in range(3)])]
    )
    said = {"bird": "yes", "groups": "abc", "best": "a", "reject": "b"}
    labels = [
        question(facts, "more", "flickr", [f"{n}-{k}" for k in range(3)], [said] * 2)
        for n in range(2)
    ] + [pair(facts, 0, "a", "b"), pair(facts, 1, "a", "b")]
    rows = second.spoilt_series(labels, Made(facts).program.users)
    found = [(names, no) for ((some,), _, _) in rows for names, no in some]
    two, three = (["0-0", "0-1"], {"0-1"}), (["1-0", "1-1", "1-2"], {"1-1"})
    assert found == [two, two, three, three]


def test_the_longest_pause_that_passes():
    """Of 200 pairs a second apart 2 are joined wrongly, of 200 two seconds apart 60."""
    facts = Shots(
        [("pairs", f"p{k}", [{"at": 0}, {"at": 1 + (k >= 200)}]) for k in range(400)]
    )
    for name, photo in facts.photos.items():
        photo["part"] = second.NEW
    labels = [pair(facts, k, "a") | {"stratum": "pairs to 2 s"} for k in range(400)]
    for row in [*labels[:2], *labels[200:260]]:
        row["one_1"] = row["one_2"] = "no"
    pauses = {seconds: Made(facts, seconds).program for seconds in (1, 2)}
    report = Report()
    assert second.question_2(report, labels, facts, pauses) == 1
    found = {
        (r["what"], r["variant"]): r for r in report.rows if r.get("group") == "all"
    }
    assert found["wrongly joined", "2 s"]["value"] == pytest.approx(62 / 400)
    exact = "wrongly joined, reckoned for exact times"
    assert found[exact, "2 s"]["value"] == pytest.approx(32 / 300)
    for row in labels[2:60]:
        row["one_1"] = row["one_2"] = "no"
    assert second.question_2(report, labels, facts, pauses) == 2


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
