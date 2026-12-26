# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "pillow", "polars", "pytest", "scipy"]
# ///
"""Made-up photos and answers with a known result: `uv run test_second.py`"""

import sys

import pytest

import second
from score import Report
from test_score import Shots, bird, question


class Made(second.Choices):
    """The program's answers by its rules, because it never saw these photos."""

    def __init__(self, facts, gap=2):
        super().__init__(None, "dev", facts, gap)


def pair(facts, k, best, reject="-", **more):
    said = {"bird": "yes", "one": "yes", "best": best, "reject": reject}
    shots = (f"{k}-0", f"{k}-1")
    return question(facts, "two", "flickr to 2 s", shots, [said, said], **more)


def small_and_sharp(count, source="flickr"):
    """The program keeps b, whose head is small and sharp; B, C and the first shot say a."""
    shots = [{"birds": [bird(50)]}, {"birds": [bird(10, pixels=20)]}]
    for shot, whole in zip(shots, (10, 50)):
        shot["birds"][0]["whole_sharpness"] = bird(whole)["sharpness"]
    alone = ("flickr", "another", [{}])
    return Shots([(source, f"p{k}", shots) for k in range(count)] + [alone])


def test_who_keeps_what():
    choices = Made(small_and_sharp(1))
    assert choices.cases == [(x, "flickr", "0-1", "0-0") for x in "BCEF"]
    bare = [{"birds": [bird(50)]}, {"birds": [bird(10, part="bird")]}]
    choices = Made(Shots([("pairs", "p", bare)]))
    assert ("D", "pairs", "0-0", "0-1") in choices.cases
    assert Made(small_and_sharp(1), gap=0.5).cases == []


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
    facts = small_and_sharp(count)
    rows = second.preferences(
        [pair(facts, k, best, reject) for k in range(count)], Made(facts), "B"
    )
    return second.preferred(rows), second.spoilt(rows)


@pytest.mark.parametrize(
    "best, reject, letter, says",
    [
        ("a", "-", "B", "replaces A: better"),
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
    assert second.decision(letter, share, share, gap, gap) == says


def test_the_new_part_must_not_disagree():
    (bad, none), (good, _) = of("a"), of("b")
    assert second.decision("B", bad, good, none, none) == "A stays, undecided"


def test_the_first_shot_has_to_please_the_photographer_too():
    even, none = of("ab")
    assert "replaces" in second.decision("E", even, even, none, none, [-0.1, 0.0])
    assert "stays" in second.decision("E", even, even, none, none, [-0.1, 0.1])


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
