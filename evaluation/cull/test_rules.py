# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "opencv-python-headless", "polars", "pytest", "scipy"]
# ///
"""Made-up answers with a known result: `uv run test_rules.py`"""

import sys

import numpy as np
import pytest

import rules
import sheets


def table(**columns):
    rows = len(next(iter(columns.values())))
    usual = {"weight": np.ones(rows), "group": np.arange(rows).astype(str)}
    return usual | {name: np.array(column) for name, column in columns.items()}


def head(size, width, x=0.0):
    """What the program says of a bird whose head is `size` px wide and high"""
    box = dict(x1=x, y1=0.0, x2=x + size, y2=size)
    pixels = round(0.6 * size)
    about = {
        "part": "head",
        "verdict": "sharp" if width <= 1.2 else "soft",
        "blur": 1.0,
    }
    about |= {"pixels": pixels, "resolved": pixels / width}
    if pixels < 32:
        about["verdict"] = "too_small"
    elif width >= 1.9:
        about["verdict"] = "blurred"
    return {"bbox": box, "head": {"bbox": box}, "sharpness": about}


def test_measures_of_a_head():
    found = rules.judged({"birds": [head(100, 2.0)]})
    assert found["kind"] == "head" and found["blurred"] and found["same"]
    assert found["1/e"] == pytest.approx(0.5)
    assert found["s/e"] == pytest.approx(50)
    assert found["√s/e"] == pytest.approx(5)


def test_large_heads_may_have_wider_edges():
    # (800 / 200)^¼ = 1.41, so an edge of 2.5 px counts as 1.77 px.
    assert not rules.judged({"birds": [head(800, 2.5)]})["blurred"]
    assert rules.judged({"birds": [head(800, 2.8)]})["blurred"]


def test_each_rule_takes_its_best_bird():
    found = rules.judged({"birds": [head(100, 1.0), head(400, 1.5, 500.0)]})
    assert not found["same"] and found["width"] == pytest.approx(1.0)
    assert found["s/e"] == pytest.approx(400 / 1.5) and found["1/e"] == pytest.approx(1)


def test_what_has_no_head_is_never_thrown_out():
    body = {"bbox": head(100, 9)["bbox"]}
    body["sharpness"] = head(100, 9)["sharpness"] | {
        "part": "bird",
        "verdict": "no_head",
    }
    kinds = [rules.judged(row) for row in ({"birds": [body]}, {"birds": []}, {})]
    assert [k["kind"] for k in kinds] == ["bird", "none", "none"]
    rows = table(
        **{"s/e": [k["s/e"] for k in kinds], "blurred": [k["blurred"] for k in kinds]}
    )
    assert not rules.thrown(rows, "s/e", 1e9).any()
    assert not rules.thrown(rows, "blurred").any()


def example():
    # Kept shots at 10, 20 … 200, deleted ones at 5, 15 … 95 and one without a head
    kept, dud = np.arange(10, 201, 10.0), np.append(np.arange(5, 96, 10.0), np.nan)
    is_kept = np.arange(31) < 20
    return table(**{"s/e": np.append(kept, dud), "kept": is_kept, "dud": ~is_kept})


def test_duds_at_a_given_loss():
    # Of 20 kept shots, 5% is one: the limit may lie at 20, above the duds at 5 and 15.
    none, one, two = rules.caught_at(example(), "s/e", np.array([0, 0.05, 0.10]))
    assert none == pytest.approx(1 / 11) and one == pytest.approx(2 / 11)
    assert two == pytest.approx(3 / 11)
    assert rules.at_most("s/e")(example()) == pytest.approx(2 / 11)
    assert none < rules.area("s/e")(example()) < two


def test_a_dud_without_a_head_is_not_caught():
    all_lost = rules.caught_at(example(), "s/e", np.array([1.0]))
    assert all_lost == pytest.approx(10 / 11)


def test_weights_count():
    rows = example()
    rows["weight"] = np.where(rows["s/e"] == 10, 3.0, 1.0)
    # The kept shot at 10 now stands for 3 of 22, more than may be lost.
    assert rules.at_most("s/e")(rows) == pytest.approx(1 / 11)


def test_the_limit_is_round_and_loses_little():
    rows = example()
    assert rules.limit_on(rows, "s/e", 0.05) == 20
    assert rules.limit_on(rows, "s/e", 0.03) == 10
    out = rules.thrown(rows, "s/e", 20)
    assert rules.share(out, rows["kept"], rows["weight"]) == pytest.approx(0.05)


def test_photographers_weigh_the_same():
    rows = table(kept=[True] * 4, dud=[False] * 4, group=["a", "a", "a", "b"])
    out = np.array([True, True, True, False])
    assert rules.share(out, rows["kept"], rows["weight"]) == pytest.approx(0.75)
    rows = rules.by_person(rows)
    assert rules.share(out, rows["kept"], rows["weight"]) == pytest.approx(0.5)


def made_up(rng, best):
    """200 photos, of which `best` tells the kept ones from the duds, and the other measures less so.
    Beaker's word finds a few of the duds."""
    truth = rng.random(200) < 0.4
    columns = {
        rule: np.exp(2 * truth + rng.normal(0, 0.5 if rule == best else 2.0, 200))
        for rule in rules.MEASURES
    }
    called = ~truth & (rng.random(200) < 0.2)
    return table(**columns, blurred=called, kept=truth, dud=~truth)


@pytest.mark.parametrize("best", list(rules.MEASURES))
def test_a_clearly_better_measure_is_chosen(best):
    assert rules.choice(made_up(np.random.default_rng(1), best)) == best


def test_among_equals_the_one_that_is_easy_to_explain_is_chosen():
    rows = made_up(np.random.default_rng(2), "√s/e")
    rows["s/e"], rows["1/e"] = rows["√s/e"], rows["√s/e"]
    assert rules.choice(rows) == rules.PREFERRED[0] == "s/e"


def test_the_word_stays_if_no_limit_does_better():
    rows = made_up(np.random.default_rng(3), "s/e")
    rows["blurred"] = rows["dud"]
    gain, _, high = rules.beyond_word(rows, "s/e")
    assert gain < 0 and high <= 0
    assert rules.choice(rows) == rules.WORD


def test_the_authors_own_shots_choose():
    lost = {"1/e": 0, "s/e": 1, "√s/e": 0}
    caught = {"1/e": [0.5, 0.5, 0.5], "s/e": [1, 1, 0], "√s/e": [0.8, 0.8, 0.5]}
    # 70% are more than 67%, but not by 5 points.
    assert rules.by_own(lost, caught) == "s/e"
    caught["√s/e"] = [0.8, 0.8, 0.6]
    assert rules.by_own(lost, caught) == "√s/e"
    # Whatever it catches, a rule may throw out one of the kept shots and no more.
    assert rules.by_own(lost | {"√s/e": 2}, caught) == "s/e"
    assert rules.by_own(lost | {"√s/e": 2, "s/e": 2}, caught) == "1/e"
    assert rules.by_own(dict.fromkeys(lost, 2), caught) is None


@pytest.mark.parametrize(
    "lost, caught, expected",
    [
        ((0.03, 0.01, 0.08), (0.5, 0.4, 0.6), "passes"),
        ((0.03, 0.01, 0.12), (0.5, 0.4, 0.6), "not shown"),
        ((0.03, 0.01, 0.08), (0.3, 0.05, 0.6), "not shown"),
        ((0.06, 0.02, 0.09), (0.5, 0.4, 0.6), "fails"),
        ((0.03, 0.01, 0.08), (0.2, 0.15, 0.3), "fails"),
    ],
)
def test_outcomes_of_the_plan(lost, caught, expected):
    fine = (0.0, 0.0, 0.05), (0.9, 0.8, 1.0)
    # Over photos and over photographers, both have to be good.
    assert rules.outcome([lost, fine[0]], [caught, fine[1]]).startswith(expected)
    assert rules.outcome([fine[0], lost], [fine[1], caught]).startswith(expected)


def on_the_test(lost_small, lost_large, small_duds):
    """100 good shots each of small and large heads, of which so many are thrown out, and 100 duds, all
    thrown out, of which so many have small heads"""
    under = rules.LIMIT / 2
    value = np.full(300, 2.0 * rules.LIMIT)
    value[:lost_small] = value[100 : 100 + lost_large] = value[200:] = under
    size = np.repeat([50.0, 500.0, 500.0], 100)
    size[200 : 200 + small_duds] = 50
    is_kept = np.arange(300) < 200
    rows = table(**{rules.RULE: value, "size": size, "kept": is_kept, "dud": ~is_kept})
    rows |= {"source": np.full(300, "inat"), "truth": np.full(300, "")}
    out = rules.Report()
    rules.of_rules(out, rows, [(rules.RULE, rules.LIMIT)])
    return rules.verdict(out, rows)


def test_a_size_of_head_that_fails_is_left_alone():
    assert on_the_test(2, 2, 90) == "passes"
    # 18 of 100 small heads are lost, 9% in all. Without them the rule loses 1% and catches half the duds.
    says = on_the_test(18, 1, 50)
    assert says.startswith("fails") and says.endswith("and then: passes")
    # Then it catches nothing.
    assert "and then: fails: it finds too few duds" in on_the_test(18, 0, 100)


def test_the_test_is_asked_most_about_what_may_be_lost():
    pool = sheets.Pool.__new__(sheets.Pool)
    pool.part = "test"
    (rule, limit), values = sheets.DRAWN_BY, (0.4, 0.6, 1.0, 2.0)
    photos = [{"kind": "head", rule: v * limit} for v in values]
    names = [pool.stratum(photo) for photo in [*photos, {"kind": "bird"}]]
    assert names == ["far below", "below", "above", "far above", "no head"]


def test_the_sheets_of_the_test_are_never_too_many():
    there = {kind: 500 for kind in sheets.OF_TEST} | {("flickr", "above"): 170}
    quotas = sheets.quotas_of_test(there)
    asked = 170 + sum(quotas.values())
    most = sheets.SHEETS * sheets.ROWS
    assert most - 3 <= asked + round(asked / 10) + 24 <= most
    few = {kind: 5 for kind in sheets.OF_TEST}
    assert sheets.quotas_of_test(few) == sheets.OF_TEST


def test_the_judges_are_checked():
    def row(name, first, second, **more):
        about = {"name": name, "control": "", "repeat": "0", "stratum": "", "extra": ""}
        return about | {"verdict_1": first, "verdict_2": second} | more

    labels = [
        row("a", "keep", "keep"),
        row("a+", "keep", "delete", repeat="1"),
        row("b", "delete", "unsure"),
        row("c", "delete", "keep", stratum="author", extra="delete"),
        row("d", "delete", "keep", control="strongly", extra="strongly"),
        row("e", "keep", "keep", control="untouched", extra="strongly"),
    ]
    first, second = (dict(rules.checks(labels, i)) for i in (1, 2))
    assert first["strongly blurred, deleted"] == "1 of 1"
    assert second["strongly blurred, deleted"] == "0 of 1"
    assert first["sharp, kept"] == second["sharp, kept"] == "1 of 1"
    assert first["the same when asked twice"] == "1 of 1"
    assert second["the same when asked twice"] == "0 of 1"
    assert second["kept of what the author deletes"] == "1 of 1"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
