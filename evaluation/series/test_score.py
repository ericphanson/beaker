# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "pillow", "polars", "pytest", "scipy"]
# ///
"""Made-up photos and answers with a known result: `uv run test_score.py`"""

import csv
import datetime as dt
import sys

import numpy as np
import pytest

import label
import score
from score import Rules, Share

START = dt.datetime(2026, 5, 1, 6)


def bird(blur, part="head", pixels=300, side=100.0, at=0.0, eye=None):
    sharpness = {
        "part": part,
        "blur": blur,
        "pixels": pixels,
        "resolved": pixels / (blur / 25 + 0.5),
    }
    sharpness["verdict"] = "sharp" if blur < 43 else "blurred"
    eyes = [sharpness | {"blur": eye, "part": "eye"}] if eye is not None else []
    whole = pixels / 0.6  # beaker measures the middle of a head
    head = {"bbox": {"x1": at, "y1": 0.0, "x2": at + whole, "y2": whole}}
    return {
        "bbox": {"x1": at, "y1": 0.0, "x2": at + side, "y2": side},
        "head": head if part == "head" else None,
        "sharpness": sharpness,
        "body_sharpness": sharpness | {"part": "bird"},
        "eye_sharpness": eyes,
        "eye3_sharpness": eyes,
    }


class Shots(score.Facts):
    """Facts of photos that exist nowhere."""

    def __init__(self, sets):
        self.photos, self.found, self.quality, self.looks = {}, {}, {}, {}
        for number, (source, who, shots) in enumerate(sets):
            for k, shot in enumerate(shots):
                name = f"{number}-{k}"
                self.photos[name] = {
                    "id": name,
                    "source": source,
                    "set": str(number),
                    "series": None,
                    "who": who,
                    "when": START + dt.timedelta(seconds=shot.get("at", k)),
                    "kept": shot.get("kept"),
                    "bytes": shot.get("bytes", 1),
                    "camera": "Canon EOS 20D",
                    "animals": shot.get("animals"),
                }
                self.found[name] = {
                    "width": shot.get("width", 1000),
                    "height": 800,
                    "focal_mm": shot.get("zoom"),
                    "birds": shot.get("birds", [bird(20)]),
                }
                self.quality[name] = {"quality": 50, "sharpness": {"blur": 50}}
                self.looks[name] = {"hash": shot.get("hash", 0), "light": 90}


class Named(score.Variant):
    def __init__(self, facts, text=""):
        self.name = text or "now"
        rules = Rules.of(text) or Rules()
        self.users, self.own = (
            score.computed(facts, rules, own) for own in (False, True)
        )


def question(facts, kind, stratum, shots, answers, weight=1.0, **more):
    row = {
        "name": "-".join(shots),
        "kind": kind,
        "stratum": stratum,
        "shots": list(shots),
    }
    row |= {
        "weight": weight,
        "who": facts.photos[shots[0]]["who"],
        "control": "",
        "repeat": "0",
        "truth": "",
    }
    for judge, said in zip(score.JUDGES, answers):
        row |= {f"{question}_{judge}": answer for question, answer in said.items()}
    return row | more


def series_of(places):
    by = {}
    for name, place in places.items():
        by.setdefault(place.series, []).append((place.rank, name))
    return sorted([name for _, name in sorted(one)] for one in by.values())


# The rules


def test_the_most_detail_across_the_head():
    """Of 400 pixels with edges 1.5 pixels wide, of 800 with edges 1.9 pixels wide, and a sharp bird"""
    far, close = bird(50, pixels=240), bird(60, pixels=480)
    for one, width in ((far, 1.5), (close, 1.9)):
        one["sharpness"]["resolved"] = one["sharpness"]["pixels"] / width
    assert score.detail_of(far, far["sharpness"]) == pytest.approx(400 / 1.5)
    assert score.detail_of(close, close["sharpness"]) == pytest.approx(800 / 1.9)
    shots = [{"birds": [b]} for b in (far, close, bird(5, "bird", side=900.0))]
    facts = Shots([("flickr", "a", shots)])
    assert series_of(Named(facts, "gap=5").users) == [["0-0", "0-1", "0-2"]]
    assert series_of(Named(facts, "detail=1").users) == [["0-1", "0-0", "0-2"]]


@pytest.mark.parametrize(
    "bird_is, head, times",
    [
        (500, (200, 100), 1),
        (500, (400, 100), 0.5),
        (900, (400, 800), 0.25),
        (30, (9, 9), 3),
    ],
)
def test_the_largest_head_fits_on_the_sheet(bird_is, head, times):
    assert label.enlargement(bird_is, np.array(head), 200, 200) == times


def test_pause_zoom_and_turned_camera_start_a_series():
    shots = [
        {"at": 0},
        {"at": 5},
        {"at": 10.1},
        {"at": 11, "zoom": 100},
        {"at": 12, "zoom": 109},
    ]
    shots += [{"at": 13, "zoom": 130}, {"at": 14, "zoom": 130, "width": 600}]
    facts = Shots([("flickr", "a", shots)])
    assert series_of(Named(facts).users) == [
        ["0-0", "0-1"],
        ["0-2", "0-3", "0-4"],
        ["0-5"],
        ["0-6"],
    ]
    assert len(series_of(Named(facts, "gap=-1").users)) == 7
    assert len(series_of(Named(facts, "gap=10,zoom=1").users)) == 2
    assert len(series_of(Named(facts, "gap=10,zoom=1,turned=0").users)) == 1


def test_a_pause_of_its_own_rhythm():
    facts = Shots([("flickr", "a", [{"at": t} for t in (0, 20, 40, 60, 119, 200)])])
    # The first pause has none before it and is judged by the gap of 5 s.
    assert [len(s) for s in series_of(Named(facts, "rhythm=3").users)] == [1, 4, 1]


def test_like_pictures():
    facts = Shots([("flickr", "a", [{"hash": 0}, {"hash": 0b111}, {"hash": 0b111}])])
    assert [len(s) for s in series_of(Named(facts, "alike=2").users)] == [1, 2]


def test_a_sharp_head_beats_a_soft_head_beats_a_sharp_back_beats_few_pixels():
    shots = [[], [bird(5, pixels=9)], [bird(10, "bird")], [bird(80)], [bird(20)]]
    facts = Shots([("flickr", "a", [{"birds": birds} for birds in shots])])
    assert series_of(Named(facts).users) == [["0-4", "0-3", "0-2", "0-1", "0-0"]]
    assert [Named(facts).users[f"0-{k}"].stars for k in range(5)] == [None, 1, 1, 1, 5]
    assert series_of(Named(facts, "head_first=0").users) == [
        ["0-2", "0-4", "0-3", "0-1", "0-0"]
    ]


def test_small_birds_and_eyes():
    small_and_sharp = [bird(60, eye=5), bird(10, side=40.0, at=200.0)]
    facts = Shots(
        [("flickr", "a", [{"birds": small_and_sharp}, {"birds": [bird(30, eye=9)]}])]
    )
    assert series_of(Named(facts).users) == [["0-1", "0-0"]]
    assert series_of(Named(facts, "area=0").users) == [["0-0", "0-1"]]
    assert series_of(Named(facts, "judged=eye").users) == [["0-0", "0-1"]]


# The metrics


def test_a_share_and_its_interval():
    wins, who = [1, 0, 0, 0] * 50, np.arange(200) // 2
    share = Share(wins, np.ones(200), who)
    assert share.value == 0.25 and share.people == 100
    # 100 pairs, of which half have one hit: the error of the mean is 0.25/√100.
    assert share.high - share.low == pytest.approx(2 * 1.96 * 0.025, rel=0.1)
    # The same people a hundred times over know no more.
    many = Share(np.repeat(wins, 100), np.ones(20000), np.repeat(who, 100))
    assert many.high - many.low == pytest.approx(share.high - share.low, rel=0.05)
    assert Share([0] * 30, [1] * 30, range(30)).high == pytest.approx(0.116, abs=0.001)
    assert np.isnan(Share([], [], []).value)


def test_a_paired_difference_is_sharper_than_two_shares():
    rng = np.random.default_rng(0)
    base = rng.random(400) < 0.5
    better = base | (rng.random(400) < 0.1)
    a, b = (Share(x, np.ones(400), range(400)) for x in (better, base))
    value, low, high = a.minus(b)
    assert value == pytest.approx(a.value - b.value) and 0 < low < high < a.high - b.low


def world():
    """100 people with a pair each that is joined, 6 of them wrongly, and one that is cut, 30 wrongly."""
    pairs = [("pairs", f"p{k}", [{"at": 0}, {"at": 3}]) for k in range(100)]
    apart = [("flickr", f"p{k}", [{"at": 0}, {"at": 9}]) for k in range(100)]
    facts = Shots(pairs + apart)
    labels = []
    for k in range(200):
        one = k >= 6 if k < 100 else k < 130
        said = {
            "bird": "yes",
            "one": "yes" if one else "no",
            "best": "a",
            "reject": "-",
        }
        stratum = "pairs" if k < 100 else "flickr 5 to 30 s"
        labels.append(
            question(facts, "two", stratum, (f"{k}-0", f"{k}-1"), [said, said])
        )
    return facts, labels


def test_wrongly_joined_and_cut():
    facts, labels = world()
    rows = score.pair_answers(labels, ("flickr", "pairs"))
    joined, cut = score.wrongly(rows, Named(facts))
    assert joined.value == pytest.approx(0.06) and cut.value == pytest.approx(30 / 124)
    joined, cut = score.wrongly(rows, Named(facts, "gap=10"))
    assert joined.value == pytest.approx(76 / 200) and cut.value == 0


def test_the_report_on_joins():
    facts, labels = world()
    report = score.Report()
    score.joins(report, "", labels, facts, [Named(facts), Named(facts, "gap=10")])
    found = {(r["what"], r["variant"], r["group"]): r for r in report.rows[1:]}
    assert found["wrongly joined", "now", "all"]["verdict"] == "undecided"
    # All 100 pairs of `flickr` have a pause of 9 s, which only the longer one joins.
    left = "photos left, one of each series"
    assert found[left, "now", "flickr"]["value"] == 1
    assert found[left, "gap=10", "flickr"]["value"] == 0.5


def test_reasons_to_cut():
    zoomed = [{"zoom": 100}, {"zoom": 150}], [{"zoom": 100}, {"zoom": 300}]
    turned = [{"width": 1000}, {"width": 600}]
    kinds = [(*zoomed, turned)[k % 3] for k in range(120)]
    facts = Shots([("framing", f"p{k}", shots) for k, shots in enumerate(kinds)])
    labels = [
        question(
            facts,
            "two",
            ("framing zoom", "framing zoom", "framing turned")[k % 3],
            (f"{k}-0", f"{k}-1"),
            [{"bird": "no", "one": "yes" if k % 3 == 0 else "no"}] * 2,
        )
        for k in range(120)
    ]
    report = score.Report()
    score.reasons(report, "", labels, facts, Named(facts))
    found = {r["what"]: r for r in report.rows[1:] if r["group"] == "all"}
    says = ": one does not do for both"
    assert found["zoom by more than 10%" + says]["value"] == 0.5
    assert found["zoom by more than 2 times" + says]["verdict"] == "passes"
    assert found["camera turned" + says]["people"] == 40
    assert found["zoom by 10% to 2 times, not turned"]["value"] == 0


def test_weights_and_halves():
    facts, labels = world()
    labels[0]["weight"] = 10.0  # of the wrong ones
    joined, _ = score.wrongly(score.pair_answers(labels, ("pairs",)), Named(facts))
    assert joined.value == pytest.approx(15 / 109)
    labels[0]["weight"], labels[0]["one_2"] = 1.0, "yes"
    labels[1]["one_2"] = "unsure"
    labels[99]["bird_1"] = "no"
    joined, _ = score.wrongly(score.pair_answers(labels, ("pairs",)), Named(facts))
    assert joined.value == pytest.approx((0.5 + 0.5 + 4) / (100 - 0.5 - 0.5))


def test_the_loosest_threshold():
    facts, labels = world()
    for k in range(200):
        facts.looks[f"{k}-1"]["hash"] = (
            2 ** (40 if labels[k]["one_1"] == "no" else 8) - 1
        )
    rows = score.pair_answers(labels, ("flickr", "pairs"))
    assert score.loosest(rows, facts, "gap=1000000,alike=T", 0.06) == 36


@pytest.mark.parametrize("sharpest, chance", [(1, 1.0), (0, 0.0)])
def test_the_kept_shot(sharpest, chance):
    shots = [
        {"birds": [bird(10 if k == sharpest else 50)], "kept": k == 1} for k in range(2)
    ]
    facts = Shots([("commons", f"p{k}", shots) for k in range(40)])
    said = {"bird": "yes", "one": "yes"}
    labels = [
        question(facts, "two", "commons two", (f"{k}-0", f"{k}-1"), [said, said])
        for k in range(40)
    ]
    report = score.Report()
    score.question_2(report, labels, facts, [Named(facts)])
    found = {
        (r["what"], r["variant"]): r for r in report.rows if r.get("group") == "all"
    }
    assert found["chance", "now"]["value"] == chance
    assert found["chance", "now"]["verdict"] == ("passes" if chance else "fails")
    assert found["chance", "first shot"]["value"] == 0
    assert found["chance", "largest file"]["value"] == 0.5
    assert found["first", "a random shot"]["value"] == 0.5
    assert found["first", "middle shot"]["value"] == 0


def test_the_kept_shot_of_whole_bursts():
    """Without labels: the photographer's own choice counts, and the series are drawn, as all are by one person."""
    shots = [{"birds": [bird(b)], "kept": b == 10} for b in (50, 10, 50, 50)]
    facts = Shots([("archive", "one", shots)] * 40)
    for name, photo in facts.photos.items():
        photo["series"] = name.split("-")[0]
    said = {"bird": "yes", "groups": "abcd", "best": "b", "reject": "a"}
    labels = [
        question(facts, "more", "archive", [f"{k}-{i}" for i in range(4)], [said] * 2)
        for k in range(15)
    ]
    report, variants = score.Report(), [Named(facts), Named(facts, "area=0")]
    score.question_2(report, labels, facts, variants)
    score.question_3(report, labels, facts, variants)
    found = {
        (r["what"], r["variant"]): r for r in report.rows if r.get("group") == "all"
    }
    assert found["chance", "now"]["verdict"] == "passes"
    assert found["chance", "now"]["people"] == 40
    assert found["chance", "largest file"]["value"] == 0.5
    assert found["first", "a random shot"]["value"] == 0.25
    assert found["first", "now"]["value"] == 1
    assert found["a reject is kept", "first shot"]["value"] == 1
    assert found["a reject is kept", "now"]["people"] == 15


def test_only_shots_of_one_series_count():
    shots = [
        {"kept": k in (0, 3), "birds": [bird(10 * k + 10)], "at": k} for k in range(4)
    ]
    shots[3]["zoom"], shots[2]["zoom"] = 300, 100
    facts = Shots([("commons", "p", shots)])
    said = [{"bird": "yes", "groups": "ab cd"}, {"bird": "yes", "groups": "abcd"}]
    labels = [
        question(facts, "more", "commons", [f"0-{k}" for k in range(4)], said, 3.0)
    ]
    rows = score.marked_series("commons", labels, facts)
    assert [(names, weight) for (names,), weight, _ in rows] == [
        (["0-0", "0-1"], 1.5),
        (["0-2", "0-3"], 1.5),
        (["0-0", "0-1", "0-2", "0-3"], 1.5),
    ]
    now, no_zoom = Named(facts), Named(facts, "zoom=1")

    def chance(variant):
        order = score.by_rank(variant.own)
        return score.kept_share(
            rows, variant.own, facts, lambda k, o: score.above(order, k, o)
        )

    # The zoom parts the last shot, so only the first is compared, with one and with two others.
    assert chance(now).value == 1 and chance(now).rows == 2
    # Without that rule: 1, 0, and 2 of 4 pairs.
    assert chance(no_zoom).value == pytest.approx((1 + 0 + 0.5) / 3)


def rejecting(facts, count, no, best):
    said = {"bird": "yes", "groups": "abc", "best": best, "reject": no}
    return [
        question(facts, "more", "flickr", [f"{k}-{i}" for i in range(3)], [said, said])
        for k in range(count)
    ]


def test_rejects_and_regrets():
    shots = [{"birds": [bird(b)]} for b in (50, 10, 50)]
    facts = Shots([("flickr", f"p{k}", shots) for k in range(50)])
    # Beaker keeps b.
    labels = rejecting(facts, 10, "b", "c") + rejecting(facts, 50, "a", "b")[10:]
    report, variants = score.Report(), [Named(facts)]
    score.question_2(report, labels, facts, variants)
    score.question_3(report, labels, facts, variants)
    found = {
        (r["what"], r["variant"]): r for r in report.rows if r.get("group") == "all"
    }
    assert found["a reject is kept", "now"]["value"] == 0.2
    assert found["a reject is kept", "now"]["verdict"] == "passes"
    assert found["a reject is kept", "first shot"]["value"] == 0.8
    assert found["a reject is kept", "a random shot"]["value"] == pytest.approx(1 / 3)
    assert (
        found["both keep a one-star shot and reject the kept one", "now"]["value"]
        == 0.2
    )
    assert (
        found["both keep a one-star shot and reject the kept one", "now"]["verdict"]
        == "undecided"
    )


def test_what_a_judge_would_keep():
    facts = Shots([("flickr", f"p{k}", [{}, {}, {}]) for k in range(4)])
    rows = [row[:3] for row in score.judged_series(rejecting(facts, 4, "-", "ab"))]
    places = Named(facts).users
    share = score.best_share(rows, places, lambda names, best: len(best) / len(names))
    assert share.value == pytest.approx(2 / 3) and share.rows == 8


def test_rules_count_from_others():
    facts = Shots([("flickr", "a", [{"zoom": 100, "at": 0}, {"zoom": 150, "at": 7}])])
    assert Rules.of("zoom=0.5,gap=7") == Rules(zoom=0.5, gap=7)
    assert Rules.of("now") is None

    def places(text, base):
        variant = object.__new__(score.Variant)
        score.Variant.__init__(variant, text, None, "dev", facts, base)
        return series_of(variant.users)

    assert places("gap=10", "") == [["0-0"], ["0-1"]]
    assert places("gap=10", "zoom=0.5") == [["0-0", "0-1"]]


def test_kappa():
    assert score.kappa([("a", "a"), ("b", "b")]) == 1
    assert score.kappa([(x, y) for x in "ab" for y in "ab"]) == 0
    # 20 yes-yes, 5 and 10 apart, 15 no-no: Cohen's 0.4
    pairs = [("y", "y")] * 20 + [("y", "n")] * 5 + [("n", "y")] * 10 + [("n", "n")] * 15
    assert score.kappa(pairs) == pytest.approx(0.4)


def test_agreement_leaves_out_the_controls(capsys):
    facts, _ = world()
    said = [{"bird": "yes", "one": one} for one in ("yes", "no")]
    asked = [
        question(facts, "two", "pairs", (f"{k}-0", f"{k}-1"), said) for k in range(4)
    ]
    known = [
        question(facts, "two", "control", shots, [said[1]] * 2, control="two people")
        for shots in [("10-0", "11-0"), ("12-0", "13-0")]
    ]
    score.agreement(asked + known)
    told = capsys.readouterr().out
    assert "| 1 and 2 | one | 0.00 | 0.00 | 4 |" in told
    assert "| 1 | two people | 2 | 2 |" in told


def test_controls():
    def row(control, truth, **said):
        return {"control": control, "truth": truth} | {
            f"{k}_1": v for k, v in said.items()
        }

    assert score.is_right(row("the same twice", "", one="yes"), "1")
    assert score.is_right(row("blurred, of two", "b", best="a", reject="b"), "1")
    assert not score.is_right(row("blurred, of two", "b", best="ab", reject="b"), "1")
    assert score.is_right(row("a stranger", "c", groups="ab c"), "1")
    assert not score.is_right(row("a stranger", "c", groups="a bc"), "1")


def test_a_sealed_part_stays_shut(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["score.py", "report", str(tmp_path), "--part", "test-1"]
    )
    with pytest.raises(SystemExit, match="sealed"):
        score.main()


def test_an_opening_is_noted_once_and_in_the_table(tmp_path, monkeypatch):
    monkeypatch.setattr(score, "HERE", tmp_path)
    monkeypatch.setattr(score, "commit", lambda folder: "abc")
    opened = tmp_path / "OPENED.md"
    opened.write_text("Title\n\n| Date | Part |\n|---|---|\n\nMore.\n")
    options = type("Options", (), dict(dir=tmp_path, variants=["now", "gap=1"]))
    for _ in range(2):
        score.note_opening("test-2", options)
    lines = opened.read_text().split("\n")
    assert len(lines) == 8 and "| test-2 | ? | abc | now, gap=1 |" in lines[4]
    assert lines[5:] == ["", "More.", ""]


@pytest.mark.parametrize(
    "camera, kind",
    [
        ("Canon EOS 20D", "changeable lens"),
        ("Canon EOS DIGITAL REBEL XT", "changeable lens"),
        ("NIKON D7000", "changeable lens"),
        ("PENTAX K-5", "changeable lens"),
        ("DSC-H50", "compact"),
        ("NIKON COOLPIX P900", "compact"),
        ("Canon PowerShot SX50 HS", "compact"),
        ("iPhone 4S", "phone"),
        ("NIKON E5400", "compact"),
        (None, "unknown"),
    ],
)
def test_cameras(camera, kind):
    assert score.camera({"camera": camera}) == kind


# The sheets


def test_letters_of_a_sheet_become_letters_by_time():
    row = {"kind": "more", "order": "2 0 1", "shots": "x y z"}
    assert label.understood(row, "groups", "ab c") == "ac b"
    assert label.understood(row, "best", "b") == "a"
    assert label.understood(row, "reject", "-") == "-"
    assert label.understood(row, "groups", "ab") is None
    assert label.understood(row, "best", "d") is None
    assert label.understood(row, "best", "") is None
    assert label.understood(row, "bird", "maybe") is None


def test_every_question_is_on_one_sheet():
    items = [
        {"name": f"{k}", "kind": kind, "at": k * 0.37 % 1, "shots": "x" * shots}
        for k, (kind, shots) in enumerate(
            [("two", 2)] * 50 + [("more", 4)] * 9 + [("more", 9)] * 5
        )
    ]
    sheets = label.arranged(items)
    assert sorted(i["name"] for s in sheets for i in s) == sorted(
        i["name"] for i in items
    )
    for sheet in sheets:
        assert len({i["kind"] for i in sheet}) == 1
        assert sum(map(label.rows_of, sheet)) <= label.ROWS[sheet[0]["kind"]]


def test_judges_answers_are_read(tmp_path, monkeypatch):
    options = type(
        "Options",
        (),
        dict(
            dir=tmp_path,
            part="dev",
            name="dev",
            out=tmp_path,
            person=None,
            incomplete=False,
        ),
    )
    key = tmp_path / "labels/keys/dev.csv"
    key.parent.mkdir(parents=True)
    row = dict(
        name="n",
        kind="two",
        sheet="two-001",
        item=1,
        repeat=0,
        control="",
        truth="",
        stratum="pairs",
    )
    row |= dict(weight=2, who="w", shots="x y", order="1 0")
    with open(key, "w", newline="") as lines:
        table = csv.DictWriter(lines, label.KEY)
        table.writeheader()
        table.writerow(row)
    options.judges = [tmp_path / "1", tmp_path / "2"]
    for judge in options.judges:
        judge.mkdir()
        (judge / "two.csv").write_text(
            "sheet,item,bird,groups,best,reject\nmore-001,1,no,ab c,a,-\n"
            "sheet,item,bird,one,best,reject\ntwo-001.png, 1, Yes,no,a,b\n"
        )
    label.read(options)
    (got,) = score.read_labels("dev", tmp_path)
    assert (got["bird_1"], got["one_2"], got["best_1"], got["reject_2"]) == (
        "yes",
        "no",
        "b",
        "a",
    )
    assert got["shots"] == ["x", "y"] and got["weight"] == 2


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
