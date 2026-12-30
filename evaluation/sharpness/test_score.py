# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "opencv-python-headless", "polars", "pytest", "scipy"]
# ///
"""Made-up answers with a known result: `uv run test_score.py`"""

import csv
import json
import sys

import cv2
import numpy as np
import polars as pl
import pytest

import answers
import label
import score
import second
import words
from answers import regions


def test_auc_counts_pairs():
    high, low = np.array([3.0, 2.0, 2.0]), np.array([1.0, 2.0])
    pairs = [(h > x) + 0.5 * (h == x) for h in high for x in low]
    assert score.auc(high, low) == pytest.approx(np.mean(pairs))


def test_kappa_is_1_for_the_same_and_0_for_chance():
    a = np.array([0.0, 1.0, 2.0, 0.0])
    assert score.kappa(a, a) == 1
    left, right = np.meshgrid([0.0, 1.0, 2.0], [0.0, 1.0, 2.0])
    assert score.kappa(left.ravel(), right.ravel()) == pytest.approx(0)


def test_whole_groups_are_drawn():
    # Ten groups of a hundred equal rows know as much as ten rows.
    group = np.repeat(np.arange(10), 100)
    table = {"group": group.astype(str), "x": group % 2 == 0}
    low, high = score.middle_95(score.resample(table, {"x": score.Share("x")})["x"])
    assert low <= 0.2 and high >= 0.8


def test_the_interval_of_none_is_not_empty():
    # As PLAN.md says: with 120 crops, one error clears the limit of 5%, two do not.
    assert score.exact_95(0, 120)[1] < score.exact_95(1 / 120, 120)[1] < 0.05
    assert score.exact_95(2 / 120, 120)[1] > 0.05


def test_outcomes():
    assert score.outcome(0.9, 0.86, 0.95, ("least", 0.85)) == "passes"
    assert score.outcome(0.9, 0.80, 0.95, ("least", 0.85)) == "not shown"
    assert score.outcome(0.8, 0.70, 0.90, ("least", 0.85)) == "fails"
    assert score.outcome(0.8, 0.70, 0.90, ("least", 0.85), whole=False) == "not shown"
    assert score.outcome(0.02, 0.0, 0.04, ("most", 0.05)) == "passes"
    assert score.outcome(0.08, 0.06, 0.1, ("most", 0.05), whole=False) == "fails"


def texture(seed=0, size=256):
    noise = np.random.default_rng(seed).normal(0, 1, (size, size)).astype(np.float32)
    drawn = sum(k * cv2.GaussianBlur(noise, (0, 0), k) * k for k in (1, 2, 4, 8))
    return 128 + 40 * (drawn - drawn.mean()) / drawn.std()


@pytest.mark.parametrize("sigma", [0, 1, 2, 4])
def test_the_blur_between_two_photos_is_found(sigma):
    sharp = texture()
    other = cv2.GaussianBlur(sharp, (0, 0), sigma) if sigma else sharp
    other = np.roll(other, (2, -3), (0, 1)) * 0.8 + 10
    found, explained = answers.blur_between(sharp, other)
    assert found == pytest.approx(sigma, abs=0.25)
    assert sigma == 0 or explained > 0.9


def test_a_change_of_the_measure_is_undone():
    change = answers.parse("box=inner60,NOISY=0.06,SHARP=0.1/1.3")
    with answers.changed(change):
        assert (regions.NOISY, regions.SHARP) == (0.06, (0.1, 1.3))
    assert (regions.NOISY, regions.SHARP) == (0.03, (0, 1.2))
    assert answers.parse("now") is None
    for wrong in ("NOISE=1", "box=tail", "SHARP=1"):
        with pytest.raises(SystemExit):
            answers.parse(wrong)


def test_boxes():
    bird = {
        "bbox": {"x1": 0, "y1": 0, "x2": 200, "y2": 100},
        "head": {"bbox": {"x1": 100, "y1": 0, "x2": 200, "y2": 100}},
        "eyes": [{"bbox": {"x1": 140, "y1": 40, "x2": 160, "y2": 60}, "confidence": 1}],
    }
    assert answers.region(bird, "inner60")[1].tolist() == [120, 20, 180, 80]
    assert answers.region(bird, "eye3")[1].tolist() == [120, 20, 180, 80]
    assert answers.region(bird, "eye")[1].tolist() == [140, 40, 160, 60]
    assert answers.region(bird, "eye")[2].tolist() == [100, 0, 200, 100]
    assert answers.region({"bbox": bird["bbox"]}, "eye")[0] == "bird"
    assert answers.pixels_of(np.array([1.5, -3, 9.2, 70]), 100, 50) == (1, 0, 9, 50)


# A made-up part, from the program's files to the report -----------------------------------------------

PEOPLE = ["sharp"] * 40 + ["soft"] * 20 + ["blurred"] * 40


@pytest.fixture
def world(tmp_path, monkeypatch):
    """100 single photos and 40 pairs. Beaker calls 4 sharp crops blurred and 1 blurred crop sharp, and
    orders 10 of 40 pairs wrongly."""
    folder, runs = tmp_path / "photos", tmp_path / "photos/runs/now/dev"
    runs.mkdir(parents=True)
    names = [f"dev/inat/{i}.jpg" for i in range(180)]
    whole = [f"dev/vizwiz/{i}.jpg" for i in range(40)]
    box = {"x1": 10.0, "y1": 10.0, "x2": 110.0, "y2": 110.0}
    files, birds, crops, simple, quality = [], [], [], [], []
    blur = {"sharp": 30.0, "soft": 50.0, "blurred": 80.0}
    width = {"sharp": 1.0, "soft": 1.25, "blurred": 2.5}
    for i, name in enumerate(names):
        single = i < 100
        said = (
            PEOPLE[i]
            if single
            else ("sharp" if (i % 2 == 0) != (i >= 160) else "blurred")
        )
        verdict = said
        if single and i < 4:
            verdict = "blurred"
        if i == 99:
            verdict = "sharp"
        files.append(
            {
                "source": "inat",
                "truth": ("not said" if said == "sharp" else "blurry")
                if single
                else None,
                "pair": None if single else f"pair-{i // 2}",
                "group": f"g{i // 2}",
                "path": name,
            }
        )
        sharpness = {
            "part": "head",
            "verdict": verdict,
            "blur": blur[verdict] + i / 1000,
            "resolved": 100 / width[verdict],
            "pixels": 100,
        }
        bird = {
            "bbox": box,
            "head": {"bbox": box},
            "confidence": 1.0,
            "sharpness": sharpness,
        }
        birds.append({"photo": name, "width": 200, "height": 200, "birds": [bird]})
        for kind in ("head", "bird"):
            crops.append(
                {"photo": f"{name}#{kind}", "quality": 50, "sharpness": sharpness}
            )
        simple.append(
            {"photo": name, "part": {"laplacian": i % 7, "plain ratio": i % 5}}
        )
    for i, name in enumerate(whole):
        files.append(
            {
                "source": "vizwiz",
                "group": f"w{i}",
                "path": name,
                "score": 5.0 if i % 2 else 0.0,
            }
        )
        quality.append(
            {"photo": name, "quality": 40 + i % 3, "sharpness": {"blur": 60.0 + i % 2}}
        )
        simple.append({"photo": name, "whole": {"laplacian": i % 3 + 1}})
    for file in files:
        path = folder / file["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    schema = pl.read_parquet_schema(answers.HERE / "files.parquet")
    table = pl.DataFrame([f | {"split": "dev"} for f in files], schema=schema)
    table.write_parquet(tmp_path / "files.parquet")
    for name, rows in {
        "detect": birds,
        "crops": crops,
        "simple": simple,
        "whole": quality,
    }.items():
        (runs / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (folder / "runs/truth").mkdir()
    (folder / "runs/truth/dev.jsonl").touch()

    key, answered = [], []
    for i in range(140):
        single = i < 100
        photo = names[i] if single else names[100 + 2 * (i - 100)]
        other = "" if single else names[101 + 2 * (i - 100)]
        row = {"name": f"{i:03}", "kind": "one" if single else "two", "sheet": f"s{i}"}
        row |= {
            "item": 1,
            "repeat": 0,
            "swapped": i % 2 == 1,
            "photo": photo,
            "other": other,
        }
        row |= {"control": "", "truth": "", "extra": ""}
        row |= {"box": "10 10 110 110", "other_box": "" if single else "10 10 110 110"}
        if single:
            said = {"shows": "head", "sharpness": PEOPLE[i], "cause": "none"}
            said |= {"grain": "none", "plumage": "plain", "elsewhere": "no"}
        else:  # the first is the sharper one, and shown as B when swapped
            said = {"sharper": "b" if i % 2 else "a", "keep": "same"}
        key.append(row)
        answered.append({"sheet": row["sheet"], "item": 1} | said)
    keys = folder / "labels/keys"
    keys.mkdir(parents=True)
    write(keys / "dev.csv", key)
    for judge in ("one", "two"):
        (tmp_path / judge).mkdir()
        write(tmp_path / judge / "singles.csv", [a for a in answered if "shows" in a])
        write(tmp_path / judge / "pairs.csv", [a for a in answered if "keep" in a])
    for module in (answers, label, score, second):
        monkeypatch.setattr(module, "HERE", tmp_path)
    monkeypatch.setattr(score, "FITTED", tmp_path / "fitted.json")
    monkeypatch.setattr(score, "TIMES", 200)
    monkeypatch.setattr(score.read_labels, "__defaults__", (tmp_path,))
    return tmp_path


def test_rows_can_stand_for_others():
    table = {"x": np.array([True, False, True]), "weight": np.array([1.0, 1.0, 2.0])}
    share = score.Weighted("x")
    assert (share(table), share.as_many(table)) == (0.75, 16 / 6)
    table["some"] = np.array([True, True, False])
    share = score.Weighted("x", "some")
    assert (share(table), share.as_many(table)) == (0.5, 2)
    a, b = np.array([0.0, 1.0, 2.0]), np.array([0.0, 2.0, 2.0])
    twice = score.kappa(np.repeat(a, [1, 1, 2]), np.repeat(b, [1, 1, 2]))
    assert score.kappa(a, b, table["weight"]) == pytest.approx(twice)


def enlarged(folder, wanted, side, width=None):
    """Gives some photos of the made-up part a larger head, and edges of another width"""
    path = folder / "runs/now/dev/detect.jsonl"
    rows = answers.read_lines(path)
    for i in wanted:
        (bird,) = rows[i]["birds"]
        bird["head"] = {"bbox": {"x1": 0, "y1": 0, "x2": side, "y2": side}}
        if width:
            bird["sharpness"] |= {"resolved": 100 / width, "verdict": "soft"}
    write_lines(path, rows)


def test_the_second_round_finds_what_is_known(world, monkeypatch):
    folder, judges = world / "photos", (world / "one", world / "two")
    monkeypatch.setattr(second, "PROGRAM", "now")
    # Ten of the forty sharp heads are large, with edges of 1.5 px: soft now, and sharp by their size.
    enlarged(folder, range(10, 20), 1600, 1.5)
    enlarged(folder, range(60, 70), 250)  # large and blurred by any rule
    # Where the blurrier shot is the one that the judges prefer, its head is larger.
    enlarged(folder, range(160, 180, 2), 1000)
    run(label, monkeypatch, "read", folder, *judges, "--part", "dev")
    labels = score.read_labels("dev", world)
    heads, pairs = (
        second.heads_table(folder, labels),
        second.pairs_table(folder, labels),
    )
    report = score.Report()
    second.question_1(report, heads, "test")
    second.question_2(report, heads, "test")
    second.question_3(report, pairs, "test")
    second.question_4(report, pairs, "test")

    def value(what, variant=second.NOW, subgroup="all"):
        names = "what", "variant", "subgroup"
        wanted = what, variant, subgroup
        rows = [r for r in report.rows if tuple(r.get(n) for n in names) == wanted]
        return rows[0]["value"], rows[0].get("outcome")

    wrong = [what for what, *_ in second.ERRORS]
    assert value(wrong[0]) == (14 / 40, "fails")
    assert value(wrong[1]) == (0.1, "fails")
    assert value(wrong[2]) == (0.025, "not shown")
    assert value("called soft, and soft to both")[0] == 20 / 30
    assert value("sharp to both: no word")[0] == 0
    assert value(wrong[0], second.SIZED)[0] == 4 / 40
    assert value(second.NEARER, second.GAIN) == (1, "passes")
    met = second.decision_2(report, "test")
    assert all(met[second.LARGE_HEADS].values())
    # No small head gets another word, so nothing is shown there.
    assert list(met[second.SMALL_HEADS].values()) == [False, True]

    assert value("sharper: all pairs") == (0.75, "fails")
    assert value("sharper: pairs with two heads", second.DETAIL)[0] == 1
    different = "heads of different size"
    assert value("sharper: pairs with two heads", second.NOW, different)[0] == 0
    assert value("sharper: right", second.NOW, "blur: 20 and up")[0] == 0.75
    # Both judges said "same" when asked which to keep.
    assert "not shown" in second.decision_3(report, "test")


def test_the_order_is_that_of_the_program(world, monkeypatch):
    folder, judges = world / "photos", (world / "one", world / "two")
    monkeypatch.setattr(second, "PROGRAM", "now")
    run(label, monkeypatch, "read", folder, *judges, "--part", "dev")
    labels = score.read_labels("dev", world)
    for first in (1, 2):  # the rank that cull gives the sharper photo of pair 100
        ranks = {
            f"dev/inat/{100 + i}.jpg": {"rank": r}
            for i, r in enumerate((first, 3 - first))
        }
        write_lines(folder / "runs/now/dev/cull.jsonl", [{"photos": ranks}])
        if first == 1:
            assert len(second.pairs_table(folder, labels)["group"]) == 40
        else:
            with pytest.raises(SystemExit, match="another photo"):
                second.pairs_table(folder, labels)


def test_the_exponent_is_found():
    rng = np.random.default_rng(0)
    width, size = rng.uniform(0.8, 3, 800), rng.uniform(50, 800, 800)
    seen = width * (200 / size) ** 0.4 * rng.lognormal(0, 0.1, 800)
    said = second.word(seen)
    table = {"width": width, "size": size, "said_1": said, "said_2": said}
    assert second.exponent(table) == pytest.approx(0.4, abs=0.05)


def test_the_size_counts_as_in_the_program():
    # The test in sharpness.rs has the same numbers.
    assert [regions.in_head(1.5, size) for size in (0, 50, 200, 3200)] == [1.5] * 3 + [
        0.75
    ]
    width, size = np.meshgrid([1.0, 1.3, 1.5, 2.0, 2.5], [40.0, 199.0, 250.0, 700.0])
    ours = second.word(second.by_size(width, np.maximum(size, second.USUAL)))
    for w, s, expected in zip(width.flat, size.flat, ours.flat):
        assert (
            regions.verdict(regions.in_head(w, s), 99)
            == regions.VERDICTS[int(expected)]
        )


def test_a_sample_stands_for_all(monkeypatch):
    monkeypatch.setattr(second, "SHEETS", 3)  # room for 18 pictures

    def items(name, count):
        return [
            {"kind": "one", "photo": f"{name}{i}", "width": 1} for i in range(count)
        ]

    strata = {"all": items("a", 5), "some": items("b", 4), "rest": items("c", 40)}
    least = {"some": 2, "rest": 4}
    taken = second.filled(strata, items("control", 2), least)
    count = {n: sum(i["stratum"] == n for i in taken) for n in strata}
    # 14 to 15 pictures, two controls, and one or two for the second time
    assert count["all"] == 5 and count["some"] == 4 and 4 < count["rest"] < 7
    weight = {n: sum(i["weight"] for i in taken if i["stratum"] == n) for n in strata}
    assert weight == pytest.approx({"all": 5, "some": 4, "rest": 40})


def test_the_time_is_put_into_a_photo():
    black = np.zeros((8, 8, 3), np.uint8)
    for photo in (answers.as_jpeg(black, 90), answers.png(black)):
        timed = answers.with_time(photo)
        assert answers.TIME in timed
        pixels = cv2.imdecode(np.frombuffer(timed, np.uint8), cv2.IMREAD_COLOR)
        assert pixels.shape == (8, 8, 3)


def write_lines(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def write(path, rows):
    names = list({name: None for row in rows for name in row})
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, names, restval="")
        out.writeheader()
        out.writerows(rows)


def run(module, monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", ["x", *map(str, arguments)])
    module.main()


def test_from_the_judges_to_the_report(world, monkeypatch, capsys):
    folder = world / "photos"
    (world / "labels").mkdir()
    said = [(i, "soft") for i in range(10)] + [(i, "blurred") for i in range(60, 80)]
    person = [{"sheet": f"s{i}", "item": 1, "sharpness": word} for i, word in said]
    write(world / "labels/dev-person.csv", person)
    run(
        label,
        monkeypatch,
        "read",
        folder,
        world / "one",
        world / "two",
        "--part",
        "dev",
    )
    run(score, monkeypatch, "fit", folder, "--part", "dev")
    run(score, monkeypatch, "report", folder, "--part", "dev")
    with (world / "results/dev.csv").open() as f:
        rows = list(csv.DictReader(f))

    def value(question, what, subgroup="all", variant="now"):
        found = [
            r
            for r in rows
            if (r["question"], r["what"], r["subgroup"], r["variant"])
            == (question, what, subgroup, variant)
        ]
        assert len(found) == 1, (question, what, found)
        return float(found[0]["value"]), found[0]["outcome"]

    assert value("1", "bird pairs in the right order") == (0.75, "fails")
    assert value("1", "bird pairs in the right order", "two heads")[0] == 0.75
    assert value("2", "sharp to people, blurred to beaker") == (0.1, "fails")
    assert value("2", "sharp to people, not sharp to beaker") == (0.1, "not shown")
    assert value("2", "blurred to people, sharp to beaker") == (0.025, "not shown")
    # 1 − mean distance over the distance by chance, counted by hand
    verdicts = np.array([2] * 4 + [0] * 36 + [1] * 20 + [2] * 39 + [0], float)
    people = np.array([0] * 40 + [1] * 20 + [2] * 40, float)
    away = 10 / 100
    chance = np.mean([abs(a - b) for a in verdicts for b in people])
    kappa = value("2", "kappa with the labellers")[0]
    assert kappa == pytest.approx(1 - away / chance, abs=1e-4)
    # 39 blurred crops score above all sharp ones, and the last above those called sharp.
    auc = (39 * 40 + 36) / (40 * 40)
    assert value("3", "AUC on labelled crops")[0] == pytest.approx(auc, abs=1e-4)
    assert value("6", "AUC, 4 or 5 votes against 0 or 1", "vizwiz")[0] == 1
    # The person calls 10 crops soft that the judges call sharp, and agrees on 20 blurred ones.
    chance = 20 * 20 / 30**2
    what = "the person and a judge, beyond chance"
    kappa = value("labels", what, variant="sharpness, judge 1")[0]
    assert kappa == pytest.approx((20 / 30 - chance) / (1 - chance), abs=1e-4)
    assert value("2, by the person", "blurred to people, sharp to beaker")[0] == 0
    capsys.readouterr()


def test_the_order_and_the_ties_of_cull():
    def place(width, part="head", pixels=99):
        row = {"part": part, "pixels": pixels, "resolved": pixels / width}
        return score.place_in_cull(row)

    # The test in series.rs has the same order.
    order = [place(1.0), place(1.5, pixels=20), place(3.0)]
    order += [place(0.8, "bird", 9), place(1.0, "bird"), score.place_in_cull(None)]
    assert order == sorted(set(order))

    def kept(first, second):
        return score.kept_alone([first, second], 5)

    assert kept(place(1.0), place(1.1)) == 0
    assert (kept(place(1.0), place(1.3)), kept(place(1.3), place(1.1))) == (1, -1)
    assert kept(place(1.0, "bird"), place(1.0, "bird")) == 0
    assert kept(place(1.0, "bird"), place(2.0)) == -1
    assert (score.tie_of("now"), score.tie_of("box=eye,TIE=9")) == (0, 9)


def test_a_sealed_part_stays_shut(world, monkeypatch):
    with pytest.raises(SystemExit, match="sealed"):
        run(score, monkeypatch, "report", world / "photos", "--part", "test1")
    (world / "OPENED.md").write_text("| 2026-12-26 | test2 | 1 | abc | passes |\n")
    with pytest.raises(SystemExit, match="test3 is sealed"):
        run(score, monkeypatch, "check", world / "photos", "--part", "test3")


def test_what_opened_md_says():
    row = {"question": "1", "what": "pairs", "subgroup": "all", "variant": "now"}
    row |= {
        "value": 0.8,
        "low": 0.7,
        "high": 0.9,
        "limit": "≥ 0.85",
        "outcome": "fails",
    }
    good = row | {"what": "squares", "outcome": "passes"}
    assert score.summary([good, row]).startswith(
        "fails: pairs 0.800 (0.700 to 0.900, limit"
    )


def test_sheets_do_not_overlap():
    items = [
        {"kind": kind, "width": width, "at": i, "name": str(i)}
        for kind, count in (("one", 23), ("two", 11))
        for i, width in zip(range(count), [1, 2, 1, 1, 2] * 5)
    ]
    sheets = label.arrange(items)
    label.arrange(items[::2])  # must not change the first arrangement
    assert sum(map(len, sheets)) == 34
    for sheet in sheets:
        cells = [(i["row"], i["column"] + k) for i in sheet for k in range(i["width"])]
        assert len(cells) == len(set(cells)) and all(column < 3 for _, column in cells)
        assert len({i["kind"] for i in sheet}) == 1


def test_a_large_picture_has_two_views():
    small, large = np.zeros((100, 80, 3), np.uint8), np.zeros((900, 700, 3), np.uint8)
    [[(scale, pixels)]] = label.views([(small, (40, 50))])
    assert (scale, pixels.shape) == ("x3", (300, 240, 3))
    [[whole, part]] = label.views([(large, (0, 0))])
    assert whole[1].shape == (300, 233, 3) and part[1].shape == (384, 384, 3)


def heads(detail, first, second):
    first, second = np.array(first, float), np.array(second, float)
    return {
        "detail": np.array(detail, float),
        "first": first,
        "second": second,
        "agreed": first == second,
        "weight": np.ones(len(first)),
        "group": np.arange(len(first)).astype(str),
    }


def test_a_word_is_said_from_its_limit_on():
    table = heads([30, 20, 19.9, 3.1, 3, 0], *[[0] * 6] * 2)
    assert list(words.words(table)) == [0, 0, 1, 1, 2, 2]
    assert list(words.words(table, sharp=25, blurred=2)) == [0, 1, 1, 1, 1, 2]


def test_a_word_is_right_if_both_judges_use_it():
    table = heads([25, 25, 25, 25, 2], [0, 0, 1, 2, 2], [0, 1, 1, 2, 2])
    table["new"] = words.words(table)
    told = words.right(table, "new", 0)
    asked = score.pick(told, told["said"] & told["agreed"])
    assert score.Weighted("right")(asked) == pytest.approx(1 / 3)
    assert score.Weighted("opposite")(asked) == pytest.approx(1 / 3)
    assert score.Weighted("either")(score.pick(told, told["said"])) == 0.5


def test_the_limit_is_the_first_beyond_which_a_word_is_right_often_enough():
    # Heads are sharp to the judges from a detail of about 15 on.
    rng = np.random.default_rng(1)
    detail = rng.uniform(2, 30, 4000)
    sharp = rng.random(4000) < 1 / (1 + (15 / detail) ** 9)
    table = heads(detail, np.where(sharp, 0, 1), np.where(sharp, 0, 1))
    limit = words.loosest(table, 0)
    beyond = table["detail"] >= limit
    assert sharp[beyond].mean() == pytest.approx(0.95, abs=0.015)
    assert words.expected(table, 0, limit - 1) < words.RIGHT


def test_the_plan_decides_by_the_share_and_its_interval():
    def of(n_right, n_wrong):
        table = heads([25] * (n_right + n_wrong), *[[0] * n_right + [1] * n_wrong] * 2)
        table["new"] = words.words(table)
        report = words.Report()
        words.shares(report, "both", table, ["new"])
        return words.outcome(report, "sharp")

    assert of(99, 1) == "passes"
    assert of(18, 0) == "undecided"
    assert of(93, 7) == "undecided"
    assert of(88, 12) == "fails"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", *sys.argv[1:]]))
