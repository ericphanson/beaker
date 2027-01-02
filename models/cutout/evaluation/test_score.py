"""Made-up cutouts whose faults are known.

uv run --with-requirements score.py --with pytest python -m pytest test_score.py
"""

import json
import sys

import cv2
import numpy as np
import polars as pl
import pytest
import score


def scene(*birds, size=(400, 600)):
    """A label with rectangles: x, y, width, height."""
    label = np.zeros(size, np.uint8)
    for number, (x, y, w, h) in enumerate(birds, 1):
        label[y : y + h, x : x + w] = number
    return label


def opaque(label):
    return np.where((label > 0) & (label < score.BOX_ONLY), 255, 0).astype(np.uint8)


def is_spoiled(facts, limit=score.SPOILED):
    return bool(score.spoiled(pl.DataFrame([facts]), limit)[0])


BIRD = (100, 100, 200, 100)


def test_a_perfect_cutout_has_no_faults():
    label = scene(BIRD)
    facts = score.compare(label, opaque(label), True, [[100, 100, 300, 200, 0.9]])
    assert (facts["lost"], facts["stray"], facts["haze"], facts["gone"]) == (0, 0, 0, 0)
    assert facts["boxes"] == [dict(filled=1.0, missing=0.0)]
    assert not is_spoiled(facts)


def test_an_outline_within_the_band_is_right_and_beyond_it_is_not():
    label = scene(BIRD)
    # The band is 2% of 200 pixels: 4.
    for grow, wrong in ((4, False), (-4, False), (12, True), (-12, True)):
        x, y, w, h = BIRD
        drawn = scene((x - grow, y - grow, w + 2 * grow, h + 2 * grow))
        facts = score.compare(label, opaque(drawn), True)
        assert is_spoiled(facts) == wrong, (grow, facts)
        # The band has round corners, the rectangle has not.
        assert facts["stray"] < 0.002 or grow == 12
        assert facts["lost"] == 0 or grow == -12


def test_shares_are_of_the_birds_area():
    label = scene(BIRD)
    alpha = opaque(label)
    alpha[:, 260:300] = (
        0  # 40 of 200 columns, less the band: 36 x 92 of 200 x 100 pixels
    )
    alpha[300:350, 400:500] = 255  # 50 x 100 pixels
    alpha[0:20, 0:600] = 60  # 12,000 pixels of haze
    facts = score.compare(label, alpha, True)
    assert facts["lost"] == 36 * 92 / 20000
    assert facts["stray"] == 0.25
    band = 208 * 108 - 4 * (16 - 13)  # corners of the band are round
    assert facts["haze"] == pytest.approx(12000 / (240000 - band), rel=1e-3)
    assert score.compare(label, alpha, False)["stray"] is None


def test_a_missing_bird_spoils_the_photo_if_it_matters():
    big, half, small = (50, 50, 240, 120), (400, 50, 100, 60), (400, 300, 60, 40)
    label = scene(big, half, small)
    boxes = [[50, 50, 290, 170, 0.9], [400, 300, 460, 340, 0.5]]
    without_half, without_small = opaque(label), opaque(label)
    without_half[label == 2] = 0
    without_small[label == 3] = 0
    facts = score.compare(label, without_half, True, boxes)
    assert (facts["gone"], facts["gone_unseen"], facts["birds_seen"]) == (1, 1, 2)
    assert is_spoiled(facts)
    facts = score.compare(label, without_small, True, boxes)
    assert facts["gone"] == 0 and not is_spoiled(facts)
    assert facts["boxes"][1] == dict(filled=0.0, missing=1.0)
    assert is_spoiled(score.compare(label, np.zeros_like(label), True))


def test_a_tiny_bird_is_only_found_or_missing():
    label = scene((100, 100, 30, 12))
    rough = opaque(scene((95, 95, 42, 22)))
    facts = score.compare(label, rough, True)
    assert not is_spoiled(facts)
    assert is_spoiled(score.compare(label, np.zeros_like(rough), True))
    rough[300:350, 400:500] = 255
    assert is_spoiled(score.compare(label, rough, True))


def test_the_width_of_an_edge():
    alpha = np.zeros((900, 900), np.uint8)
    alpha[300:600, 300:600] = 255
    for k in range(6):
        cv2.rectangle(alpha, (300 - k, 300 - k), (599 + k, 599 + k), 255 - 40 * k, 1)
    found = score.softness(alpha, [[300, 300, 600, 600, 0.9]])
    assert found["soft"] == pytest.approx(5, rel=0.03)
    assert found["zoom"] == pytest.approx(450 / 768)
    assert score.softness(alpha, []) == dict(soft=None, zoom=None)


def test_what_is_not_outlined_counts_neither_way():
    label = scene(BIRD)
    label[250:350, 350:500] = score.BOX_ONLY
    label[98:100, 100:300] = score.OPEN
    alpha = opaque(label)
    for value in (0, 100, 255):
        alpha[250:350, 350:500] = value
        facts = score.compare(label, alpha, True)
        assert (facts["stray"], facts["haze"], facts["gone"]) == (0, 0, 0)


def test_trimming():
    label = scene(BIRD)
    alpha = opaque(label)

    def trimmed(width=200, height=100):
        bounds = dict(x=100, y=100, width=width, height=height)
        return score.compare(label, alpha, True, bounds=bounds)

    assert (trimmed()["cut"], trimmed()["long"]) == (0, 0)
    # A margin of 8.5 pixels stays round 170, so the bird is cut at 279 instead of 300.
    assert trimmed(width=170)["cut"] == 21 / 200
    assert trimmed(height=150)["long"] == 0.25
    # What the cutout does not show cannot be cut off.
    alpha[:, 270:] = 0
    assert trimmed(width=170)["cut"] == 0


def soft_disc():
    """A red disc on blue at four times the size, with the truth about the small photo."""
    y, x = np.mgrid[:400, :400]
    inside = np.hypot(x - 200, y - 200) < 120
    photo = np.where(inside[..., None], (40, 40, 200), (220, 120, 30)).astype(np.uint8)
    return score.shrunk(photo, inside.astype(np.uint8))


def test_the_truth_of_a_shrunk_photo():
    truth = soft_disc()
    assert truth["photo"].shape == (100, 100, 3) and truth["label"].shape == (100, 100)
    assert truth["opacity"][0].sum() == pytest.approx(np.pi * 30**2, rel=0.01)
    assert np.allclose(
        truth["colour"][truth["opacity"][1] > 0], (40, 40, 200), atol=0.1
    )
    right = np.round(truth["opacity"][0] * 255).astype(np.uint8)
    assert score.edge_error(right, truth["opacity"]) == pytest.approx(0, abs=1e-6)
    # An edge moved by half a small pixel is within what the outline can tell; one by two is not.
    grown = [cv2.dilate(right, np.ones((side, side), np.uint8)) for side in (1, 3, 5)]
    errors = [score.edge_error(alpha, truth["opacity"]) for alpha in grown]
    assert errors[0] < 0.1 < errors[1] < errors[2]


def test_a_soft_edge_before_another_photo():
    photo = np.full((400, 600, 3), (40, 40, 200), np.uint8)
    label = scene((100, 100, 300, 200))
    behind = np.full((90, 90, 3), (220, 120, 30), np.uint8)
    for width in score.SOFT:
        made = score.soft_edged(photo, label, behind, width)
        opacity, picture = made["opacity"][0], made["photo"]
        assert opacity.shape == picture.shape[:2] == (200 + 2 * 37, 300 + 2 * 37)
        assert (picture[opacity == 1] == (40, 40, 200)).all()
        assert (picture[opacity == 0] == (220, 120, 30)).all()
        middle = opacity[opacity.shape[0] // 2]
        assert (np.diff(middle[:180]) >= 0).all()
        assert ((middle > 0) & (middle < 1)).sum() == pytest.approx(2 * width, abs=2)
        # What the photo shows is wrong along the edge, and the bird's own colour is right.
        alpha = np.round(opacity * 255).astype(np.uint8)
        right = np.full(picture.shape, (40, 40, 200), np.uint8)
        assert score.colour_error(np.dstack([right, alpha]), made)["colour"] == 0
        assert score.colour_error(np.dstack([picture, alpha]), made)["colour"] > 10


def test_colours():
    truth = soft_disc()
    alpha = np.round(truth["opacity"][0] * 255).astype(np.uint8)
    right = np.full((100, 100, 3), (40, 40, 200), np.uint8)
    assert score.colour_error(np.dstack([right, alpha]), truth)["colour"] < 0.5
    # As the photo shows it, the edge is partly blue.
    assert score.colour_error(np.dstack([truth["photo"], alpha]), truth)["colour"] > 5
    with pytest.raises(ValueError):
        score.colour_error(np.dstack([right, alpha // 2]), truth)


def test_intervals():
    rng = np.random.default_rng(0)
    groups = np.arange(2000)
    values = (rng.random(2000) < 0.15).astype(float)
    point, low, high = score.Groups(groups).mean(values)
    assert low < point < high
    assert high - low == pytest.approx(2 * 1.96 * (0.15 * 0.85 / 2000) ** 0.5, rel=0.1)
    # Ten copies of each photo are no more evidence than one.
    _, low10, high10 = score.Groups(np.repeat(groups, 10)).mean(np.repeat(values, 10))
    assert high10 - low10 == pytest.approx(high - low, rel=0.1)
    # None of 300 can still be 1 in 100.
    assert score.Groups(np.arange(300)).mean(np.zeros(300)) == (
        0,
        0,
        pytest.approx(0.0122, abs=2e-4),
    )
    assert np.isnan(score.Groups(groups).mean(np.full(2000, np.nan))[0])


def test_intervals_hold_the_truth_19_times_in_20():
    rng = np.random.default_rng(1)
    hits = 0
    for turn in range(200):
        chance = np.repeat(rng.beta(1, 5, 300), 3)  # three photos by each photographer
        values = (rng.random(900) < chance).astype(float)
        _, low, high = score.Groups(np.repeat(np.arange(300), 3), turn).mean(values)
        hits += low <= 1 / 6 <= high
    assert 180 <= hits <= 198


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Twenty photos in dev and in sealed-1, and cutouts by two variants."""
    here = tmp_path / "here"
    here.mkdir()
    monkeypatch.setattr(score, "HERE", here)
    label = scene(BIRD)
    rows = []
    for part in ("dev", "sealed-1"):
        folder = tmp_path / part / "labels"
        folder.mkdir(parents=True)
        for k in range(20):
            birds = int(k < 16)
            row = dict(
                id=f"{part}-{k}", split=part, source="coconut", group=k // 2, width=600,
                height=400, birds=birds, complete=True, largest=200, solidity=1.0,
                neighbour=False, occluded=False, cut_off=False, flight=False, water=False,
                branches=False, light=0.5,
            )  # fmt: skip
            rows.append(row)
            if birds:
                cv2.imwrite(str(folder / f"{part}-{k}.png"), label)
        # The first variant spoils photos 0 to 3, the second 0 to 7 and 15.
        for variant, bad in (("one", {0, 1, 2, 3}), ("two", {*range(8), 15})):
            masks = tmp_path / "runs" / variant / part / "masks"
            masks.mkdir(parents=True)
            lines = []
            for k in range(20):
                name, shown = f"{part}-{k}", k < 17
                line = dict(id=name, width=600, height=400, birds=int(k < 18))
                if shown:
                    alpha = opaque(label)
                    if k in bad:
                        alpha[:, 200:] = 0
                    cv2.imwrite(str(masks / f"{name}.png"), alpha)
                    line["bounds"] = dict(x=100, y=100, width=200, height=100)
                lines.append(json.dumps(line))
            (masks.parent / "cutouts.jsonl").write_text("\n".join(lines) + "\n")
    pl.DataFrame(rows).write_parquet(here / "files.parquet")
    (here / "OPENED.md").write_text("| Part |\n")
    boxes = tmp_path / "runs" / "boxes"
    boxes.mkdir()
    for part in ("dev", "sealed-1"):
        lines = [
            json.dumps(
                dict(id=f"{part}-{k}", boxes=[[100, 100, 300, 200, 0.9]] * (k < 18))
            )
            for k in range(20)
        ]
        (boxes / f"{part}.jsonl").write_text("\n".join(lines) + "\n")
    return tmp_path


def command(monkeypatch, world, *words):
    monkeypatch.setattr(sys, "argv", ["score.py", "--data", str(world), *words])
    score.main()


def test_refusals():
    """Of four photos with detected birds, the first program refuses two; one would be good."""
    one = pl.DataFrame(
        dict(
            group=[0, 1, 2, 3, 4],
            detected=[1, 1, 2, 1, 0],
            shown=[True, False, False, True, False],
        )
    )
    other = pl.DataFrame(
        dict(lost=[0.0, 0.0, 0.5, 0.0, 0.0], stray=[0.0] * 5, gone=[0, 0, 0, 0, 0])
    )
    count, among, share = score.refusals(one, other)
    assert (count, among) == (1, 4) and share.startswith("25.0%")


def test_a_report_counts_what_was_made_up(world, monkeypatch, capsys):
    for variant in ("one", "two"):
        command(monkeypatch, world, "measure", variant, "dev")
    capsys.readouterr()
    command(monkeypatch, world, "report", "dev", "one", "two")
    text = capsys.readouterr().out
    first, second = text.split("# two against one")
    assert "| spoiled | 4 of 16 | 25.0%" in first
    assert "| a bird detected | 2 of 4 | 50.0%" in first
    assert "| something shown | 1 of 4 | 25.0%" in first
    assert "| spoiled | 0 | 5 | +31.2 points" in second
    # A judge rejects photos 0 and 15.
    (score.HERE / "checks").mkdir()
    (score.HERE / "checks" / "dev.csv").write_text(
        "id,rejected\ndev-0,true\ndev-1,false\ndev-15,true\n"
    )
    command(monkeypatch, world, "report", "dev", "one", "two")
    text = capsys.readouterr().out
    assert "| spoiled | 3 of 14 | 21.4%" in text
    assert "| spoiled | 0 | 4 | +28.6 points" in text
    # One judge saw a bird where there should be none.
    (score.HERE / "checks" / "dev-empty.csv").write_text("id,rejected\ndev-16,true\n")
    command(monkeypatch, world, "report", "dev", "one", "two", "--brief")
    text = capsys.readouterr().out
    assert "| a bird detected | 1 of 3 |" in text
    assert "| two | +28.6 (" in text and "# two against one" not in text


def test_boxes_of_its_own_go_before_the_shared_ones(world, monkeypatch):
    """The bird of photo 0 is missing; whether the detector had found it is told by the boxes."""
    name = "dev-0"
    alpha = np.zeros((400, 600), np.uint8)
    cv2.imwrite(str(world / "runs" / "one" / "dev" / "masks" / f"{name}.png"), alpha)

    def unseen():
        command(monkeypatch, world, "measure", "one", "dev")
        facts = pl.read_parquet(world / "runs" / "one" / "dev" / "facts.parquet")
        return facts.filter(pl.col("id") == name)["gone_unseen"].item()

    assert unseen() == 0
    own = world / "runs" / "one" / "dev" / "boxes.jsonl"
    own.write_text(json.dumps(dict(id=name, boxes=[])) + "\n")
    assert unseen() == 1


def test_a_sealed_part_stays_shut(world, monkeypatch, capsys):
    command(monkeypatch, world, "measure", "one", "sealed-1")
    with pytest.raises(SystemExit, match="sealed"):
        command(monkeypatch, world, "report", "sealed-1", "one")
    with pytest.raises(SystemExit, match="sealed"):
        command(monkeypatch, world, "report", "dev+sealed-1", "one")
    with pytest.raises(SystemExit, match="Judges first"):
        command(monkeypatch, world, "report", "sealed-1", "one", "--open", "Too soon?")
    assert "spoiled" not in capsys.readouterr().out
    assert (score.HERE / "OPENED.md").read_text() == "| Part |\n"
    (score.HERE / "checks").mkdir()
    (score.HERE / "checks" / "sealed-1.csv").write_text("id,rejected\nx,false\n")
    command(monkeypatch, world, "report", "sealed-1", "one", "--open", "Does it work?")
    assert "| spoiled | 4 of 16" in capsys.readouterr().out
    noted = (score.HERE / "OPENED.md").read_text().splitlines()
    assert len(noted) == 2
    assert noted[1].startswith("| sealed-1 | 20") and "Does it work?" in noted[1]
    assert "25.0%" in noted[1]


def test_a_model_that_knows_the_opacity(tmp_path):
    onnxruntime = pytest.importorskip("onnxruntime")
    opacity = np.random.default_rng(0).random((30, 40), np.float32)
    score.opacity_model(opacity, tmp_path / "known.onnx")
    session = onnxruntime.InferenceSession(tmp_path / "known.onnx")
    image = np.random.default_rng(1).normal(size=(1, 3, 30, 40)).astype(np.float32)
    (out,) = session.run(None, {"image": image})
    assert np.allclose(out[0, 0], opacity, atol=1e-6)


def test_seconds_per_photo(tmp_path, monkeypatch, capsys):
    """A made-up program that needs 0.1 seconds for a photo, and 0.5 to start."""
    beaker = tmp_path / "beaker"
    beaker.write_text(
        """#!/bin/sh
[ "$1" = --version ] && echo beaker 0 && exit
sleep 0.5
for photo in "$@"; do
    case $photo in *.jpg) sleep 0.1; echo '{"photo": "'$photo'"}';; esac
done
"""
    )
    beaker.chmod(0o755)
    for folder in ("dev/photos", "runs/boxes"):
        (tmp_path / folder).mkdir(parents=True)
    with (tmp_path / "runs" / "boxes" / "dev.jsonl").open("w") as file:
        for k in range(20):
            (tmp_path / "dev" / "photos" / f"{k}.jpg").touch()
            count = [0, 1, 3, 7][k % 4]
            print(json.dumps(dict(id=str(k), boxes=[[0] * 5] * count)), file=file)
    command(monkeypatch, tmp_path, "times", "one", "dev", "--beaker", str(beaker))
    rows = score.json.loads((tmp_path / "runs/one/dev/times.json").read_text())
    assert [row[:2] for row in rows] == [["1", 5], ["2 to 4", 5], ["5 or more", 5]]
    assert all(0.1 <= row[2] < 0.2 for row in rows)
