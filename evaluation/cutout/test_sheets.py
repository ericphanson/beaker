"""Made-up photos and answers.

uv run --with-requirements sheets.py --with pytest python -m pytest test_sheets.py
"""

import csv
import json

import numpy as np
import pytest
import sheets


def bird(x, y, w, h, size=(300, 400)):
    shape = np.zeros(size, bool)
    shape[y : y + h, x : x + w] = True
    return shape


def test_controls_are_wrong_as_they_should_be():
    one, two = bird(150, 100, 90, 60), bird(20, 20, 40, 40)

    def same(a, b):
        return (a & b).sum() / (a | b).sum()

    for name in map(str, range(20)):
        assert sheets.spoil("good", [one, two], name) == [one, two]
        moved, other = sheets.spoil("moved", [one, two], name)
        assert same(moved, one) < 0.75 and other is two
        (cut,) = sheets.spoil("cut", [one], name)
        assert cut.sum() == one.sum() * 2 / 3 and not (cut & ~one).any()
        (beside,) = sheets.spoil("other", [one, two], name)
        assert beside.sum() > one.sum() / 2 and not (beside & (one | two)).any()
    assert sheets.spoil("forgotten", [one, two], "") == [one]
    assert sheets.spoil("bare", [one, two], "") == []


@pytest.mark.parametrize("size", [(300, 400), (400, 300), (100, 900), (3000, 4000)])
def test_every_item_fills_one_cell(size):
    photo = np.full((*size, 3), 128, np.uint8)
    shapes = [bird(10, 10, 60, 40, size), bird(75, 30, 9, 30, size)]
    for chosen in (shapes, []):
        assert sheets.item(photo, chosen, 1234).shape == (sheets.CELL, sheets.CELL, 3)


KEY = [("a", "photo"), ("b", "photo"), ("c", "photo"), ("d", "photo"), ("e", "photo"),
       ("x", "good"), ("y", "cut"), ("a", "again"), ("b", "again")]  # fmt: skip
OK, LOOSE = ("yes", "right", "yes"), ("yes", "wrong", "yes")
EMPTY, DOUBT = ("no", "-", "-"), ("unsure", "right", "yes")


def answer(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("sheet", "item", *sheets.ANSWERS))
        writer.writerows(("001", k, *row) for k, row in enumerate(rows, 1))
    return path


def test_one_judge_is_enough_to_reject(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sheets, "HERE", tmp_path)
    (tmp_path / "keys").mkdir()
    with (tmp_path / "keys" / "dev.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("sheet", "item", "id", "kind"))
        writer.writerows(("001", k, *row) for k, row in enumerate(KEY, 1))
    one = [OK, LOOSE, EMPTY, DOUBT, DOUBT, OK, LOOSE, OK, OK]
    two = [OK, OK, EMPTY, DOUBT, OK, LOOSE, LOOSE, OK, OK]
    paths = [answer(tmp_path / "1.csv", one), answer(tmp_path / "2.csv", two)]
    sheets.grade(tmp_path, "dev", paths)
    with (tmp_path / "checks" / "dev.csv").open() as file:
        rejected = {row["id"]: row["rejected"] for row in csv.DictReader(file)}
    assert rejected == dict(a="false", b="true", c="false", d="true", e="false")
    text = capsys.readouterr().out
    assert "good, outline: 1 of 1 right" in text and "good, outline: 0 of 1" in text
    assert "the same photo again: 1 of 2 times" in text
    assert "both the same, outline: 4 of 5" in text
    with pytest.raises(SystemExit, match="no answer for 1"):
        sheets.answers(answer(tmp_path / "1.csv", one[:-1]), read_key(tmp_path))
    with pytest.raises(SystemExit, match="item 1"):
        bad = [("maybe", "right", "yes"), *one[1:]]
        sheets.answers(answer(tmp_path / "1.csv", bad), read_key(tmp_path))


def test_photos_that_should_be_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(sheets, "HERE", tmp_path)
    names = [f"e{k:02}" for k in range(20)]
    files = dict(
        id=[*names, "b"], split="dev", source=["coco-no-bird"] * 20 + ["coconut"]
    )
    sheets.pl.DataFrame(files).write_parquet(tmp_path / "files.parquet")
    (tmp_path / "runs" / "boxes").mkdir(parents=True)
    with (tmp_path / "runs" / "boxes" / "dev.jsonl").open("w") as file:
        for name in [*names, "b"]:
            found = [[0] * 5] * (name in ("e01", "e05", "e07", "b"))
            print(json.dumps(dict(id=name, boxes=found)), file=file)
    (tmp_path / "checks").mkdir()
    # e07 was on the sheets of the two judges.
    (tmp_path / "checks" / "dev.csv").write_text("id,rejected\ne07,false\n")
    items = [name for name, _ in sheets.not_so_empty(tmp_path, "dev")]
    assert len(items) == 4 and {"e01", "e05"} < set(items) and "e07" not in items
    (tmp_path / "keys").mkdir()
    rows = "".join(f"001,{k},{name},photo\n" for k, name in enumerate(items, 1))
    (tmp_path / "keys" / "dev-empty.csv").write_text("sheet,item,id,kind\n" + rows)
    said = [("yes" if name == "e05" else "no", "-", "-") for name in items]
    sheets.grade_empty(tmp_path, "dev", answer(tmp_path / "1.csv", said))
    with (tmp_path / "checks" / "dev-empty.csv").open() as file:
        birds = [row["id"] for row in csv.DictReader(file) if row["rejected"] == "true"]
    assert birds == ["e05"]


def read_key(folder):
    with (folder / "keys" / "dev.csv").open() as file:
        return {int(row["item"]): row for row in csv.DictReader(file)}


def test_copies_are_far_apart_and_the_order_is_fixed():
    items = sheets.chosen("dev")
    assert items == sheets.chosen("dev")
    assert len(items) <= 130 * sheets.ROWS * sheets.COLUMNS
    last = {}
    for k, (name, kind) in enumerate(items):
        if name in last:
            assert k - last[name] >= sheets.APART
        last[name] = k
    kinds = [kind for _, kind in items]
    assert kinds.count("again") == round(0.1 * kinds.count("photo"))
