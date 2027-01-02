"""Check that `beaker detect --json` reports the poses and habitats that `score.py` scored.

    beaker detect --json photos/ > records.jsonl
    python -I program.py records.jsonl --answers answers.npz --model FILE.onnx [--other other.jsonl]
        [--labels labels.parquet]

`answers.npz` contains the output of `answers.py` for the same photos, which imitates beaker's preprocessing in Python. The
script compares the most confident bird of each photo. With `--other`, it also compares the records with those of another
run, for example with `--small-birds`. With `--labels`, it scores the records for the test half in the same way as `score.py`,
except that "best answer right" also requires that beaker reports the answer.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parents[3] / "archive" / "detector_v2")]

from heads import name_of  # noqa: E402
from score import Rule, in_order, main_bird, summary, with_habitat  # noqa: E402


def read(path: Path) -> dict[str, dict]:
    """The records by the name of the photo, without its extension."""
    records = map(json.loads, path.read_text().splitlines())
    return {Path(record["photo"]).stem: record for record in records}


def reported(records: list[dict], task: str) -> list[dict | None]:
    if task == "habitat":
        return [record.get("habitat") for record in records]
    return [(record["birds"] or [{}])[0].get("pose") for record in records]


def name(label: dict | None) -> str:
    return label["name"] if label else "none"


def compare(what: str, ours: list, theirs: list) -> None:
    same = np.array([name(a) == name(b) for a, b in zip(ours, theirs, strict=True)])
    pairs = [(a, b) for a, b in zip(ours, theirs) if a and b and name(a) == name(b)]
    gaps = np.array([abs(a["confidence"] - b["confidence"]) for a, b in pairs] or [0])
    print(
        f"  {what}: {same.sum()} of {len(same)} are the same. The confidence differs by {np.median(gaps):.4f} in the"
        f" median, by {np.percentile(gaps, 99):.4f} in 99% of cases, and by at most {gaps.max():.4f}"
    )
    for a, b in zip(
        np.array(ours, object)[~same][:20], np.array(theirs, object)[~same]
    ):
        parts = [f"{name(x)} {x['confidence']:.3f}" if x else "none" for x in (a, b)]
        print("    " + " / ".join(parts))


def score(by_photo: dict[str, dict], labels: pd.DataFrame) -> None:
    labels = labels[(labels.split == "test") & (labels.part == "R")]
    labels = labels.reset_index(drop=True)
    records = [by_photo[item] for item in labels.item]
    for task in ("pose", "habitat"):
        answers = reported(records, task)
        rows = pd.DataFrame({"answer": list(map(name, answers))})
        rows["photographer"] = labels.observer
        rows["found"] = [bool(record["birds"]) for record in records]
        rows["shown"] = [answer is not None for answer in answers]
        if task == "pose":
            rows["label"] = labels.perch.map(name_of)
            rows["right"] = rows.answer == rows.label
        else:
            rows = with_habitat(rows, labels.habitat, labels.habitat_alt)
        summary(task, rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("records", type=Path)
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--other", type=Path)
    parser.add_argument("--labels", type=Path)
    args = parser.parse_args()
    rule, by_photo = Rule(args.model), read(args.records)
    names = sorted(by_photo)
    records = [by_photo[photo] for photo in names]
    failed = [photo for photo in names if "error" in by_photo[photo]]
    if failed:
        raise SystemExit(f"beaker failed for {len(failed)} photos, e.g. {failed[0]}")

    answers = in_order(np.load(args.answers), names)
    best, found = main_bird(answers)
    birds = np.array([bool(record["birds"]) for record in records])
    print(f"beaker and answers.py, {len(names)} photos")
    print(f"  a bird: {(birds == found).sum()} of {len(names)} are the same")
    for task in ("pose", "habitat"):
        p = answers[task]
        table = rule.table(
            task, p[np.arange(len(p)), best] if task == "pose" else p, found
        )
        expected = [
            {"name": row.answer, "confidence": row.p} if row.shown else None
            for row in table.itertuples()
        ]
        compare(task, reported(records, task), expected)
    if args.other:
        other = read(args.other)
        others = [other[photo] for photo in names]
        print("both runs of beaker")
        for task in ("pose", "habitat"):
            compare(task, reported(records, task), reported(others, task))
    if args.labels:
        score(by_photo, pd.read_parquet(args.labels))


if __name__ == "__main__":
    main()
