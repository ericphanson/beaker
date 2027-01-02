# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pandas", "pillow", "pyarrow", "scipy"]
# ///
"""Is the detector worse on a Mac's GPU, or does it differ by chance? PLAN.md says how this tells.

    uv run evaluation/speed/chance.py --data DIR --program BEAKER --work FOLDER

DIR is the folder of models/detector/evaluation/fetch.py. FOLDER keeps the changed photos (about 2 GB for each version) and the
answers, so the script can be stopped and started again. Another program needs another folder.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "models" / "detector" / "evaluation"))
import score  # noqa: E402

VERSIONS = 8
LOOKS = ("plain", "close")
UNSETTLED = 0.58  # confidence
EDGE = 0.05  # how near a box's overlap with a label may be to the least that counts
OTHERS = 150  # photos to check that the settled ones are settled
MEASURES = (
    "birds missed, %",
    "false birds per 100 photos",
    "birds, F1",
    "photos without birds that get one, %",
)


def change(job: tuple[Path, Path, list[int]]) -> None:
    """Saves a photo with every value changed by -1, 0 or +1."""
    source, target, seed = job
    if target.exists():
        return
    photo = Image.open(source)
    keep = {k: photo.info[k] for k in ("exif", "icc_profile") if photo.info.get(k)}
    if photo.mode not in ("L", "RGB", "RGBA"):
        photo = photo.convert("RGB")
    values = np.asarray(photo).astype(np.int16)
    values += np.random.default_rng(seed).integers(-1, 2, values.shape, np.int16)
    changed = Image.fromarray(values.clip(0, 255).astype(np.uint8))
    part = target.with_name("part-" + target.name)
    options = {"quality": 100, "subsampling": 0} if target.suffix == ".jpg" else {}
    changed.save(part, **keep, **options)
    part.rename(target)


def look(program: Path, device: str, way: str, photos: list[Path], out: Path) -> dict:
    """What beaker says about each photo, by the photo's id."""
    if not out.exists():
        part = out.with_suffix(".part")
        with tempfile.TemporaryDirectory() as crops, part.open("wb") as file:
            command = [program, "detect", "--json", "--quiet", "--device", device]
            command += [*score.options(program, way, crops), *photos]
            subprocess.run(command, stdout=file, check=True)
        part.rename(out)
    return score.answers(out)


def is_settled(versions: list[score.Answer], labels: np.ndarray) -> bool:
    first = versions[0]
    for answer in versions:
        overlap = score.iou(labels, answer.birds)
        if ((overlap > score.SAME - EDGE) & (overlap < score.SAME + EDGE)).any():
            return False
        if len(answer.birds) != len(first.birds):
            return False
        if len(answer.birds) == 0:
            continue
        if answer.confidence.min() < UNSETTLED:
            return False
        if score.iou(first.birds, answer.birds).max(axis=1).min() < 0.9:
            return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--program", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--device", default="coreml", help="auto: Metal, on an M5")
    args = parser.parse_args()
    files = score.photos_of("dev")
    keys = list(zip(files.source, files.id, strict=True))
    everything = lambda t: np.ones(len(t), bool)  # noqa: E731
    answers = {}  # by device, way and version

    folders = [args.work / f"version-{v}" for v in range(VERSIONS)]
    jobs = []
    for v, folder in enumerate(folders):
        for number, key in enumerate(keys):
            target = score.path_of(folder, *key)
            target.parent.mkdir(parents=True, exist_ok=True)
            jobs.append((score.path_of(args.data, *key), target, [v, number]))
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(change, jobs, chunksize=50))

    def ask(device: str, way: str, v: int, keys: list, name: str) -> dict:
        photos = [score.path_of(folders[v], *key) for key in keys]
        out = args.work / f"{args.device}-{name}-{way}-{v}.jsonl"
        return look(args.program.resolve(), device, way, photos, out)

    for way in LOOKS:
        for v in range(VERSIONS):
            answers["gpu", way, v] = ask(args.device, way, v, keys, "gpu")
    labels = pd.read_parquet(score.HERE / "labels.parquet")
    judged = pd.read_csv(score.HERE / "judged.csv")
    truth = score.truths(files, labels, judged)
    measures = {m.name: m for m in score.MEASURES if m.name in MEASURES}

    def settled(id: str) -> bool:
        ways = [[answers["gpu", way, v][id] for v in range(VERSIONS)] for way in LOOKS]
        return all(is_settled(versions, truth[id].birds) for versions in ways)

    unsettled = [key for key in keys if not settled(key[1])]
    rest = sorted(set(keys) - set(unsettled))
    some = np.random.default_rng(0).choice(len(rest), OTHERS, replace=False)
    others = [rest[i] for i in sorted(some)]
    print(f"{len(unsettled)} of {len(keys)} photos are unsettled", flush=True)
    for way in LOOKS:
        for v in range(VERSIONS):
            answers["cpu", way, v] = ask("cpu", way, v, unsettled, "cpu")

    wrong = 0
    for way in LOOKS:
        for v in range(2):
            found = ask("cpu", way, v, others, "others")
            for _, key in others:
                ours = score.compare(truth[key], answers["gpu", way, v][key])
                theirs = score.compare(truth[key], found[key])
                for name, column in (("birds", "missed"), ("said", "right")):
                    # Sorted, because birds that are equally sure may change places
                    pair = [sorted(r[column] for r in t[name]) for t in (ours, theirs)]
                    wrong += pair[0] != pair[1]
    print(f"{wrong} answers differ among {OTHERS} settled photos, 2 versions, 2 ways")

    codes = pd.Index(files.drop_duplicates("group").group).get_indexer(files.group)
    weights = score.draws(files)
    lines = []
    for way in LOOKS:
        sums = {name: {"cpu": [], "gpu": []} for name in measures}
        for v in range(VERSIONS):
            gpu = answers["gpu", way, v]
            for device in ("cpu", "gpu"):
                said = gpu | answers[device, way, v]
                rows = score.tables(truth, said)
                for name, m in measures.items():
                    sums[name][device].append(
                        score.sums(rows, m, everything, len(files))
                    )
        for name, both in sums.items():
            value, drawn, single = {}, {}, {}
            for device, versions in both.items():
                scale = measures[name].scale
                single[device] = [scale * np.divide(*t.sum(0)) for t in versions]
                mean = np.mean(versions, axis=0)
                groups = [
                    np.bincount(codes, mean[:, i], weights.shape[1]) for i in (0, 1)
                ]
                value[device] = scale * groups[0].sum() / groups[1].sum()
                drawn[device] = scale * (weights @ groups[0]) / (weights @ groups[1])
            low, high = np.percentile(drawn["gpu"] - drawn["cpu"], [2.5, 97.5])
            each = np.subtract(single["gpu"], single["cpu"])
            lines.append(
                {
                    "way": way,
                    "score": name,
                    "processor": value["cpu"],
                    "gpu": value["gpu"],
                    "difference": value["gpu"] - value["cpu"],
                    "low": low,
                    "high": high,
                    "each version": " ".join(f"{d:+.2f}" for d in each),
                    "processor from": min(single["cpu"]),
                    "to": max(single["cpu"]),
                }
            )
    table = pd.DataFrame(lines)
    print(table.round(3).to_string(index=False))
    (args.work / f"{args.device}-result.json").write_text(json.dumps(lines, indent=1))


if __name__ == "__main__":
    main()
