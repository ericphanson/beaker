# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "opencv-python-headless", "pandas", "pillow", "pyarrow"]
# ///
"""How often does beaker see a bird in a photo without one that is large enough for tiles?

    uv run models/detector/evaluation/empty.py --data DIR --program BEAKER

Open Images' photos without birds have at most 1,024 pixels and never get tiles, so score.py cannot tell
what --small-birds costs there. This takes photos of 2,400 pixels in which people found another animal or
nothing, from Doñana's camera traps at the places of dev. No place of a sealed part is touched.

empty.csv lists the photos, and what beaker saw: how many birds and how many sure ones, without and with
tiles. DIR is the folder of fetch.py.
"""

import argparse
import hashlib
import json
import subprocess
import zipfile
from io import BufferedReader
from pathlib import Path

import numpy as np
import pandas as pd
from fetch import DONANA, HERE, Remote, order, take

SURE = 0.7  # beaker calls birds below this doubtful
MANY = 120  # photos with another animal, and as many without any
A_PLACE = 8  # at most, of each kind
DRAWS = 2000


def choose(data: Path) -> pd.DataFrame:
    """The photos, in a fixed shuffle. fetch.py --select stored both lists."""
    files = pd.read_parquet(HERE / "files.parquet").set_index("id").split
    known = json.loads((data / "raw" / "donana.json").read_text())
    dev = {p["group"].split()[1] for p in known if files.get(p["id"]) == "dev"}
    rows = pd.read_csv(data / "raw" / "donana.csv", encoding="utf-8-sig", low_memory=False)  # fmt: skip
    birds = set(rows.path[rows.category == "Ave"])
    rows = rows[~rows.path.isin(birds)].drop_duplicates("path")
    rows["place"] = rows.path.str.extract(r"rev\d+__.+__(\d+)_\d{8} \(")[0]
    rows["kind"] = np.where(rows.category == "Empty", "nothing", "animal")
    rows = rows[rows.place.isin(dev)]
    rows = rows.iloc[np.argsort([order(path) for path in rows.path])]
    rows = rows[rows.groupby(["kind", "place"]).cumcount() < A_PLACE]
    return rows.groupby("kind").head(MANY)[["path", "place", "kind"]]


def fetched(data: Path, chosen: pd.DataFrame) -> list[Path]:
    paths = []
    with zipfile.ZipFile(BufferedReader(Remote(DONANA), 1 << 20)) as z:
        files = {i.filename: i for i in z.infolist()}
    for path in chosen.path:
        # fetch.place looks at these keys.
        photo = {
            "id": f"donana-{order(path)[:8]}",
            "source": "donana-empty",
            "url": DONANA,
        }
        there = data / "photos" / photo["source"] / f"{photo['id']}.jpg"
        if not there.exists():
            take(data, photo, files.get(f"{path}.jpg") or files[f"{path}.JPG"])
        paths.append(there)
    return paths


def seen(args: argparse.Namespace, paths: list[Path], *look: str) -> list[list[float]]:
    """The confidences of the birds in each photo."""
    command = ["nice", args.program, "detect", "--json", "--quiet", "--device", "cpu"]
    command += ["--threads", str(args.threads), *look, *paths]
    lines = subprocess.run(command, capture_output=True, text=True, check=False)
    found = [json.loads(line) for line in lines.stdout.splitlines()]
    assert [Path(f["photo"]) for f in found] == paths, lines.stderr[-500:]
    return [[bird["confidence"] for bird in f["birds"]] for f in found]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--program", type=Path, help="without it, empty.csv is read")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.program:
        table = choose(args.data)
        paths = fetched(args.data, table)
        table["sha256"] = [
            hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in paths
        ]
        for name, look in (("plain", ()), ("tiles", ("--small-birds",))):
            found = seen(args, paths, *look)
            table[name] = [len(f) for f in found]
            table[f"{name}_sure"] = [sum(c >= SURE for c in f) for f in found]
        table.to_csv(HERE / "empty.csv", index=False)
    show(pd.read_csv(HERE / "empty.csv"))


def show(table: pd.DataFrame) -> None:
    """Shares of photos, with intervals from drawing whole places again."""
    places = pd.factorize(table.place)[0]
    n = places.max() + 1
    draws = np.random.default_rng(0).multinomial(n, np.ones(n) / n, DRAWS)

    def share(values, among):
        sums = [
            np.bincount(places, x * among, n) for x in (values, np.ones(len(table)))
        ]
        drawn = 100 * (draws @ sums[0]) / (draws @ sums[1])
        return 100 * sums[0].sum() / sums[1].sum(), *np.percentile(drawn, [2.5, 97.5])

    for kind in ("all", "animal", "nothing"):
        among = (
            np.ones(len(table))
            if kind == "all"
            else (table.kind == kind).to_numpy(float)
        )
        for name in ("plain", "tiles"):
            for sure in ("", "_sure"):
                value = share((table[name + sure] > 0).to_numpy(float), among)
                print(f"{kind:8s} {among.sum():4.0f} photos, {name + sure:11s} with a bird: "
                      "{:.1f}% [{:.1f}, {:.1f}]".format(*value))  # fmt: skip
        more = (table.tiles > 0).to_numpy(float) - (table.plain > 0).to_numpy(float)
        print("{:8s} difference {:+.1f} [{:.1f}, {:.1f}]; birds in 100 photos: {:.1f} and {:.1f}".format(
            kind, *share(more, among), share(table.plain, among)[0], share(table.tiles, among)[0]))  # fmt: skip


if __name__ == "__main__":
    main()
