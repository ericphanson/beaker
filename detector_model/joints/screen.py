"""Look for birds in many photos of iNaturalist, to choose those whose joints get labels.

    python screen.py --photos TABLE.parquet... --flying FLYING.parquet --known KNOWN.parquet --detector detector.onnx --out DIR

TABLE has the columns photo, extension, width, height, license, observer, family and species, and so has FLYING, the
output of described.py, because only 2% of a random draw are in flight. KNOWN has the column `observer`:
photographers of photos that the detector was trained on. Writes DIR/candidates.parquet, and one line per photo with the
largest bird to DIR/screened.jsonl. No photo is stored. If it is interrupted, it continues where it stopped.
"""

import argparse
import json
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from gather import read

# Photographers who joined iNaturalist later than this are not in iNaturalist 2017, which only has their names.
JOINED_LATER = 1_000_000
POSES = ["flying", "in_water", "on_ground", "in_vegetation", "on_structure", "in_hand"]
LEGS = """Ardeidae Ciconiidae Threskiornithidae Gruidae Recurvirostridae Phoenicopteridae Burhinidae Jacanidae Aramidae
Haematopodidae Scolopacidae Charadriidae Otididae Struthionidae Rheidae Cariamidae Sagittariidae Casuariidae Balaenicipitidae
Scopidae Eurypygidae Rostratulidae Glareolidae Rallidae""".split()


def draw(table: pd.DataFrame, count: int, each: int, rng) -> pd.DataFrame:
    """Photos for screening: 25% from families with long legs, and the rest from all others. Families count by the square
    root of their photos, and no photographer has more than `each`."""
    size = table.family.map(table.family.value_counts())
    # A random order in which photos with more weight tend to come first.
    table = table.iloc[np.argsort(rng.exponential(size=len(table)) * size**0.5)]
    table = table[table.groupby("observer").cumcount() < each]
    has_legs = table.family.isin(LEGS)
    parts = [table[has_legs].head(count // 4), table[~has_legs].head(count * 3 // 4)]
    return pd.concat(parts).sample(frac=1, random_state=rng)


def candidates(args) -> pd.DataFrame:
    columns = "photo extension width height license observer family species".split()

    def usable(photos: pd.DataFrame) -> pd.DataFrame:
        photos = photos.drop_duplicates("photo")
        return photos[
            photos.license.isin(["CC0", "CC-BY"])
            & (photos[["width", "height"]].max(axis=1) >= 1024)
            & photos.extension.str.lower().isin(["jpg", "jpeg"])
        ][columns]

    known = set(pd.read_parquet(args.known).observer)
    rng = np.random.default_rng(7)

    def is_new(photos: pd.DataFrame) -> pd.Series:
        return (photos.observer > JOINED_LATER) & ~photos.observer.isin(known)

    flying = usable(pd.read_parquet(args.flying)).sample(frac=1, random_state=rng)
    flying = flying[flying.groupby("observer").cumcount() < 3]
    photos = usable(pd.concat([pd.read_parquet(p) for p in args.photos]))
    photos = photos[~photos.photo.isin(flying.photo)]
    held = draw(photos[is_new(photos)], args.held, 2, rng)
    held = pd.concat([held, flying[is_new(flying)]]).assign(part="held")
    # A photographer is in one part only.
    rest = photos[~photos.observer.isin(held.observer)]
    rest = pd.concat([draw(rest, args.train, 2, rng), flying[~is_new(flying)]])
    rest = rest[~rest.observer.isin(held.observer)].assign(part="train")
    return pd.concat([held, rest]).sample(frac=1, random_state=rng)


class Detector:
    def __init__(self, path: Path, threads: int):
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = onnxruntime.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"]
        )

    def birds(self, photo: np.ndarray) -> list[dict]:
        """The birds of a photo (RGB), the largest first, with boxes in fractions of the photo."""
        shape = cv2.INTER_AREA if max(photo.shape) > 640 else cv2.INTER_LINEAR
        seen = cv2.resize(photo, (640, 640), interpolation=shape)
        seen = (seen / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        boxes, logits, _, poses, _ = self.session.run(
            None, {"photo": seen.transpose(2, 0, 1)[None].astype("f4")}
        )
        score, found = 1 / (1 + np.exp(-logits[0, :, 0])), []
        for k in np.argsort(-score):
            if score[k] < 0.5:
                break
            (x, y, w, h), pose = boxes[0, k], int(poses[0, k].argmax())
            box = np.clip([x - w / 2, y - h / 2, x + w / 2, y + h / 2], 0, 1)
            if all(shared(box, other["box"]) < 0.6 for other in found):
                found.append(
                    {
                        "box": [round(float(v), 4) for v in box],
                        "score": round(float(score[k]), 3),
                        "pose": POSES[pose],
                        "sure": round(float(poses[0, k, pose]), 3),
                    }
                )
        return sorted(found, key=lambda bird: -area(bird["box"]))


def area(box) -> float:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def shared(a, b) -> float:
    """Intersection over union."""
    both = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return both / (area(a) + area(b) - both + 1e-12)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--photos", type=Path, nargs="+", required=True)
    parser.add_argument("--flying", type=Path, required=True)
    parser.add_argument("--known", type=Path, required=True)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--held", type=int, default=400)
    parser.add_argument("--train", type=int, default=800)
    parser.add_argument("--rate", type=float, default=4, help="photos per second")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not (args.out / "candidates.parquet").exists():
        candidates(args).to_parquet(args.out / "candidates.parquet")
    table = pd.read_parquet(args.out / "candidates.parquet")
    print(table.groupby("part").agg({"photo": "size", "observer": "nunique"}))
    results = args.out / "screened.jsonl"
    done = set()
    if results.exists():
        done = {json.loads(line)["photo"] for line in results.open()}
    todo = table[~table.photo.isin(done)].sort_values("part", kind="stable")
    jobs, ready = queue.Queue(), queue.Queue(maxsize=40)
    for row in todo.itertuples():
        jobs.put(row)
    lock, last = threading.Lock(), [0.0]

    def fetch():
        while True:
            try:
                row = jobs.get_nowait()
            except queue.Empty:
                return ready.put(None)
            with lock:
                time.sleep(max(0, last[0] + 1 / args.rate - time.monotonic()))
                last[0] = time.monotonic()
            ready.put((row, read(address(row, "medium"))))

    workers = [threading.Thread(target=fetch, daemon=True) for _ in range(4)]
    for worker in workers:
        worker.start()
    detector, left, count, start = (
        Detector(args.detector, args.threads),
        4,
        0,
        time.time(),
    )
    with results.open("a") as out:
        while left:
            item = ready.get()
            if item is None:
                left -= 1
                continue
            row, jpeg = item
            photo = jpeg and cv2.imdecode(np.frombuffer(jpeg, "u1"), cv2.IMREAD_COLOR)
            if photo is None or not len(photo):
                continue
            birds = detector.birds(photo[..., ::-1])
            line = {
                "photo": row.photo,
                "width": photo.shape[1],
                "height": photo.shape[0],
            }
            print(json.dumps({**line, "birds": birds[:12]}), file=out, flush=True)
            count += 1
            if count % 200 == 0:
                print(count, f"{(time.time() - start) / count:.2f} s each", flush=True)


def address(row, size: str) -> str:
    bucket = "https://inaturalist-open-data.s3.amazonaws.com/photos"
    return f"{bucket}/{row.photo}/{size}.{row.extension}"


if __name__ == "__main__":
    main()
