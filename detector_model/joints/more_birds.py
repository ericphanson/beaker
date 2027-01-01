"""Collect many birds whose joints the teacher marks.

    python more_birds.py PHOTOS.parquet --detector detector.onnx --out DIR [--device cuda] [--rate 20]

PHOTOS has the columns photo, extension, width, height, license, observer, family and species, and must not have photographers
with birds in dev or in a test. This downloads each photo from iNaturalist, finds the largest bird, and if it is large
enough and whole, stores the photo in DIR/photos and its bird in DIR/birds.parquet, which has the columns that
select_birds.py writes. The split is "marked".
"""

import argparse
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from screen import LEGS, Detector, address, read
from select_birds import KINDS, around, usable


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("table", type=Path, metavar="PHOTOS.parquet")
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("--rate", type=float, default=4, help="photos per second")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    (args.out / "photos").mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    detector = Detector(args.detector, 1 if args.device == "cuda" else 3, args.device)
    lock, last = threading.Lock(), [0.0]

    def fetched(row):
        with lock:
            time.sleep(max(0, last[0] + 1 / args.rate - time.monotonic()))
            last[0] = time.monotonic()
        jpeg = read(address(row, "large"))
        photo = jpeg and cv2.imdecode(np.frombuffer(jpeg, "u1"), cv2.IMREAD_COLOR)
        return row, jpeg, photo

    table, found, start = pd.read_parquet(args.table), [], time.time()
    with ThreadPoolExecutor(args.threads) as pool:
        for k in range(0, len(table), 256):
            for row, jpeg, photo in pool.map(
                fetched, table.iloc[k : k + 256].itertuples()
            ):
                if photo is None or not len(photo):
                    continue
                height, width = photo.shape[:2]
                line = {"photo": row.photo, "width": width, "height": height}
                line["birds"] = detector.birds(photo[..., ::-1])
                bird = usable(line, {row.photo: max(width, height)})
                if bird is None:
                    continue
                (args.out / "photos" / f"{row.photo}.jpg").write_bytes(jpeg)
                size = [width, height]
                area = around(np.array(bird["box"]) * [*size, *size])
                found.append(bird | {"version": "large", "size": size, "area": area})
            pace = (time.time() - start) / (k + 256)
            print(k + 256, len(found), f"{pace:.3f} s per photo", flush=True)
    birds = pd.DataFrame(found).merge(table, on="photo")
    is_flying = (birds.pose == "flying") & (birds.sure > 0.6)
    birds["kind"] = np.select([is_flying, birds.family.isin(LEGS)], KINDS[:2], KINDS[2])
    birds["name"] = [f"mark-{k:05}" for k in range(len(birds))]
    birds["split"] = "marked"
    birds.to_parquet(args.out / "birds.parquet", index=False)
    print(birds.groupby("kind").agg({"photo": "size", "observer": "nunique"}))


if __name__ == "__main__":
    main()
