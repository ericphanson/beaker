"""Leave out copies of evaluation photos, and photos that a list has twice.

    python apart.py thumbs --photos small.parquet --out thumbs.npz      thumbnails of packed photos
    python apart.py thumbs --tar https://.../photos.tar --out tests.npz      ... or of the photos in a tar file
    python apart.py apart --new thumbs.npz --others tests.npz old.npz --out copies.json

Two photos count as the same picture if the edges in their thumbnails (32 x 32, gray) have a correlation above 0.9, also
if one of them is mirrored. This is the rule of evaluation/detector/fetch.py. The program only stores thumbnails and names
and never shows a photo, so it can compare with photos of sealed test sets without opening them for anything else.
"""

import argparse
import json
import sys
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
SAME_PICTURE = 0.9


def thumb(jpeg: bytes) -> np.ndarray:
    way = cv2.IMREAD_REDUCED_GRAYSCALE_4 | cv2.IMREAD_IGNORE_ORIENTATION
    gray = cv2.imdecode(np.frombuffer(jpeg, np.uint8), way)
    if gray is None:
        return np.zeros((32, 32), np.uint8)
    return cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)


def thumbs(args) -> None:
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(args.workers) as pool:
        if args.photos:
            from data import Pack

            pack = Pack(args.photos)
            names = pack.table.id.tolist()
            found = list(pool.map(lambda i: thumb(pack.jpeg(i)), range(len(names))))
        else:
            names, found = [], []
            with (
                urllib.request.urlopen(args.tar) as stream,
                tarfile.open(fileobj=stream, mode="r|") as tar,
            ):
                for member in tar:
                    if member.isfile() and member.name.lower().endswith(
                        (".jpg", ".jpeg", ".png")
                    ):
                        names.append(Path(member.name).stem)
                        data = tar.extractfile(member).read()
                        found.append(pool.submit(thumb, data))
                        if len(found) > 256:  # photos that wait take memory
                            found[-256].result()
            found = [f.result() for f in found]
    np.savez(args.out, id=np.array(names), thumb=np.stack(found))
    print(len(names), "thumbnails", flush=True)


def edges(pictures, mirror: bool = False):
    """Rows whose product is the correlation of two pictures' edges, which flat skies share less."""
    import torch

    x = torch.from_numpy(pictures)
    x = x.cuda().half() if torch.cuda.is_available() else x.float()
    x = x.flip(2) if mirror else x
    x = torch.cat([x.diff(dim=1).flatten(1), x.diff(dim=2).flatten(1)], 1)
    return (x / x.float().norm(dim=1, keepdim=True).clamp(min=1e-3)).to(x.dtype)


def apart(args) -> None:
    import torch

    new = np.load(args.new)
    ids, mine = new["id"], new["thumb"]
    copies, since, every = {}, time.time(), []
    with torch.inference_mode():
        for path in args.others:
            other = np.load(path)
            right, names = edges(other["thumb"]).T, other["id"]
            for mirror in (False, True):
                for start in range(0, len(mine), 2048):
                    match = edges(mine[start : start + 2048], mirror) @ right
                    for i, j in (match > SAME_PICTURE).nonzero().tolist():
                        copies.setdefault(str(ids[start + i]), str(names[j]))
            every.append((path.stem, len(names), len(copies)))
            del right
        # In the list itself, the later one of two is left out.
        right = edges(mine)
        for mirror in (False, True):
            for start in range(0, len(mine), 2048):
                match = edges(mine[start : start + 2048], mirror) @ right.T
                for i, j in (match > SAME_PICTURE).nonzero().tolist():
                    if start + i > j:
                        copies.setdefault(str(ids[start + i]), str(ids[j]))
    print("others, their photos, copies so far:", every)
    print(f"{len(copies)} copies among {len(ids)} photos, {time.time() - since:.0f} s")
    args.out.write_text(json.dumps(copies))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    steps = {"thumbs": thumbs, "apart": apart}
    parser.add_argument("what", choices=steps)
    parser.add_argument("--photos", type=Path, help="written by gather.py")
    parser.add_argument("--tar", help="URL of a tar file")
    parser.add_argument("--new", type=Path)
    parser.add_argument("--others", type=Path, nargs="+", default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    steps[args.what](args)


if __name__ == "__main__":
    main()
