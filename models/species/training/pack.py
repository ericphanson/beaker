"""Download the selected photos, detect the main bird in each of them, and pack the crops into one file.

    python pack.py --photos photos.parquet --detector CHECKPOINT --out DIR --name crops

Writes NAME.bin (the concatenated JPEG files) and NAME.parquet (the rows of --photos, along with the position of the crop
in NAME.bin and the output of the detector). The crops are squares centered on the bounding box of the bird, and scaled
to SIDE pixels. On each side, we add a margin of MARGIN, as a fraction of the longer side of the box. This is more than
beaker uses, to leave room for random crops during training. Areas outside the photo are filled with gray.

The worker processes download, decode, crop and save the photos, and the main process runs the detector on the GPU. This
script needs the Python environment of ../../../archive/detector_v2. An RTX 4090 with 16 CPU cores processes about 600 photos per second.
Without a GPU, the detector runs on the CPU, which is only practical for a few thousand photos.
"""

import argparse
import asyncio
import ctypes
import mmap
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import aiohttp
import cv2
import numpy as np
import pandas as pd

SIDE, MARGIN = 384, 0.25
GREY = (124, 116, 104)  # the mean color of ImageNet, as RGB
URL = "https://inaturalist-open-data.s3.amazonaws.com/photos/{}/large.{}"
LEAST_SCORE = 0.4
LOOK, BATCH = 576, 64  # input size of the detector, and photos per batch


async def fetch(
    http: aiohttp.ClientSession, gate: asyncio.Semaphore, url: str
) -> bytes | None:
    for attempt in range(4):
        try:
            async with gate, http.get(url) as response:
                if response.status in (403, 404):
                    return None
                response.raise_for_status()
                return await response.read()
        except (aiohttp.ClientError, TimeoutError):
            await asyncio.sleep(2**attempt)
    return None


async def fetch_all(urls: list[str]) -> list[bytes | None]:
    gate = asyncio.Semaphore(16)
    headers = {"User-Agent": "beaker-tools/0.1"}
    timeout = aiohttp.ClientTimeout(total=60)
    async with aiohttp.ClientSession(headers=headers, timeout=timeout) as http:
        return await asyncio.gather(*(fetch(http, gate, url) for url in urls))


def square(photo: np.ndarray, box: np.ndarray, margin: float, side: int) -> np.ndarray:
    """Crops the box with a margin, as a square of `side` pixels. Areas outside the photo are gray."""
    centre = (box[:2] + box[2:]) / 2
    half = max(box[2:] - box[:2]) * (0.5 + margin)
    x0, y0 = np.floor(centre - half).astype(int)
    size = max(1, round(2 * half))
    height, width = photo.shape[:2]
    inside = photo[
        max(0, y0) : min(height, y0 + size), max(0, x0) : min(width, x0 + size)
    ]
    top, left = max(0, -y0), max(0, -x0)
    bottom, right = size - top - inside.shape[0], size - left - inside.shape[1]
    whole = cv2.copyMakeBorder(
        inside, top, bottom, left, right, cv2.BORDER_CONSTANT, value=GREY
    )
    way = cv2.INTER_AREA if size > side else cv2.INTER_CUBIC
    return cv2.resize(whole, (side, side), interpolation=way)


def main_bird(boxes: np.ndarray, scores: np.ndarray) -> tuple[int, int, float]:
    """The index of the main bird, the number of birds, and the area of the largest other bird relative to the main one."""
    sure = np.flatnonzero(scores >= LEAST_SCORE)
    if len(sure) == 0:
        return -1, 0, 0.0
    area = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(1)
    order = sure[np.argsort(-(scores * np.sqrt(area))[sure])]
    others = area[order[1:]].max() if len(order) > 1 else 0.0
    return int(order[0]), len(order), float(others / max(area[order[0]], 1e-9))


def worker(
    k: int, photos: pd.DataFrame, slot: np.ndarray, path: Path, shared: dict
) -> None:
    cv2.setNumThreads(1)
    file = os.open(path, os.O_WRONLY)
    while True:
        with shared["next"].get_lock():
            start = shared["next"].value
            shared["next"].value += BATCH
        if start >= len(photos):
            break
        rows = photos.iloc[start : start + BATCH]
        urls = [
            URL.format(p, e) for p, e in zip(rows.photo, rows.extension, strict=True)
        ]
        images, found = [], []
        for i, data in enumerate(asyncio.run(fetch_all(urls))):
            image = None
            if data:
                image = cv2.imdecode(
                    np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR_RGB
                )
            images.append(image)
            slot[i] = 0
            if image is not None:
                slot[i] = cv2.resize(image, (LOOK, LOOK), interpolation=cv2.INTER_AREA)
        shared["ask"].put((k, len(rows)))
        boxes, scores = shared["answer"][k].get()
        for i, image in enumerate(images):
            row = {"row": start + i, "seen": image is not None, "birds": 0}
            if image is not None:
                height, width = image.shape[:2]
                own = boxes[i] * [width, height, width, height]
                best, row["birds"], row["next_area"] = main_bird(own, scores[i])
                row |= {"seen_width": width, "seen_height": height}
                if best >= 0:
                    crop = square(image, own[best], MARGIN, SIDE)
                    jpeg = cv2.imencode(
                        ".jpg", crop[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90]
                    )[1].tobytes()
                    with shared["end"].get_lock():
                        row["offset"] = shared["end"].value
                        shared["end"].value += len(jpeg)
                    os.pwrite(file, jpeg, row["offset"])
                    row |= {"size": len(jpeg), "score": float(scores[i, best])}
                    row |= dict(
                        zip(
                            ("x0", "y0", "x1", "y1"), map(float, own[best]), strict=True
                        )
                    )
            found.append(row)
        shared["done"].put(found)
    shared["ask"].put(None)


def detect(checkpoint: Path, slots: np.ndarray, shared: dict, workers: int) -> None:
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "archive" / "detector_v2"))
    from model import load, normalise

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load(checkpoint).to(device).eval()
    model.export()
    while workers:
        asked = shared["ask"].get()
        if asked is None:
            workers -= 1
            continue
        k, count = asked
        half = torch.autocast(device, torch.bfloat16, enabled=device == "cuda")
        with torch.inference_mode(), half:
            pixels = torch.from_numpy(slots[k, :count]).to(device).permute(0, 3, 1, 2)
            boxes, logits, _ = model(normalise(pixels))
            scores, best = logits[..., 0].float().sigmoid().topk(20, dim=1)
            boxes = boxes.float().gather(1, best[..., None].expand(-1, -1, 4))
            boxes = torch.cat(
                [
                    boxes[..., :2] - boxes[..., 2:] / 2,
                    boxes[..., :2] + boxes[..., 2:] / 2,
                ],
                -1,
            ).clamp(0, 1)
        shared["answer"][k].put((boxes.cpu().numpy(), scores.cpu().numpy()))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name", default="crops")
    parser.add_argument("--workers", type=int, default=40)
    parser.add_argument(
        "--limit", type=int, help="only process this many photos, for a quick test"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    photos = pd.read_parquet(args.photos).head(args.limit)
    path = args.out / f"{args.name}.bin"
    path.write_bytes(b"")
    shape = (args.workers, BATCH, LOOK, LOOK, 3)
    memory = mmap.mmap(-1, int(np.prod(shape)))
    slots = np.frombuffer(memory, np.uint8).reshape(shape)
    context = get_context("fork")
    shared = {
        "next": context.Value(ctypes.c_longlong, 0),
        "end": context.Value(ctypes.c_longlong, 0),
        "ask": context.Queue(),
        "answer": [context.Queue() for _ in range(args.workers)],
        "done": context.Queue(),
    }
    people = [
        context.Process(
            target=worker, args=(k, photos, slots[k], path, shared), daemon=True
        )
        for k in range(args.workers)
    ]
    for person in people:
        person.start()

    from threading import Thread

    gpu = Thread(
        target=detect, args=(args.detector, slots, shared, args.workers), daemon=True
    )
    gpu.start()

    def table() -> pd.DataFrame:
        done = pd.DataFrame(rows).set_index("row").sort_index()
        return photos.reset_index(drop=True).join(done, how="inner")

    rows, started, told = [], time.time(), 0
    while len(rows) < len(photos):
        rows += shared["done"].get(timeout=600)
        if len(rows) - told >= 40000 or len(rows) == len(photos):
            told = len(rows)
            speed = told / (time.time() - started)
            print(f"{told} of {len(photos)}, {speed:.0f} photos/s", flush=True)
            # So that you can start to train before the rest is ready.
            table().to_parquet(args.out / f"{args.name}.tmp")
            (args.out / f"{args.name}.tmp").rename(args.out / f"{args.name}.parquet")
    table = table()
    print(
        f"gone {(~table.seen).mean():.2%}, no bird {(table.seen & (table.birds == 0)).mean():.2%}, "
        f"several birds {(table.birds > 1).mean():.2%}, {path.stat().st_size / 1e9:.1f} GB"
    )


if __name__ == "__main__":
    main()
