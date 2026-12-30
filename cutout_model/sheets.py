"""Draw cutouts next to each other on dark, light and red ground, to look at their edges.

    python sheets.py photos --data DATA --out FILE.jpg --runs birefnet-lite small --ids ID [ID ...] [--zoom]
    python sheets.py labels --folder DIR --out FILE.jpg [--count 24]

`photos` draws the masks that evaluate.py --masks saved, a row per photo. With --zoom it shows the part of the outline
where the first two masks differ most, at the full size of the photo. `labels` draws training crops with their labels.
Colors along the edges are estimated with pymatting, as beaker does with its own method.
"""

import argparse
import io
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from pymatting import estimate_foreground_ml

GROUNDS = (np.array([25, 27, 32]), np.array([245, 244, 240]), np.array([196, 40, 40]))


def on(photo: np.ndarray, mask: np.ndarray) -> list[np.ndarray]:
    alpha = mask.astype(np.float64) / 255
    front = estimate_foreground_ml(photo.astype(np.float64) / 255, alpha) * 255
    alpha = alpha[..., None]
    return [(front * alpha + ground * (1 - alpha)).clip(0, 255).astype(np.uint8) for ground in GROUNDS]


def fitted(picture: np.ndarray, size: int, method=cv2.INTER_AREA) -> np.ndarray:
    scale = size / max(picture.shape[:2])
    how = method if scale < 1 else cv2.INTER_NEAREST
    small = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=how)
    cell = np.full((size, size, 3), 128, np.uint8)
    cell[: small.shape[0], : small.shape[1]] = small[:size, :size]
    return cell


def around(mask: np.ndarray, margin: float = 0.06) -> tuple[slice, slice]:
    rows, columns = (mask > 12).any(1).nonzero()[0], (mask > 12).any(0).nonzero()[0]
    if not len(rows):
        return slice(None), slice(None)
    room = int(margin * max(rows[-1] - rows[0], columns[-1] - columns[0])) + 2
    return (
        slice(max(rows[0] - room, 0), rows[-1] + room),
        slice(max(columns[0] - room, 0), columns[-1] + room),
    )


def of_photo(args, name: str) -> np.ndarray:
    folder = args.data / "dev" / "photos"
    photo = np.asarray(Image.open(next(folder.glob(f"{name}.*"))).convert("RGB"))
    masks = [cv2.imread(str(args.data / "runs" / r / "dev/masks" / f"{name}.png"), 0) for r in args.runs]
    if args.zoom:
        off = cv2.absdiff(masks[0], masks[1]).astype(np.float32)
        side = max(min(args.cell, *photo.shape[:2]) // args.zoom, 24)
        heat = cv2.blur(np.minimum(off, 128), (side, side))
        y, x = np.unravel_index(heat.argmax(), heat.shape)
        y = int(np.clip(y - side // 2, 0, photo.shape[0] - side))
        x = int(np.clip(x - side // 2, 0, photo.shape[1] - side))
        place = slice(y, y + side), slice(x, x + side)
    else:
        place = around(np.maximum.reduce(masks))
    cells = [fitted(photo[place], args.cell)]
    for mask in masks:
        cells += [fitted(picture[place], args.cell) for picture in on(photo, mask)]
    row = np.hstack(cells)
    cv2.putText(row, name, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 0), 1, cv2.LINE_AA)
    return row


def of_labels(args) -> list[np.ndarray]:
    from label import SOLID, UNKNOWN

    crops = pd.read_parquet(args.folder / "crops.parquet")
    rows = []
    paths = sorted(args.folder.glob("labels*.parquet"))
    table = pd.concat([pd.read_parquet(p).assign(file=p.with_suffix(".bin").name) for p in paths])
    table = crops.join(table.set_index("crop"), how="inner")
    if args.where:
        table = table.query(args.where)
    cells = []
    for row in table.sample(args.count, random_state=args.seed).to_dict("records"):
        with (args.folder / "crops.bin").open("rb") as file:
            file.seek(row["offset"])
            photo = np.asarray(Image.open(io.BytesIO(file.read(row["size"]))))
        with (args.folder / row["file"]).open("rb") as file:
            file.seek(row["at"])
            label = cv2.imdecode(np.frombuffer(file.read(row["length"]), np.uint8), 0)
        mask = (np.minimum(label, SOLID) * (255 / SOLID)).round().astype(np.uint8)
        mask[label == UNKNOWN] = 0
        red = on(photo, mask)[2]
        red[label == UNKNOWN] = (40, 200, 60)
        seen = photo.copy()
        x0, y0, x1, y1 = (row["box"] * 1024).astype(int)
        cv2.rectangle(seen, (x0, y0), (x1, y1), (255, 255, 0), 3)
        wide, high = row["view"][2:] - row["view"][:2]
        size = (1024, max(1024 * high // wide, 1)) if wide > high else (max(1024 * wide // high, 1), 1024)
        pair = [fitted(cv2.resize(p, size, interpolation=cv2.INTER_AREA), args.cell) for p in (seen, red)]
        text = f"{row['source'][:9]} {row['side']} a{row['agree']:.2f} s{row['sam']:.2f} u{row['unknown']:.2f}"
        cv2.putText(pair[0], text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 0), 1, cv2.LINE_AA)
        cells.append(np.hstack(pair))
    for k in range(0, len(cells), args.columns):
        some = cells[k : k + args.columns]
        rows.append(np.hstack(some + [np.zeros_like(cells[0])] * (args.columns - len(some))))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", choices=("photos", "labels"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", nargs="*")
    parser.add_argument("--ids", nargs="*")
    parser.add_argument("--zoom", type=int, default=0, help="show a detail, with pixels this many times larger")
    parser.add_argument("--where")
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cell", type=int, default=240)
    args = parser.parse_args()
    rows = of_labels(args) if args.what == "labels" else [of_photo(args, name) for name in args.ids]
    Image.fromarray(np.vstack(rows)).save(args.out, quality=88)


if __name__ == "__main__":
    main()
