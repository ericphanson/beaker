# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.2", "onnxruntime-gpu==1.32.0", "opencv-python-headless==4.13.0.92", "scipy==1.18.0"]
# ///
"""Compares files of the cutout model or the quality model with the first one.

    uv run small_models.py cutouts VIEWS.npz NAME=FILE.onnx...    # writes the rows of cutouts.csv
    uv run small_models.py quality PHOTOS.npy NAME=FILE.onnx...   # writes the rows of quality.csv

VIEWS.npz has 700 birds of the validation photos of models/cutout/evaluation as the model gets them: `photo` [n, 768, 768, 3], `box` [n, 4], and
`label` [n, 768, 768], which is 1 on the bird, 0 beside it, and 2 where the label doesn't decide. PHOTOS.npy has 5,378 validation photos of
the detector, [n, 224, 224, 3]. The second name is the released file, which the IoU is compared to."""

import argparse
import csv
import sys

import cv2
import numpy as np
import onnxruntime
from scipy.stats import spearmanr

DRAWS = 1000
RIM = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))


def opened(files: list[str]) -> dict[str, onnxruntime.InferenceSession]:
    onnxruntime.preload_dlls()
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    pairs = (file.split("=", 1) for file in files)
    return {n: onnxruntime.InferenceSession(f, providers=providers) for n, f in pairs}


def pixels(photo: np.ndarray) -> np.ndarray:
    return (photo.astype(np.float32) / 255).transpose(2, 0, 1)[None]


def cutouts(path: str, files: list[str]):
    data, runs = np.load(path), opened(files)
    photos, boxes, labels = (data[name] for name in ("photo", "box", "label"))
    # For each file and view: IoU, error along the edge of the bird, and two distances from the first file
    values = np.full((len(runs), 4, len(photos)), np.nan)
    for k, (photo, box, label) in enumerate(zip(photos, boxes, labels)):
        bird, known = (label == 1).astype(np.uint8), label < 2
        rim = (cv2.dilate(bird, RIM) != cv2.erode(bird, RIM)) & known
        first = None
        for m, run in enumerate(runs.values()):
            opacity = run.run(None, {"image": pixels(photo), "box": box[None]})[0][0, 0]
            first = opacity if first is None else first
            ours, apart = (opacity > 0.5) & known, abs(opacity - first)
            values[m, 0, k] = 100 * (ours & (bird == 1)).sum() / max((ours | (bird == 1)).sum(), 1)  # fmt: skip
            if rim.any():
                values[m, 1, k] = 100 * abs(opacity - bird)[rim].mean()
            values[m, 2:, k] = 255 * apart.mean(), 100 * (apart > 0.25).mean()
    draws = np.random.default_rng(0).integers(0, len(photos), (DRAWS, len(photos)))
    yield ["name", "iou", "iou_change", "low", "high", "edge", "edge_change", "edge_low", "edge_high", "mean_change_of_255", "percent_of_pixels_changed_by_a_quarter"]  # fmt: skip
    for name, own in zip(runs, values):
        row = [name]
        for mine, released in zip(own[:2], values[1][:2]):
            change = mine - released
            low, high = np.percentile(np.nanmean(change[draws], 1), [2.5, 97.5])
            row.append(f"{np.nanmean(mine):.2f}")
            row += [f"{value:+.3f}" for value in (np.nanmean(change), low, high)]
        yield row + [f"{value:.3f}" for value in own[2:].mean(1)]


def worse(photo: np.ndarray, rng) -> np.ndarray:
    """The photo out of focus, compressed, noisy, or too bright or dark."""
    kind = rng.integers(0, 4)
    if kind == 0:
        return cv2.GaussianBlur(photo, (0, 0), float(rng.uniform(0.6, 4)))
    if kind == 1:
        how = [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(5, 50))]
        return cv2.imdecode(cv2.imencode(".jpg", photo[..., ::-1], how)[1], 1)[..., ::-1]  # fmt: skip
    if kind == 2:
        noise = rng.normal(0, rng.uniform(4, 25), photo.shape)
        return (photo + noise).clip(0, 255).astype(np.uint8)
    return (255 * (photo / 255.0) ** rng.uniform(0.4, 2.5)).astype(np.uint8)


def quality(path: str, files: list[str]):
    photos, rng = np.load(path), np.random.default_rng(0)
    groups = photos, [worse(photo, rng) for photo in photos]
    yield ["name", "mean_difference", "p99", "rank_correlation", "worse_mean_difference", "worse_p99", "worse_rank_correlation"]  # fmt: skip
    first = None
    for name, run in opened(files).items():
        scores = [[run.run(None, {"input": pixels(p)})[0].item() for p in group] for group in groups]  # fmt: skip
        first = scores if first is None else first
        row = [name]
        for ours, theirs in zip(np.array(scores), np.array(first)):
            apart = abs(ours - theirs)
            row += [f"{apart.mean():.3f}", f"{np.percentile(apart, 99):.2f}"]
            row.append(f"{spearmanr(ours, theirs).statistic:.5f}")
        yield row


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("kind", choices=["cutouts", "quality"])
    parser.add_argument("photos")
    parser.add_argument("files", nargs="+", metavar="NAME=FILE.onnx")
    args = parser.parse_args()
    compare = cutouts if args.kind == "cutouts" else quality
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerows(compare(args.photos, args.files))


if __name__ == "__main__":
    main()
