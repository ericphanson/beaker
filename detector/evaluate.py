"""Score detectors on the test pack.

    python evaluate.py --data DIR --model NAME=PATH[@SIZE] ... --out results.json

PATH is a checkpoint from train.py, an ONNX file, `coco-medium` for the published COCO weights, or
`v1:CHECKPOINT` for beaker's first detector. SIZE is the input side in pixels, 576 by default.
"""

import argparse
import json
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import metrics
import numpy as np
import torch
from data import BIRD, CLASSES, Pack, decode
from model import COCO_BIRD, coco_model, load, normalise


class Detector:
    """Photos in, boxes out. The four ways of storing a model end in the same list of boxes."""

    def __init__(self, path: str, side: int):
        self.side, self.columns = side, [0, 1, 2, 3]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.session = None
        if path.endswith(".onnx"):
            import onnxruntime

            wanted = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            have = onnxruntime.get_available_providers()
            options = onnxruntime.SessionOptions()
            # The default is a thread per core of the machine, however few a container may use
            options.intra_op_num_threads = 8
            self.session = onnxruntime.InferenceSession(
                path, options, providers=[p for p in wanted if p in have]
            )
        elif path.startswith("coco-"):
            self.model, self.columns = (
                coco_model(path.removeprefix("coco-")),
                [COCO_BIRD],
            )
        elif path.startswith("v1:"):
            self.model = first_detector(Path(path.removeprefix("v1:")))
        else:
            self.model = load(Path(path))
        if self.session is None:
            self.model.to(self.device).eval()

    @torch.inference_mode()
    def __call__(self, photos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = normalise(torch.from_numpy(photos).to(self.device).permute(0, 3, 1, 2))
        if self.session:
            name = self.session.get_inputs()[0].name
            out = [self.session.run(None, {name: one[None].cpu().numpy()}) for one in x]
            boxes, logits, orient = (
                np.concatenate([o[k] for o in out]) for k in range(3)
            )
            boxes, logits, orient = map(torch.from_numpy, (boxes, logits, orient))
        else:
            with torch.autocast(
                self.device, torch.bfloat16, enabled=self.device == "cuda"
            ):
                out = self.model(x)
            boxes, logits, orient = (
                out[k].float() for k in ("pred_boxes", "pred_logits", "pred_orient")
            )
        return (
            boxes.cpu().numpy(),
            logits.sigmoid()[..., self.columns].cpu().numpy(),
            orient.cpu().numpy(),
        )


def first_detector(path: Path) -> torch.nn.Module:
    from rfdetr import RFDETRMedium

    saved = torch.load(path, map_location="cpu", weights_only=False)
    classes = saved["model"]["class_embed.bias"].shape[0]
    model = RFDETRMedium(num_queries=100, pretrain_weights=None).model.model
    model.reinitialize_detection_head(classes)
    model.load_state_dict(saved["model"])
    return model


def ahead(pool: ThreadPoolExecutor, work, items, depth: int = 16):
    """(item, work(item)) in order, with at most `depth` results waiting."""
    waiting = deque()
    for item in items:
        waiting.append((item, pool.submit(work, item)))
        if len(waiting) >= depth:
            done, result = waiting.popleft()
            yield done, result.result()
    for done, result in waiting:
        yield done, result.result()


def predict(
    detector: Detector, pack: Pack, rows, batch: int = 32, lowest: float = 0.05
) -> list[dict]:
    """Boxes in photo pixels, every class above `lowest`, at most 300 per photo."""

    def read(chunk) -> np.ndarray:
        side = (detector.side, detector.side)
        return np.stack(
            [
                cv2.resize(decode(pack.jpeg(i)), side, interpolation=cv2.INTER_AREA)
                for i in chunk
            ]
        )

    found = []
    chunks = [rows[k : k + batch] for k in range(0, len(rows), batch)]
    with ThreadPoolExecutor(8) as pool:
        for chunk, pixels in ahead(pool, read, chunks):
            boxes, scores, orient = detector(pixels)
            for i, b, s, o in zip(chunk, boxes, scores, orient, strict=True):
                height, width = pack.shape(i)
                query, column = np.nonzero(s >= lowest)
                best = np.argsort(-s[query, column])[:300]
                query, column = query[best], column[best]
                centre, size = b[query, :2], b[query, 2:]
                corners = np.concatenate([centre - size / 2, centre + size / 2], 1)
                # The network sees a square; its angles are turned back to the photo's shape.
                angles = np.arctan2(o[query, 1] * height, o[query, 0] * width)
                found.append(
                    {
                        "boxes": np.clip(corners, 0, 1)
                        * [width, height, width, height],
                        "scores": s[query, column],
                        "classes": column,
                        "angles": angles,
                        "labels": pack.labels(i),
                        "width": width,
                        "height": height,
                    }
                )
    return found


def report(photos: list[dict], sources: np.ndarray, thresholds: list[float]) -> dict:
    out = {"thresholds": thresholds}
    for source in dict.fromkeys(sources):
        chosen = [p for p, s in zip(photos, sources, strict=True) if s == source]
        birds = any((p["labels"].classes == BIRD).any() for p in chosen)
        out[source] = (
            metrics.bird_report(chosen, thresholds[BIRD])
            if birds
            else metrics.empty_report(chosen, thresholds[BIRD])
        )
        if source == "cub" and any((p["classes"] > 0).any() for p in chosen):
            out["cub parts"] = metrics.parts_report(chosen, thresholds)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--labels", default="test.parquet")
    parser.add_argument("--split", default="test")
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--limit", type=int, default=3000, help="photos per source")
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs=len(CLASSES),
        metavar=tuple(name.upper() for name in CLASSES),
        help="by default the best of each on the development photos",
    )
    parser.add_argument("--dev", default="train.parquet", help="labels to choose on")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pack = Pack(args.data / args.labels, args.split)
    rows = np.concatenate(
        [g.index.to_numpy()[: args.limit] for _, g in pack.table.groupby("source")]
    )
    sources = pack.table.source.to_numpy()[rows]
    results = json.loads(args.out.read_text()) if args.out.exists() else {}
    for spec in args.model:
        name, _, rest = spec.partition("=")
        path, _, side = rest.partition("@")
        started = time.time()
        detector = Detector(path, int(side or 576))
        thresholds = args.thresholds
        if thresholds is None:
            dev = Pack(args.data / args.dev, "dev")
            photos = predict(detector, dev, np.arange(len(dev)))
            thresholds = [
                metrics.best_threshold(photos, c) for c in range(len(CLASSES))
            ]
        results[name] = report(predict(detector, pack, rows), sources, thresholds)
        args.out.write_text(json.dumps(results, indent=1))
        print(
            name,
            f"{time.time() - started:.0f} s",
            json.dumps(results[name], indent=1),
            flush=True,
        )


if __name__ == "__main__":
    main()
