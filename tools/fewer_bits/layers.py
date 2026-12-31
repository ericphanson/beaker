"""Measures the effect of rounding one layer at a time, because the predictions of quantize.py can be several times too large or too small.

    python layers.py MODEL.onnx ROUNDED.onnx PHOTOS --out FACTORS.json [--count 60]

It is for the detector. ROUNDED.onnx comes from quantize.py, with ROUNDED.json next to it. The result has a factor for each layer: how
much more or less effect the next run of quantize.py may allow it, so that the effect that we measure is the same for all weights."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import torch
from collect import GPU
from graph import Net
from photos import detect


def corners(boxes):
    return np.concatenate(
        [boxes[:, :2] - boxes[:, 2:] / 2, boxes[:, :2] + boxes[:, 2:] / 2], 1
    )


def overlap(a, b):
    """The IoU of each box of a with each one of b."""
    a, b = corners(a)[:, None], corners(b)[None]
    shared = np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])
    shared = shared.clip(0).prod(-1)
    sizes = [(v[..., 2:] - v[..., :2]).prod(-1) for v in (a, b)]
    return shared / (sizes[0] + sizes[1] - shared + 1e-12)


def effect(exact, ours) -> float:
    """How much the outputs for a photo differ, in the nats of `pull` in collect.py. The detector may list its boxes in another order, so
    each one with a score of 0.1 or more is compared with the one that is most like it."""

    def scores(outputs):
        return (1 / (1 + np.exp(-outputs[1][0, :, :4]))).clip(1e-4, 1 - 1e-4)

    a, b = scores(exact), scores(ours)
    some = np.flatnonzero(a.max(1) > 0.1)
    alike = overlap(exact[0][0][some], ours[0][0])
    twins = (alike - 0.5 * abs(a[some][:, None] - b[None]).sum(-1)).argmax(1)
    a, b = a[some], b[twins]
    (box, turn, pose), (box_2, turn_2, pose_2) = (
        [outputs[k][0][rows] for k in (0, 2, 3)]
        for outputs, rows in ((exact, some), (ours, twins))
    )
    moved = ((box - box_2) / (0.05 * box[:, [2, 3, 2, 3]].clip(0.01))).clip(-3, 3)
    turned = (turn - turn_2) / 0.1

    def apart(p, q):
        return p * np.log((p + 1e-6) / (q + 1e-6))

    return float(
        (a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))).sum()
        + (a.max(1)[:, None] * moved**2).sum() / 2
        + (a[:, :2].max(1)[:, None] * turned**2).sum() / 2
        + (a[:, :1] * apart(pose, pose_2)).sum()
        + apart(exact[4], ours[4]).sum()
    )


def answers(net: Net, photo: dict) -> list[np.ndarray]:
    return [output.cpu().numpy() for output in net(photo)]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model", type=Path)
    parser.add_argument("rounded", type=Path)
    parser.add_argument("photos", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=60)
    args = parser.parse_args()
    net, rounded = (Net(onnx.load(f), GPU) for f in (args.model, args.rounded))
    report = json.loads(args.rounded.with_suffix(".json").read_text())
    photos = [
        {name: value.to(GPU) for name, value in feeds.items()}
        for feeds, _ in zip(detect(args.photos), range(args.count))
    ]
    factors = {}
    with torch.no_grad():
        weights = rounded.values_of(report)
        exact = [answers(net, photo) for photo in photos]
        for name, layer in report.items():
            old, net.weights[name] = net.weights[name], weights[name]
            now = (answers(net, photo) for photo in photos)
            measured = np.mean([effect(a, b) for a, b in zip(exact, now)])
            net.weights[name] = old
            predicted, factors[name] = layer["effect"], 1.0
            if predicted > 0.002:  # below, it is too small to measure
                ratio = predicted / max(measured, 1e-4)
                # Toward 1, because the measurement has an error too
                factors[name] = round(float(np.clip(ratio**0.85, 0.2, 8)), 4)
            print(
                f"{name}: predicted {predicted:.5f}, measured {measured:.5f}",
                flush=True,
            )
    args.out.write_text(json.dumps(factors, indent=1) + "\n")


if __name__ == "__main__":
    main()
