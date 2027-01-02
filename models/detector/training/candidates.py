"""Export untrained candidates for a smaller detector to ONNX, to measure their speed before anything is trained.

    python candidates.py --dfine D-FINE --out DIR [--only NAME ...]

An untrained network is as fast as a trained one. D-FINE is a clone of https://github.com/Peterande/D-FINE (Apache 2.0).
`speed.mjs` and `speed.py` measure the files. Each one is saved with 8-bit weights, as `tools/fewer_bits/quantize.py` stores them without statistics.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import timm
import torch
import torch.nn.functional as F
from torch import nn

CLASSES, POSES, PLACES = 4, 6, 10
QUANTIZE = Path(__file__).resolve().parents[3] / "tools/fewer_bits/quantize.py"


def conv(wide: int, out: int, side: int = 1, groups: int = 1, stride: int = 1):
    return nn.Sequential(
        nn.Conv2d(wide, out, side, stride, side // 2, groups=groups, bias=False),
        nn.BatchNorm2d(out),
        nn.ReLU(),
    )


class Mix(nn.Module):
    """A depthwise convolution and two pointwise ones, with a shortcut."""

    def __init__(self, width: int):
        super().__init__()
        self.body = nn.Sequential(
            conv(width, width, 3, width),
            conv(width, 2 * width),
            nn.Conv2d(2 * width, width, 1, bias=False),
            nn.BatchNorm2d(width),
        )

    def forward(self, x):
        return x + self.body(x)


class Dense(nn.Module):
    """A convolutional encoder, a feature pyramid down and up, and an answer for every cell of each level."""

    def __init__(self, encoder: str, width: int, levels: tuple[int, ...], depth: int):
        super().__init__()
        self.levels = levels
        self.encoder = timm.create_model(encoder, features_only=True)
        strides = self.encoder.feature_info.reduction()
        self.taken = [strides.index(s) for s in sorted({*levels, 8, 16, 32})]
        channels = [self.encoder.feature_info.channels()[k] for k in self.taken]
        self.narrow = nn.ModuleList(conv(c, width) for c in channels)
        self.down = nn.ModuleList(
            nn.Sequential(*(Mix(width) for _ in range(depth))) for _ in channels
        )
        self.reduce = nn.ModuleList(conv(width, width, 3, width, 2) for _ in levels[1:])
        self.up = nn.ModuleList(Mix(width) for _ in levels[1:])
        self.answer = nn.ModuleList(
            nn.Conv2d(width, CLASSES + 4 + 2 + POSES, 1) for _ in levels
        )
        self.habitat = nn.Linear(width, PLACES)

    def forward(self, photo):
        found = self.encoder(photo)
        maps = [n(found[k]) for n, k in zip(self.narrow, self.taken, strict=True)]
        x = self.down[-1](maps[-1])
        habitat = self.habitat(x.mean((2, 3))).softmax(-1)
        pyramid = [x]
        for level in range(len(maps) - 2, -1, -1):
            x = F.interpolate(x, scale_factor=2.0, mode="nearest")
            x = self.down[level](x + maps[level])
            pyramid.insert(0, x)
        pyramid = pyramid[: len(self.levels)]
        for k, (reduce, up) in enumerate(zip(self.reduce, self.up, strict=True), 1):
            pyramid[k] = up(pyramid[k] + reduce(pyramid[k - 1]))
        cells = [a(p).flatten(2) for a, p in zip(self.answer, pyramid, strict=True)]
        cells = torch.cat(cells, 2).transpose(1, 2)
        logits, boxes, directions, pose = cells.split([CLASSES, 4, 2, POSES], -1)
        return boxes.relu(), logits, directions, pose.softmax(-1), habitat


class Parts(nn.Module):
    """A second stage: head, eyes, beak, directions and pose in the close-up of one bird."""

    def __init__(self, encoder: str, width: int = 64):
        super().__init__()
        self.net = Dense(encoder, width, (4, 8, 16), 1)

    def forward(self, crop):
        return self.net(crop)


class Dfine(nn.Module):
    """D-FINE as in its own repository, with our classes and a direction for each query."""

    def __init__(self, clone: Path, config: str, side: int, **changes):
        super().__init__()
        sys.path.insert(0, str(clone))
        os.chdir(clone)
        from src.core import YAMLConfig

        settings = {"eval_spatial_size": [side, side], "num_classes": CLASSES}
        cfg = YAMLConfig(f"configs/dfine/{config}.yml", **settings, **changes)
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
        self.net = cfg.model.deploy()

    def forward(self, photo):
        out = self.net(photo)
        return out["pred_boxes"], out["pred_logits"]


def eight(clone, side):
    """D-FINE-N with a third level at stride 8, which it needs for small birds."""
    return Dfine(
        clone,
        "dfine_hgnetv2_n_coco",
        side,
        HGNetv2={
            "name": "B0",
            "return_idx": [1, 2, 3],
            "use_lab": True,
            "freeze_at": -1,
            "freeze_norm": False,
        },
        HybridEncoder={
            "in_channels": [256, 512, 1024],
            "feat_strides": [8, 16, 32],
            "hidden_dim": 128,
            "use_encoder_idx": [2],
            "dim_feedforward": 512,
            "expansion": 0.34,
            "depth_mult": 0.5,
        },
        DFINETransformer={
            "feat_channels": [128, 128, 128],
            "feat_strides": [8, 16, 32],
            "hidden_dim": 128,
            "dim_feedforward": 512,
            "num_levels": 3,
            "num_layers": 3,
            "eval_idx": -1,
            "num_points": [3, 6, 3],
        },
    )


def rfdetr(size):
    import rfdetr

    model = getattr(rfdetr, f"RFDETR{size}")().model.model.cpu().eval()
    model.export()
    return model


def lwdetr():
    from transformers import LwDetrConfig, LwDetrForObjectDetection

    model = LwDetrForObjectDetection(
        LwDetrConfig.from_pretrained("AnnaZhang/lwdetr_tiny_60e_coco")
    )

    class Outputs(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, photo):
            out = self.model(pixel_values=photo)
            return out.pred_boxes, out.logits

    return Outputs()


def candidates(clone: Path) -> dict:
    n, s = "dfine_hgnetv2_n_coco", "dfine_hgnetv2_s_coco"
    all_ = {}
    for side in (640, 768, 896):
        all_[f"dfine-n-{side}"] = (lambda side=side: Dfine(clone, n, side), side)
        all_[f"dfine-n8-{side}"] = (lambda side=side: eight(clone, side), side)
    for side in (512, 576, 640, 704, 768):
        all_[f"dfine-s-{side}"] = (lambda side=side: Dfine(clone, s, side), side)
    for size, side in (("Nano", 384), ("Small", 512), ("Medium", 576)):
        name = f"rfdetr-{size.lower()}-{side}"
        all_[name] = (lambda size=size: rfdetr(size), side)
    all_["lwdetr-tiny-640"] = (lwdetr, 640)
    for encoder, short in (
        ("hgnetv2_b0", "b0"),
        ("hgnetv2_b1", "b1"),
        ("hgnetv2_b2", "b2"),
        ("mobilenetv4_conv_small", "m4s"),
        ("mobilenetv4_conv_medium", "m4m"),
    ):
        for side in (640, 768, 896, 1024):
            for levels in ((4, 8, 16, 32), (8, 16, 32)):
                make = lambda e=encoder, l=levels: Dense(e, 96, l, 2)  # noqa: E731, E741
                all_[f"dense-{short}-s{levels[0]}-{side}"] = (make, side)
    for encoder, short in (("hgnetv2_b0", "b0"), ("mobilenetv4_conv_small", "m4s")):
        for side in (192, 256):
            all_[f"parts-{short}-{side}"] = (lambda e=encoder: Parts(e), side)
    return all_


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dfine", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    args.dfine, args.out = args.dfine.resolve(), args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, (make, side) in candidates(args.dfine).items():
        if args.only and not any(name.startswith(o) for o in args.only):
            continue
        path, full = args.out / f"{name}.onnx", args.out / f"{name}.full"
        if path.exists():
            continue
        try:
            network = make().eval()
            weights = sum(p.numel() for p in network.parameters()) / 1e6
            with torch.inference_mode():
                torch.onnx.export(
                    network,
                    (torch.rand(1, 3, side, side),),
                    full,
                    input_names=["photo"],
                    opset_version=17,
                    dynamo=False,
                )
            subprocess.run(
                [sys.executable, QUANTIZE, full, "--out", path],
                check=True,
                capture_output=True,
            )
            full.unlink()
            print(
                f"{name} {weights:.1f} M weights {path.stat().st_size / 1e6:.1f} MB",
                flush=True,
            )
        except Exception as error:  # noqa: BLE001 - go on with the others
            print(
                f"{name} failed: {type(error).__name__} {str(error)[:300]}", flush=True
            )


if __name__ == "__main__":
    main()
