"""The large models that label the crops, and others to compare with, behind one interface: `predict(pictures, boxes)`."""

from pathlib import Path

import torch
import torch.nn.functional as F

IMAGENET = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def normalized(pictures: torch.Tensor) -> torch.Tensor:
    """8-bit [n, h, w, 3] to [n, 3, h, w]."""
    mean, sd = (torch.tensor(v, device=pictures.device) for v in IMAGENET)
    return ((pictures / 255 - mean) / sd).permute(0, 3, 1, 2)


def birefnet(name: str):
    from transformers import AutoModelForImageSegmentation

    model = AutoModelForImageSegmentation.from_pretrained(name, trust_remote_code=True)
    model = model.cuda().eval().half()

    @torch.inference_mode()
    def predict(pictures, boxes):
        # 16 GB hold no more than four pictures of 1024 pixels in the decoder
        some = normalized(pictures).half().split(4)
        return torch.cat([model(x)[-1].sigmoid()[:, 0] for x in some])

    return predict


def sam(name: str):
    from transformers import Sam2Model

    model = Sam2Model.from_pretrained(name).cuda().eval()

    @torch.inference_mode()
    def predict(pictures, boxes):
        size = pictures.shape[1]
        with torch.autocast("cuda", torch.bfloat16):
            found = model(
                pixel_values=normalized(pictures),
                input_boxes=(boxes * size)[:, None],
                multimask_output=False,
            )
        masks = found.pred_masks.float().flatten(0, 1)[:, :1]
        masks = F.interpolate(masks, (size, size), mode="bilinear")[:, 0]
        return masks.sigmoid()

    return predict


def onnx(path: Path):
    """An exported cutout model, or another one with the same input as ISNet, on the CPU or the GPU."""
    import numpy as np
    import onnxruntime

    if hasattr(onnxruntime, "preload_dlls"):  # finds CUDA from pip install "onnxruntime-gpu[cuda,cudnn]"
        onnxruntime.preload_dlls(directory="")
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    session = onnxruntime.InferenceSession(path, providers=providers)
    first = session.get_inputs()[0]
    ours = len(session.get_inputs()) == 2
    edgetam = "edgetam" in path.name  # normalized pictures, and boxes in pixels
    shifts = (0, 1) if ours else (0.5, 1)
    if edgetam or "birefnet" in path.name:
        shifts = [np.float32(v)[:, None, None] for v in IMAGENET]

    def predict(pictures, boxes):
        x = pictures.permute(0, 3, 1, 2).cpu().numpy().astype(np.float32) / 255
        x = ((x - shifts[0]) / shifts[1]).astype(np.float32)
        feeds = [{first.name: one[None]} for one in x]
        if ours:
            for feed, box in zip(feeds, boxes.cpu().numpy()):
                feed["box"] = box[None, None] * x.shape[2] if edgetam else box[None]
        found = [np.squeeze(session.run(None, feed)[0]) for feed in feeds]
        return torch.from_numpy(np.stack(found))

    return predict, first.shape[2]


def grown(masks: torch.Tensor, reach: int) -> torch.Tensor:
    return F.max_pool2d(masks[:, None], 2 * reach + 1, 1, reach)[:, 0]


def agreement(one: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
    one, other = one > 0.5, other > 0.5
    both = (one & other).flatten(1).sum(1)
    return both / (one | other).flatten(1).sum(1).clamp(min=1)


def fuse(edges: torch.Tensor, bird: torch.Tensor, least: float = 0.85):
    """`bird` says what belongs to the bird, and `edges` has the better edges. Returns the opacity, and their IoU after
    everything that is not near `bird` is removed from `edges`."""
    near = grown((bird > 0.5).float(), round(0.015 * bird.shape[-1]))
    clean = edges * near
    iou = agreement(clean, bird)
    return torch.where((iou >= least)[:, None, None], clean, bird), iou


def load(name: str):
    """A function for evaluate.py, the size of its input, and the name for its results."""
    if ".pt" in name:  # RUN/last.pt, or RUN/last.pt@0.1 with another level
        from model import LEVEL, predictor

        path, _, level = name.partition("@")
        predict, size = predictor(Path(path), float(level or LEVEL))
        path = Path(path)
        name = path.stem if path.stem != "last" else path.parent.name
        return predict, size, name + (f"@{level}" if level else "")
    if name.endswith(".onnx"):
        return *onnx(Path(name)), Path(name).stem
    if name == "birefnet-lite":
        return birefnet("ZhengPeng7/BiRefNet_lite"), 768, name
    if name.startswith("birefnet"):
        return birefnet("ZhengPeng7/BiRefNet" + name[8:]), 1024, name
    if name.startswith("sam"):
        return sam(f"facebook/sam2.1-hiera-{name[4:]}"), 1024, name
    if name.startswith("fused"):
        one, other = birefnet("ZhengPeng7/BiRefNet"), sam("facebook/sam2.1-hiera-large")
        return lambda p, b: fuse(one(p, b), other(p, b))[0], 1024, name
    raise SystemExit(f"unknown model {name}")
