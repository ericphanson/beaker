"""The models that models.py compares, on a GPU. models.sh downloads them.

A name is NAME[@SIDE][:OPTION...], for example `isnet@512` or `edgetam:head`. SIDE is the size of the input in pixels.
The options of the models that take a box:
  head   also mark the head of the bird with a point
  multi  ask for three masks, and use the one that the model rates highest
"""

import importlib
import os
import sys
import types
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch.nn.functional import interpolate

ROOT = Path(os.environ.get("MODELS", "m"))
IMAGENET = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
HALF = (0.5,) * 3, (0.5,) * 3
SHIFTED = (0.5,) * 3, (1.0,) * 3
PLAIN = (0.0,) * 3, (1.0,) * 3
COCO_BIRD = 14  # of 80 classes


def normalized(pictures: torch.Tensor, norm) -> torch.Tensor:
    mean, sd = (torch.tensor(v, device=pictures.device).view(3, 1, 1) for v in norm)
    return (pictures.permute(0, 3, 1, 2).float() / 255 - mean) / sd


def flexible(graph: onnx.GraphProto, side: int):
    """Lets U²-Net and ISNet run at any size: they enlarge maps to fixed sizes, always to join them with others."""
    users = {}
    for node in graph.node:
        for name in node.input:
            users.setdefault(name, []).append(node)
    source = graph.input[0].name
    added = {}
    for number, node in enumerate(list(graph.node)):
        if node.op_type != "Resize" or len(node.input) < 4:
            continue
        partner = source  # the masks are enlarged to the input
        for user in users.get(node.output[0], []):
            others = [v for v in user.input if v != node.output[0]]
            if user.op_type == "Concat" and len(user.input) == 2 and others:
                partner = others[0]
        make, tag = onnx.helper.make_node, f"flexible_{number}"
        ends = [make("Shape", [node.input[0]], [f"{tag}_a"], start=0, end=2)]
        ends += [make("Shape", [partner], [f"{tag}_b"], start=2, end=4)]
        ends += [make("Concat", [f"{tag}_a", f"{tag}_b"], [f"{tag}_size"], axis=0)]
        node.input[3] = f"{tag}_size"
        added[node.output[0]] = ends
    nodes = []
    for node in graph.node:
        nodes += added.get(node.output[0], []) + [node]
    del graph.node[:], graph.value_info[:]
    graph.node.extend(nodes)
    for value in (*graph.input, *graph.output):
        for axis in value.type.tensor_type.shape.dim[2:]:
            axis.dim_value = side
    del graph.output[1:]


def session(name: str, side: int | None = None, onnx_side: int | None = None):
    path = str(ROOT / f"{name}.onnx")
    if side != onnx_side:
        model = onnx.load(path)
        flexible(model.graph, side)
        if model.opset_import[0].version < 15:
            model = onnx.version_converter.convert_version(model, 17)
        path = str(ROOT / f"{name}-{side}.onnx")
        onnx.save(model, path)
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = 2
    return ort.InferenceSession(path, options, ["CUDAExecutionProvider"])


class Whole:
    """One opacity for the whole picture: background removal."""

    pad, batch = False, 1

    def __init__(self, name: str, side: int, own: int | None, norm, logits=False):
        self.run = session(name, side, own)
        self.side, self.norm, self.logits = side, norm, logits

    def __call__(self, pictures, hints):
        inputs = self.run.get_inputs()[0]
        kind = np.float16 if "float16" in inputs.type else np.float32
        for picture in normalized(pictures, self.norm).cpu().numpy().astype(kind):
            out = np.squeeze(self.run.run(None, {inputs.name: picture[None]})[0])
            out = out.astype(np.float32)
            yield 1 / (1 + np.exp(-out)) if self.logits else out


class BiRefNet:
    pad, batch = False, 4

    def __init__(self, name: str, side: int):
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file

        folder = Path(snapshot_download(f"ZhengPeng7/{name}"))
        # Its own code, without the loader of transformers
        package = types.ModuleType(
            "birefnet_" + name.replace("-", "_").replace(".", "_")
        )
        package.__path__ = [str(folder)]
        sys.modules[package.__name__] = package
        code = importlib.import_module(package.__name__ + ".birefnet")
        self.net = code.BiRefNet(bb_pretrained=False)
        state = load_file(folder / "model.safetensors")
        missing = self.net.load_state_dict(state, strict=False)
        assert not missing.missing_keys, missing.missing_keys[:5]
        self.net = self.net.cuda().eval().half()
        self.side = side
        self.batch = 4 if side <= 1024 else 1

    @torch.inference_mode()
    def __call__(self, pictures, hints):
        out = self.net(normalized(pictures, IMAGENET).half())[-1]
        return out[:, 0].float().sigmoid().cpu().numpy()


def boxes_of(hints, side: int) -> torch.Tensor:
    return torch.tensor([hint["box"] for hint in hints]).cuda()[:, None].float() * side


def points_of(hints, side: int):
    """A point for each picture. The label -10 stands for no point."""
    places = [hint["head"] or (0, 0) for hint in hints]
    labels = [1 if hint["head"] else -10 for hint in hints]
    points = torch.tensor(places).cuda()[:, None, None].float() * side
    return points, torch.tensor(labels).cuda()[:, None, None]


class Sam:
    """SAM 2.1 and EdgeTAM"""

    pad, batch = False, 8

    def __init__(self, repository: str, kind: str, side: int, options: list[str]):
        import transformers

        kind = getattr(transformers, kind)
        config = kind.config_class.from_pretrained(repository)
        config.prompt_encoder_config.image_size = self.side = side
        sizes = [[side // stride] * 2 for stride in (4, 8, 16)]
        config.vision_config.backbone_feature_sizes = sizes
        net = kind.from_pretrained(repository, config=config)
        self.net, self.options = net.cuda().eval(), options

    @torch.inference_mode()
    def __call__(self, pictures, hints):
        more = {}
        if "head" in self.options:
            points, labels = points_of(hints, self.side)
            more = dict(input_points=points, input_labels=labels)
        out = self.net(
            pixel_values=normalized(pictures, IMAGENET),
            input_boxes=boxes_of(hints, self.side),
            multimask_output="multi" in self.options,
            **more,
        )
        best = out.iou_scores[:, 0].argmax(-1)
        masks = out.pred_masks[torch.arange(len(best)), 0, best]
        return masks.float().sigmoid().cpu().numpy()


class SamOnnx:
    """MobileSAM, SlimSAM and SAM 3. A box is a pair of points with the labels 2 and 3."""

    batch = 1

    def __init__(self, encoder: str, decoder: str, side: int, pad: bool, norm, options):
        self.encoder, self.decoder = session(encoder), session(decoder)
        self.side, self.pad, self.norm, self.options = side, pad, norm, options

    def __call__(self, pictures, hints):
        for picture, hint in zip(normalized(pictures, self.norm).cpu().numpy(), hints):
            names = [out.name for out in self.encoder.get_outputs()]
            some = dict(
                zip(names, self.encoder.run(None, {"pixel_values": picture[None]}))
            )
            wanted = [value.name for value in self.decoder.get_inputs()]
            box = np.float32(hint["box"]) * self.side
            head = hint["head"] if "head" in self.options else None
            points = [np.float32(head) * self.side] if head else []
            labels = [1] if head else []
            if "input_boxes" in wanted:
                some["input_boxes"] = box[None, None]
            else:
                points, labels = [box[:2], box[2:], *points], [2, 3, *labels]
            some["input_points"] = np.float32(points).reshape(1, 1, -1, 2)
            some["input_labels"] = np.int64(labels).reshape(1, 1, -1)
            names = [out.name for out in self.decoder.get_outputs()]
            out = self.decoder.run(None, {name: some[name] for name in wanted})
            out = dict(zip(names, out))
            masks = out["pred_masks"].reshape(-1, *out["pred_masks"].shape[-2:])
            logits = masks[out["iou_scores"].argmax()].astype(np.float32)
            yield 1 / (1 + np.exp(-logits))


class EfficientSam:
    pad, batch, side = False, 4, 1024

    def __init__(self, size: str, options: list[str]):
        sys.path.insert(0, "EfficientSAM")
        from efficient_sam.efficient_sam import build_efficient_sam

        dims = dict(vitt=(192, 3), vits=(384, 6))[size]
        weights = f"EfficientSAM/weights/efficient_sam_{size}.pt"
        self.net = build_efficient_sam(*dims, weights).cuda().eval()
        self.options = options

    @torch.inference_mode()
    def __call__(self, pictures, hints):
        points = boxes_of(hints, self.side).view(-1, 1, 2, 2)
        labels = torch.tensor([[[2, 3]]] * len(hints)).cuda()
        if "head" in self.options:
            more, marks = points_of(hints, self.side)
            points = torch.cat([points, more], 2)
            labels = torch.cat([labels, marks.clamp(min=-1)], 2)
        masks, rated = self.net(normalized(pictures, PLAIN), points, labels)
        best = rated[:, 0].argmax(-1)
        masks = masks[torch.arange(len(best)), 0, best]
        masks = interpolate(masks[:, None].float(), (512, 512), mode="area")[:, 0]
        return masks.sigmoid().cpu().numpy()


class EfficientTam:
    pad, batch = False, 8

    def __init__(self, name: str, options: list[str]):
        sys.path.insert(0, "EfficientTAM")
        # New versions of torch do not have the first, and need minutes for the second
        torch.jit.script = lambda module: module
        torch.compile = lambda module, **options: module
        from efficient_track_anything.build_efficienttam import build_efficienttam
        from efficient_track_anything.efficienttam_image_predictor import (
            EfficientTAMImagePredictor,
        )
        from huggingface_hub import hf_hub_download

        weights = hf_hub_download("yunyangx/efficient-track-anything", f"{name}.pt")
        net = build_efficienttam(f"configs/efficienttam/{name}.yaml", weights)
        self.predictor, self.options = EfficientTAMImagePredictor(net), options
        self.side = 512 if "512" in name else 1024

    @torch.inference_mode()
    def __call__(self, pictures, hints):
        self.predictor.set_image_batch(list(pictures.cpu().numpy()))
        box = [np.float32(hint["box"])[None] * self.side for hint in hints]
        points = labels = None
        if "head" in self.options:
            points = [np.float32([h["head"] or (0, 0)]) * self.side for h in hints]
            labels = [np.int32([1 if h["head"] else -1]) for h in hints]
        multi = "multi" in self.options
        found = self.predictor.predict_batch(
            points, labels, box, multimask_output=multi, return_logits=True
        )
        for masks, rated, _ in zip(*found):
            yield 1 / (1 + np.exp(-masks[int(np.argmax(rated))].astype(np.float32)))


def chosen(chance: torch.Tensor, boxes: torch.Tensor, hints) -> torch.Tensor:
    """For each picture, the prediction that is a bird and has the box from beaker's detector."""
    middle, size = boxes[..., :2], boxes[..., 2:]
    corners = torch.cat([middle - size / 2, middle + size / 2], -1)
    box = boxes_of(hints, 1)
    start = torch.maximum(corners[..., :2], box[..., :2])
    end = torch.minimum(corners[..., 2:], box[..., 2:])
    both = (end - start).clamp(min=0).prod(-1)
    area = (box[..., 2:] - box[..., :2]).prod(-1)
    return (chance * both / (size.prod(-1) + area - both)).argmax(-1)


class RfDetr:
    pad, batch = False, 16

    def __init__(self, size: str, side: int | None):
        from transformers import RfDetrForInstanceSegmentation as Net

        self.net = Net.from_pretrained(f"Roboflow/rf-detr-seg-{size}").cuda().eval()
        sides = dict(nano=312, small=384, medium=432, large=504, xlarge=624)
        self.side = side or sides[size]
        labels = self.net.config.id2label
        self.bird = next(int(k) for k, name in labels.items() if name == "bird")

    @torch.inference_mode()
    def __call__(self, pictures, hints):
        out = self.net(pixel_values=normalized(pictures, IMAGENET))
        chance = out.logits[..., self.bird].sigmoid()
        best = chosen(chance, out.pred_boxes, hints)
        masks = out.pred_masks[torch.arange(len(best)), best]
        return masks.float().sigmoid().cpu().numpy()


class DFine:
    pad, batch = False, 16

    def __init__(self, size: str, side: int | None):
        sys.path.insert(0, "D-FINE-seg")
        from dfine_seg.api.loader import load_model

        self.side = side or 640
        sides = dict(input_width=self.side, input_height=self.side)
        self.net = load_model(size, task="segment", **sides).model.cuda().eval()

    @torch.inference_mode()
    def __call__(self, pictures, hints):
        out = self.net(normalized(pictures, PLAIN))
        chance = out["pred_logits"][..., COCO_BIRD].sigmoid()
        best = chosen(chance, out["pred_boxes"], hints)
        # Unlike those of the other models, these are not logits
        return out["pred_masks"][torch.arange(len(best)), best].float().cpu().numpy()


class Exported:
    """A file from export.py: `exported@SIDE:NAME`. Its inputs are the picture and the box, from 0 to 1."""

    pad, batch = False, 1

    def __init__(self, side: int, name: str):
        self.run, self.side = session(name), side
        self.norm = PLAIN if name.startswith("dfine") else IMAGENET
        self.unit = side if name.startswith("edgetam") else 1

    def __call__(self, pictures, hints):
        boxes = (boxes_of(hints, self.unit)[:, None]).cpu().numpy()
        for picture, box in zip(normalized(pictures, self.norm).cpu().numpy(), boxes):
            yield self.run.run(None, dict(image=picture[None], box=box))[0][0, 0]


WHOLE = dict(  # file, size of the input, normalization, whether the output are logits
    today=("birefnet-lite-768-8-bit", 768, IMAGENET, False),
    isnet=("isnet-general-use", 1024, SHIFTED, False),
    ormbg=("ormbg", 1024, PLAIN, False),
    u2net=("u2net", 320, IMAGENET, False),
    u2netp=("u2netp", 320, IMAGENET, False),
    silueta=("silueta", 320, IMAGENET, False),
    modnet=("modnet", 512, HALF, False),
    ben2=("ben2", 1024, IMAGENET, False),
    ben3=("ben3", 1024, IMAGENET, False),
    rmbg2=("bria-rmbg-2.0", 1024, IMAGENET, False),
    inspyrenet=("inspyrenet", 1024, IMAGENET, False),
    finegrain=("finegrain", 1024, IMAGENET, True),
)
BIREFNET = {
    "lite": "BiRefNet_lite",
    "lite-matting": "BiRefNet_lite-matting",
    "lite-2k": "BiRefNet_lite-2K",
    "general": "BiRefNet",
    "dis": "BiRefNet-DIS5K",
    "massive": "BiRefNet-DIS5K-TR_TEs",
    "dynamic": "BiRefNet_dynamic",
    "hr": "BiRefNet_HR",
    "matting": "BiRefNet-matting",
    "512": "BiRefNet_512x512",
}
SAM = dict(
    edgetam=("yonigozlan/EdgeTAM-hf", "EdgeTamModel"),
    sam2t=("facebook/sam2.1-hiera-tiny", "Sam2Model"),
    sam2s=("facebook/sam2.1-hiera-small", "Sam2Model"),
    sam2l=("facebook/sam2.1-hiera-large", "Sam2Model"),
)


def load(name: str):
    name, *options = name.split(":")
    kind, _, side = name.partition("@")
    side = int(side) if side else None
    if kind in WHOLE:
        file, own, norm, logits = WHOLE[kind]
        free = kind in ("modnet", "rmbg2")  # accept every size
        return Whole(file, side or own, side or own if free else own, norm, logits)
    family, _, size = kind.partition("-")
    if family == "birefnet":
        return BiRefNet(BIREFNET[size], side or 1024)
    if family == "rfdetr":
        return RfDetr(size, side)
    if family == "dfine":
        return DFine(size, side)
    if family == "efficientsam":
        return EfficientSam(size, options)
    if family == "efficienttam":
        return EfficientTam("efficienttam_" + size, options)
    if kind == "mobilesam":
        parts = "mobilesam-e", "mobilesam-d"
        return SamOnnx(*parts, 1024, True, IMAGENET, options)
    if kind == "slimsam":
        parts = "slimsam-e", "slimsam-d"
        return SamOnnx(*parts, 1024, True, IMAGENET, options)
    if kind == "sam3":
        parts = "vision_encoder_fp16", "prompt_encoder_mask_decoder_fp16"
        return SamOnnx(*parts, 1008, False, HALF, options)
    if kind == "exported":
        return Exported(side, options[0])
    return Sam(*SAM[kind], side or 1024, options)
