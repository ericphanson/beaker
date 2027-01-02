"""Writes models of adapters.py as ONNX files for one bird: python models_export.py OUT_DIRECTORY NAME...

The inputs are `image`, the normalized crop, and `box`, the detected bounding box in the crop as x1, y1, x2, y2: from 0
to 1, or in pixels of the crop for EdgeTAM and SAM. The output is `opacity`. tools/fewer_bits/quantize.py stores the weights in 8 bits.
"""

import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

import adapters


class Prompted(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, image, box):
        out = self.net(pixel_values=image, input_boxes=box, multimask_output=False)
        return out.pred_masks[:, :, 0].sigmoid()


class Instances(torch.nn.Module):
    """RF-DETR Seg and D-FINE-seg. Does the same as `chosen` in adapters.py."""

    def __init__(self, model):
        super().__init__()
        self.net, self.is_dfine = model.net, isinstance(model, adapters.DFine)
        self.bird = adapters.COCO_BIRD if self.is_dfine else model.bird

    def forward(self, image, box):
        if self.is_dfine:
            out = self.net(image)
            logits, boxes, masks = (
                out[k] for k in ("pred_logits", "pred_boxes", "pred_masks")
            )
        else:
            out = self.net(pixel_values=image)
            logits, boxes, masks = out.logits, out.pred_boxes, out.pred_masks.sigmoid()
        middle, size = boxes[..., :2], boxes[..., 2:]
        start = torch.maximum(middle - size / 2, box[..., :2])
        end = torch.minimum(middle + size / 2, box[..., 2:])
        both = (end - start).clamp(min=0)
        both, own = both[..., 0] * both[..., 1], box[..., 2:] - box[..., :2]
        area = size[..., 0] * size[..., 1] + own[..., 0] * own[..., 1]
        best = (logits[..., self.bird].sigmoid() * both / (area - both)).argmax(-1)
        return masks[0].index_select(0, best)[None]


def main():
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[2:]:
        model = adapters.load(name)
        by_box = isinstance(model, adapters.Sam)
        net = Prompted(model.net) if by_box else Instances(model)
        net = net.cpu().float().eval()
        image = torch.rand(1, 3, model.side, model.side)
        box = torch.tensor([[[0.2, 0.2, 0.8, 0.8]]]) * (model.side if by_box else 1)
        with torch.inference_mode():
            expected = net(image, box).numpy()
        path = folder / f"{name}.onnx"
        # The new exporter cannot write D-FINE-seg, and the old one cannot write RF-DETR
        new = isinstance(model, adapters.RfDetr)
        names = dict(input_names=["image", "box"], output_names=["opacity"])
        more = dict(external_data=False) if new else {}
        torch.onnx.export(
            net, (image, box), path, opset_version=18, dynamo=new, **names, **more
        )
        session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        found = session.run(None, dict(image=image.numpy(), box=box.numpy()))[0]
        apart = np.abs(found - expected).max()
        print(
            f"{path}: {path.stat().st_size / 1e6:.1f} MB, differs by up to {apart:.1g}"
        )


if __name__ == "__main__":
    main()
