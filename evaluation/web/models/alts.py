"""Compares other background removal models with BiRefNet on the same 100 birds: alts.py NAME...

Every model gets the crop that BiRefNet gets (the bird's box plus a margin of a quarter), or the whole photo with the suffix
"-photo". Prints the overlap (IoU) with BiRefNet's mask. BiRefNet is only the current model and not the ground truth, so look at the
masks before drawing conclusions. Times are processor time on one thread.
"""

import sys
import os
import json
import resource
import numpy as np
import onnxruntime as ort
from PIL import Image
from native import NORM

N = int(os.environ.get("N", "100"))
facts = json.load(open("in/facts.json"))
paths = dict((os.path.basename(p.strip()), p.strip()) for p in open("in/photos.txt"))
MEAN, SD = (np.float32(v) for v in NORM["detect"])


def session(f):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.log_severity_level = 3
    return ort.InferenceSession(f, so, providers=["CPUExecutionProvider"])


def cpu():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def tensor(im, side):
    return (
        (np.asarray(im.resize((side, side), Image.BILINEAR), np.float32) / 255 - MEAN)
        / SD
    ).transpose(2, 0, 1)[None]


def sig(x):
    return 1 / (1 + np.exp(-np.clip(x, -50, 50)))


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    i = max(w, 0) * max(h, 0)
    return i / (
        (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9
    )


class Seg:  # RF-DETR with masks, trained on COCO, where class 16 is "bird"
    def __init__(s, f):
        s.q = session(f)
        s.side = s.q.get_inputs()[0].shape[2]

    def __call__(s, im, box):
        logits, b, m = s.q.run(
            ["logits", "pred_boxes", "pred_masks"], {"pixel_values": tensor(im, s.side)}
        )
        p = sig(logits[0, :, 16])
        c = b[0]
        W, H = im.size
        B = np.stack(
            [
                (c[:, 0] - c[:, 2] / 2) * W,
                (c[:, 1] - c[:, 3] / 2) * H,
                (c[:, 0] + c[:, 2] / 2) * W,
                (c[:, 1] + c[:, 3] / 2) * H,
            ],
            1,
        )
        k = max(range(len(p)), key=lambda i: p[i] * iou(B[i], box))
        s.sure = float(p[k])
        return sig(m[0, k])


class Sam:  # prompted with the box from beaker's detector
    def __init__(s, d, two, dec=None):
        s.e = session(f"alt/{d}/vision_encoder.onnx")
        s.d = session(dec or f"alt/{d}/prompt_encoder_mask_decoder.onnx")
        s.two = two

    def __call__(s, im, box):
        W, H = im.size
        if s.two:
            x, sc = tensor(im, 1024), (1024 / W, 1024 / H)
        else:
            r = 1024 / max(W, H)
            z = np.zeros((1, 3, 1024, 1024), np.float32)
            w, h = round(W * r), round(H * r)
            z[:, :, :h, :w] = (
                (np.asarray(im.resize((w, h), Image.BILINEAR), np.float32) / 255 - MEAN)
                / SD
            ).transpose(2, 0, 1)
            x, sc = z, (r, r)
        f = dict(
            zip([o.name for o in s.e.get_outputs()], s.e.run(None, {"pixel_values": x}))
        )
        t = cpu()
        b = np.float32(
            [[[box[0] * sc[0], box[1] * sc[1], box[2] * sc[0], box[3] * sc[1]]]]
        )
        for i in s.d.get_inputs():
            if i.name == "input_boxes":
                f[i.name] = b
            elif i.name == "input_points":
                f[i.name] = (
                    np.zeros((1, 1, 0, 2), np.float32)
                    if s.two
                    else b.reshape(1, 1, 2, 2)
                )
            elif i.name == "input_labels":
                f[i.name] = (
                    np.zeros((1, 1, 0), np.int64) if s.two else np.int64([[[2, 3]]])
                )  # 2 and 3 mark the corners of a box
        o = dict(
            zip(
                [o.name for o in s.d.get_outputs()],
                s.d.run(None, {i.name: f[i.name] for i in s.d.get_inputs()}),
            )
        )
        s.decode = cpu() - t
        m = o["pred_masks"].reshape(-1, *o["pred_masks"].shape[-2:])
        q = o["iou_scores"].ravel()
        m = m[int(q.argmax())]
        if not s.two:
            m = m[
                : max(1, round(256 * H * sc[1] / 1024)),
                : max(1, round(256 * W * sc[0] / 1024)),
            ]
        return sig(m)


class Plain:  # salient object detection: one mask for the whole picture
    def __init__(s, f, side):
        s.q = session(f)
        s.side = side

    def __call__(s, im, box):
        o = np.squeeze(s.q.run(None, {s.q.get_inputs()[0].name: tensor(im, s.side)})[0])
        return o if o.min() >= -0.01 and o.max() <= 1.01 else sig(o)


MAKE = dict(
    seg_nano=lambda: Seg("alt/seg-nano/model.onnx"),
    seg_small=lambda: Seg("alt/seg-small/model.onnx"),
    seg_medium=lambda: Seg("alt/seg-medium/model.onnx"),
    birefnet_512=lambda: Plain("alt/birefnet-512/model_fp16.onnx", 512),
    birefnet_768=lambda: Plain("variants/cutout-32.onnx", 768),
    u2netp=lambda: Plain("alt/u2netp/model.onnx", 320),
    slimsam=lambda: Sam("slimsam-boxes", False, "alt/slimsam-boxes/decoder.onnx"),
    edgetam=lambda: Sam("edgetam", True),
    sam2_tiny=lambda: Sam("sam2-tiny", True),
)
if __name__ == "__main__":
    if os.path.exists("alt/slimsam-boxes") and not os.path.exists(
        "alt/slimsam-boxes/vision_encoder.onnx"
    ):
        os.symlink(
            "../slimsam/vision_encoder.onnx", "alt/slimsam-boxes/vision_encoder.onnx"
        )
    t = "out/loss-cutout-32.opacity.npy"
    truth = (
        np.load(t, mmap_mode="r")
        if os.path.exists(t)
        else np.fromfile("out/native-cutout.opacity.f32", np.float32).reshape(
            -1, 768, 768
        )
    )  # answers of the 8-bit file for 10 photos, for a quick try
    for name in sys.argv[1:]:
        kind, _, whole = name.partition("-")
        model = MAKE[kind]()
        J = []
        t0 = []
        D = []
        masks = []
        edge = []
        for k, f in enumerate(facts[:N]):
            im = Image.open(paths[f["photo"]]).convert("RGB")
            v = f["view"]
            b = f["box"]
            W, H = v[2] - v[0], v[3] - v[1]
            if whole:
                x, box = im, b
            else:
                x, box = (
                    im.crop(v),
                    (b[0] - v[0], b[1] - v[1], b[2] - v[0], b[3] - v[1]),
                )
            t = cpu()
            m = model(x, box)
            t0.append(cpu() - t)
            D.append(getattr(model, "decode", 0))
            m = Image.fromarray(np.float32(m))
            if whole:
                sx, sy = m.width / im.width, m.height / im.height
                m = m.resize(
                    (768, 768),
                    Image.BICUBIC,
                    box=(v[0] * sx, v[1] * sy, v[2] * sx, v[3] * sy),
                )
            else:
                m = m.resize((768, 768), Image.BICUBIC)
            m = np.asarray(m)
            inside = np.zeros((768, 768), bool)

            def r(a, s):
                return int(round(a * 768 / s))

            inside[
                r(b[1] - v[1], H) : r(b[3] - v[1], H),
                r(b[0] - v[0], W) : r(b[2] - v[0], W),
            ] = True
            A = (np.asarray(truth[k]) > 0.5) & inside
            B = (m > 0.5) & inside
            u = (A | B).sum()
            J.append((A & B).sum() / u if u else 1.0)
            masks.append(np.packbits(B))
        np.save(f"out/alt-{name}.masks.npy", np.stack(masks))
        json.dump([float(j) for j in J], open(f"out/alt-{name}.iou.json", "w"))
        s = np.sort(J)
        print(" ".join(f"{j:.2f}" for j in J)) if N < 20 else None
        print(
            f"{name:18} cpu per bird {np.median(t0):6.2f} s (decoder {np.median(D):.2f})  IoU with BiRefNet median {np.median(J):.3f} mean {np.mean(J):.3f} tenth percentile {s[len(s) // 10]:.3f}  under .9: {int((s < 0.9).sum())}  under .5: {int((s < 0.5).sum())}  load {os.getloadavg()[0]:.0f}",
            flush=True,
        )
