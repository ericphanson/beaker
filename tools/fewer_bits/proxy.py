"""Compares files with the 32-bit model on some photos: proxy.py detector|species COUNT FILE..."""

import hashlib
import os
import sys

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from collect import MODEL, W, crops, normal
from onnx import helper

cv2.setNumThreads(1)
CACHE = W / "cache"
CACHE.mkdir(exist_ok=True)


def session(m, threads=1):
    o = ort.SessionOptions()
    o.intra_op_num_threads = threads
    o.log_severity_level = 3
    o.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(
        m if isinstance(m, (bytes, str)) else str(m),
        o,
        providers=["CPUExecutionProvider"],
    )


def twice(path):
    """The species model for each crop without and with the location, with the image network run once."""
    m = onnx.load(path)
    g = m.graph
    dims = {t.name: tuple(t.dims) for t in g.initializer}
    made = {o: n for n in g.node for o in n.output}

    def shape(n):
        while n not in dims:
            n = made[n].input[0]
        return dims[n]

    head = next(
        n for n in g.node if n.op_type == "Gemm" and shape(n.input[1]) == (7306, 192)
    )
    old = head.output[0]
    for n in g.node:
        if n is head:
            continue
        for k, i in enumerate(n.input):
            if i == old:
                n.input[k] = "two"
    at = list(g.node).index(head)
    nodes = list(g.node)
    nodes.insert(at + 1, helper.make_node("Concat", [old, old], ["two"], axis=0))
    nodes = [onnx.NodeProto.FromString(n.SerializeToString()) for n in nodes]
    del g.node[:]
    g.node.extend(nodes)
    return m.SerializeToString()


def dev_photos(count):
    return pd.read_csv(W / "photos.csv", dtype=str).id[:count]


def load(i):
    p = cv2.imread(
        str(W / f"photos/{i}.jpg"), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    )[..., ::-1]
    m = cv2.INTER_AREA if max(p.shape) > 640 else cv2.INTER_LINEAR
    return normal(cv2.resize(p, (640, 640), interpolation=m))[None]


def outputs(kind, path, count):
    f = CACHE / (
        kind + "-" + hashlib.md5(open(path, "rb").read()).hexdigest() + f"-{count}.npz"
    )
    if f.exists():
        return dict(np.load(f))
    if kind == "species":
        s = session(twice(path))
        r = []
        for n, (x, pl) in enumerate(crops("proxy", 8)):
            r.append(
                s.run(
                    None,
                    {
                        "photo": x.numpy(),
                        "place": np.concatenate([np.full_like(pl, np.nan), pl]),
                    },
                )[0]
                .reshape(2, len(x), -1)
                .astype(np.float16)
            )
            if (n + 1) * 8 >= count:
                break
        d = {"p": np.concatenate(r, 1)}
    else:
        s = session(path)
        r = [s.run(None, {"photo": load(i)}) for i in dev_photos(count)]
        d = {
            k: np.concatenate(v).astype(np.float32)
            for k, v in zip(("box", "logit", "turn", "pose", "hab"), zip(*r))
        }
    np.savez(f, **d)
    return d


sig = lambda x: 1 / (1 + np.exp(-x))


def corners(b):
    return np.concatenate(
        [b[..., :2] - b[..., 2:] / 2, b[..., :2] + b[..., 2:] / 2], -1
    )


def iou(a, b):
    s = np.clip(
        np.minimum(a[:, None, 2:], b[None, :, 2:])
        - np.maximum(a[:, None, :2], b[None, :, :2]),
        0,
        None,
    ).prod(-1)
    A = (a[:, 2:] - a[:, :2]).prod(-1)
    B = (b[:, 2:] - b[:, :2]).prod(-1)
    return s / (A[:, None] + B[None] - s + 1e-12)


def detector(a, b):
    """Queries of a with a score over 0.2 against the best box of b, for each class."""
    out = {}
    R = {c: [] for c in range(4)}
    new = lost = 0
    pose = []
    ang = []
    hab = float((a["hab"].argmax(1) == b["hab"].argmax(1)).mean())
    for k in range(len(a["box"])):
        A, B = corners(a["box"][k]), corners(b["box"][k])
        pa, pb = sig(a["logit"][k]), sig(b["logit"][k])
        I = iou(A, B)
        for c in range(4):
            for i in np.flatnonzero(pa[:, c] > 0.2):
                near = np.flatnonzero(I[i] > 0.5)
                j = near[pb[near, c].argmax()] if len(near) else I[i].argmax()
                R[c].append((pa[i, c], pb[j, c] if len(near) else 0, I[i, j]))
                if c == 0 and pa[i, 0] > 0.5:
                    pose.append(a["pose"][k, i].argmax() == b["pose"][k, j].argmax())
                    u, v = a["turn"][k, i], b["turn"][k, j]
                    d = np.arctan2(u[1], u[0]) - np.arctan2(v[1], v[0])
                    ang.append(abs(np.degrees(np.arctan2(np.sin(d), np.cos(d)))))
        for x, y, add in ((pa, pb, 0), (pb, pa, 1)):
            I2 = I if not add else I.T
            for i in np.flatnonzero(x[:, 0] > 0.5):
                near = I2[i] > 0.5
                ok = near.any() and y[near, 0].max() > 0.5
                if not ok:
                    lost, new = lost + (1 - add), new + add
    lg = lambda p: np.log(np.clip(p, 1e-3, 1 - 1e-3) / (1 - np.clip(p, 1e-3, 1 - 1e-3)))
    r = np.array(R[0])
    out = dict(
        birds=int((r[:, 0] > 0.5).sum()),
        lost=lost,
        new=new,
        score_gap=round(float(abs(r[:, 0] - r[:, 1]).mean()), 4),
        logit_rms=round(float(np.sqrt(np.median((lg(r[:, 0]) - lg(r[:, 1])) ** 2))), 4),
        shift=round(float(np.median(lg(r[:, 1]) - lg(r[:, 0]))), 3),
        iou=round(float(r[r[:, 0] > 0.5, 2].mean()), 4),
        turn=round(float(np.mean(ang)), 2),
        pose=round(float(np.mean(pose)), 4),
        hab=round(hab, 4),
    )
    for c, n in ((1, "head"), (2, "eye"), (3, "beak")):
        r = np.array(R[c])
        out[n] = round(float(abs(r[:, 0] - r[:, 1]).mean()), 4)
    return out


def effect(a, b):
    """The change of the outputs in nats per photo, as in collect.pull, for queries with a score of 0.1 or more."""
    t = []
    kl = lambda p, q: p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))
    c = lambda p: np.clip(p, 1e-4, 1 - 1e-4)
    for k in range(len(a["box"])):
        pa, pb = c(sig(a["logit"][k][:, :4])), c(sig(b["logit"][k][:, :4]))
        w = pa.max(1)
        u = np.flatnonzero(w > 0.1)
        I = iou(corners(a["box"][k][u]), corners(b["box"][k]))
        d = abs(pa[u][:, None] - pb[None]).sum(-1)
        j = (I - 0.5 * d).argmax(1)
        w = w[u]
        s = a["box"][k][u][:, [2, 3, 2, 3]].clip(0.01)
        v = pa[u][:, :2].max(1)
        t.append(
            [
                kl(pa[u], pb[j]).sum(),
                0.5
                * (
                    w[:, None]
                    * np.clip((a["box"][k][u] - b["box"][k][j]) / (0.05 * s), -3, 3)
                    ** 2
                ).sum(),
                0.5
                * (v[:, None] * ((a["turn"][k][u] - b["turn"][k][j]) / 0.1) ** 2).sum(),
                (
                    pa[u, 0][:, None]
                    * a["pose"][k][u]
                    * np.log((a["pose"][k][u] + 1e-6) / (b["pose"][k][j] + 1e-6))
                ).sum(),
                (
                    a["hab"][k] * np.log((a["hab"][k] + 1e-6) / (b["hab"][k] + 1e-6))
                ).sum(),
                len(u),
            ]
        )
    t = np.array(t)
    return dict(
        zip(
            ("scores", "boxes", "turns", "poses", "habitat", "objects"),
            t.mean(0).round(3).tolist(),
        )
    )


def species(a, b):
    out = {}
    for k, n in ((0, "plain"), (1, "place")):
        p, q = a["p"][k].astype(np.float64), b["p"][k].astype(np.float64)
        p = np.maximum(p / p.sum(1, keepdims=True), 1e-8)
        q = np.maximum(q / q.sum(1, keepdims=True), 1e-8)
        out[n] = dict(
            KL=round(float((p * np.log(p / q)).sum(1).mean()), 5),
            changed=round(float((p.argmax(1) != q.argmax(1)).mean()), 4),
            conf_gap=round(float(abs(p.max(1) - q.max(1)).mean()), 4),
            shift=round(float((q.max(1) - p.max(1)).mean()), 4),
        )
    return out


if __name__ == "__main__":
    kind, count = sys.argv[1], int(sys.argv[2])
    a = outputs(kind, MODEL[kind], count)
    for f in sys.argv[3:]:
        print(
            os.path.basename(f)[:40],
            globals()[kind](a, outputs(kind, f, count)),
            *([effect(a, outputs(kind, f, count))] if kind == "detector" else []),
            flush=True,
        )
