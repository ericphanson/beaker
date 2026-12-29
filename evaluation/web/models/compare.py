"""Compares the answers of two runs: compare.py MODEL A B [COUNT]

Reads out/A.*.f32 (the reference) and out/B.*.f32. For the detector, it compares the boxes that are left after beaker's thresholds and
non-maximum suppression.
"""

import sys
import json
import numpy as np

SHAPE = dict(
    detect=dict(boxes=(300, 4), logits=(300, 4), directions=(300, 2)),
    species=dict(species=(7306,)),
    cutout=dict(opacity=(768, 768)),
    quality=dict(output=(421,)),
)
TH = (0.5, 0.42, 0.36, 0.25)
SAME = (0.5, 0.5, 0.1, 0.1)


def read(name, model, n):
    r = {}
    for k, s in SHAPE[model].items():
        v = np.fromfile(f"out/{name}.{k}.f32", np.float32)
        r[k] = (
            v.reshape(-1, *s) if model != "quality" else v.reshape(n if n else -1, -1)
        )
    return r


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    i = max(w, 0) * max(h, 0)
    return i / (
        (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-12
    )


def found(
    r, k
):  # thresholds and non-maximum suppression as in detector.rs; coordinates are fractions of the photo's size
    out = []
    b, logits, d = (r[x][k] for x in ("boxes", "logits", "directions"))
    p = 1 / (1 + np.exp(-logits))
    for c in range(4):
        keep = []
        for q in np.argsort(-p[:, c]):
            if p[q, c] < TH[c]:
                break
            x, y, w, h = b[q]
            box = (
                max(x - w / 2, 0),
                max(y - h / 2, 0),
                min(x + w / 2, 1),
                min(y + h / 2, 1),
            )
            if all(iou(box, o[0]) <= SAME[c] for o in keep):
                keep.append(
                    (
                        box,
                        float(p[q, c]),
                        float(np.degrees(np.arctan2(d[q, 1], d[q, 0]))),
                    )
                )
        out.append(keep)
    return out


def detect(a, b, n):
    lost = new = 0
    tot = 0
    shift = []
    conf = []
    ang = []
    sure_lost = 0
    for k in range(n):
        for c, (x, y) in enumerate(zip(found(a, k), found(b, k))):
            y = list(y)
            for t in x:
                tot += 1
                m = max(y, key=lambda o: iou(t[0], o[0]), default=None)
                if m is None or iou(t[0], m[0]) < 0.5:
                    lost += 1
                    sure_lost += t[1] > TH[c] + 0.1
                    continue
                y.remove(m)
                shift.append(float(max(abs(u - v) for u, v in zip(t[0], m[0])) * 576))
                conf.append(abs(t[1] - m[1]))
                if c < 2:
                    ang.append(abs((t[2] - m[2] + 180) % 360 - 180))
            new += len(y)

    def q(v, p):
        return float(np.quantile(v, p)) if len(v) else 0

    return dict(
        boxes=tot,
        lost=lost,
        lost_by_far=int(sure_lost),
        new=new,
        shift_px576=(
            round(q(shift, 0.5), 3),
            round(q(shift, 0.95), 2),
            round(max(shift), 2),
        ),
        confidence=(
            round(q(conf, 0.5), 5),
            round(q(conf, 0.95), 4),
            round(max(conf), 4),
        ),
        angle=(round(q(ang, 0.5), 3), round(q(ang, 0.95), 2)),
    )


def species(a, b, n):
    a, b = a["species"][:n], b["species"][:n]
    t = a.argmax(1)
    r = np.arange(n)
    d = abs(a[r, t] - b[r, t])
    return dict(
        other_best=int((t != b.argmax(1)).sum()),
        p_best_median=float(round(np.median(d), 6)),
        p95=round(float(np.quantile(d, 0.95)), 5),
        p_best_max=round(float(d.max()), 5),
    )


def cutout(a, b, n, facts=None):
    a, b = a["opacity"][:n], b["opacity"][:n]
    A, B = a > 0.5, b > 0.5
    i = (A & B).sum((1, 2))
    u = (A | B).sum((1, 2))
    j = np.where(u, i / np.maximum(u, 1), 1)
    e = abs(a - b).mean((1, 2))
    return dict(
        iou_median=round(float(np.median(j)), 5),
        iou_worst=[round(float(x), 4) for x in sorted(j)[:4]],
        under_90=int((j < 0.9).sum()),
        mean_abs=round(float(e.mean()), 6),
        largest=round(float(abs(a - b).max()), 4),
    )


def quality(a, b, n):
    d = abs(a["output"][:n, 0] - b["output"][:n, 0])
    return dict(
        score_mean=round(float(d.mean()), 4), score_max=round(float(d.max()), 4)
    )


if __name__ == "__main__":
    model, A, B = sys.argv[1:4]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    a, b = (
        read(A, model, None if model != "quality" else 10),
        read(
            B,
            model,
            None
            if model != "quality"
            else int(sys.argv[5])
            if len(sys.argv) > 5
            else n,
        ),
    )
    print(f"{model:8} {A} -> {B} on {n}:", json.dumps(globals()[model](a, b, n)))
