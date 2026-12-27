"""Prepares the input of each model for the test photos: in/MODEL.u8 (all of them) and site/in/MODEL.u8 (the first 10)

The bounding boxes come from `beaker identify --json` in ref/identify.jsonl, and the crops follow species.rs and cutout.rs.
"""

import json
import os
import math
import numpy as np
from PIL import Image

SIDE = dict(detect=576, species=336, cutout=768, quality=224)
GREY = (124, 116, 104)
rows = [json.loads(line) for line in open("ref/identify.jsonl")]
order = {os.path.basename(p.strip()): k for k, p in enumerate(open("in/photos.txt"))}
rows.sort(key=lambda r: order[os.path.basename(r["photo"])])
out = {k: [] for k in SIDE}
facts = []


def small(im, side):
    return np.asarray(im.resize((side, side), Image.BILINEAR), np.uint8)


for r in rows:
    im = Image.open(r["photo"])
    assert im.getexif().get(274, 1) == 1, r["photo"]
    im = im.convert("RGB")
    W, H = im.size
    out["detect"].append(small(im, 576))
    out["quality"].append(small(im, 224))
    birds = r.get("birds") or []
    if birds:
        b = birds[0]["bbox"]
        x1, y1, x2, y2 = (
            (b[k] for k in ("x1", "y1", "x2", "y2")) if isinstance(b, dict) else b
        )
    else:
        x1, y1, x2, y2 = 0, 0, W, H
    # Species: a square around the center of the box, 1.25 times its longer side, with gray outside the photo
    a, c, d, e = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
    side = max(d - a, e - c) * 1.25
    left, top = math.floor((a + d - side) / 2), math.floor((c + e - side) / 2)
    side = max(round(side), 1)
    sq = Image.new("RGB", (side, side), GREY)
    sq.paste(im, (-left, -top))
    out["species"].append(small(sq, 336))

    # Cutout: the box plus a margin of a quarter of its longer side
    def px(b):
        return (
            max(math.floor(b[0]), 0),
            max(math.floor(b[1]), 0),
            min(math.ceil(b[2]), W),
            min(math.ceil(b[3]), H),
        )

    q = px((x1, y1, x2, y2))
    m = 0.25 * max(q[2] - q[0], q[3] - q[1])
    view = px((q[0] - m, q[1] - m, q[2] + m, q[3] + m))
    out["cutout"].append(small(im.crop(view), 768))
    facts.append(
        dict(
            photo=os.path.basename(r["photo"]),
            size=[W, H],
            box=q,
            view=view,
            birds=len(birds),
        )
    )
for k, v in out.items():
    v = np.stack(v)
    v.tofile(f"in/{k}.u8")
    v[:10].tofile(f"site/in/{k}.u8")
    print(k, v.shape)
json.dump(facts, open("in/facts.json", "w"))
