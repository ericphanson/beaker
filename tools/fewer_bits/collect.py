"""Second moments of the inputs of each layer and of the gradients at its outputs: collect.py detector|species COUNT OUT PART PARTS"""

import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import pandas as pd
import torch
import torch.nn.functional as F
from graph import Net

HERE = Path(__file__).resolve().parent
# A directory with cal/ (training photos and list.csv), sp/ (crops of birds), photos/ (validation photos), detector.onnx and species.onnx (32 bits)
W = Path(os.environ["WEIGHTS_DATA"])
torch.set_num_threads(int(__import__("os").environ.get("T", "1")))
cv2.setNumThreads(1)
MEAN, STD = np.float32([0.485, 0.456, 0.406]), np.float32([0.229, 0.224, 0.225])
MODEL = {kind: str(W / f"{kind}.onnx") for kind in ("detector", "species")}


def normal(p):
    return ((p.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)


def photos(kind, k=0, n=1):
    if kind == "detector":
        for i in pd.read_csv(W / "cal/list.csv").id[k::n]:
            p = cv2.imread(
                str(W / f"cal/{i}.jpg"),
                cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
            )[..., ::-1]
            m = cv2.INTER_AREA if max(p.shape) > 640 else cv2.INTER_LINEAR
            yield {
                "photo": torch.from_numpy(
                    normal(cv2.resize(p, (640, 640), interpolation=m))[None]
                )
            }
    else:
        for a in crops("cal", 4, k, n):
            yield {"photo": a[0], "place": a[1]}


def crops(name, batch, first=0, step=1):
    """Like Crops and as_run in species_model/data.py."""
    t = pd.read_parquet(W / f"sp/{name}.parquet")
    b = np.memmap(W / f"sp/{name}.bin", np.uint8, "r")
    pl = t[["lat", "lon"]].astype(np.float32)
    pl["day"] = pd.to_datetime(t.day).dt.day_of_year.astype(np.float32)
    pl = pl.to_numpy(np.float32)
    sys.path.insert(1, str(HERE.parents[1] / "species_model"))
    from data import as_run

    for k in range(first * batch, len(t), batch * step):
        r = t.iloc[k : k + batch]
        x = np.stack(
            [
                cv2.imdecode(b[o : o + int(n)], cv2.IMREAD_COLOR_RGB)
                for o, n in zip(r.offset, r["size"])
            ]
        )
        yield (
            as_run(torch.from_numpy(x), 280).float(),
            torch.from_numpy(pl[k : k + batch]),
        )


def pull(kind, out, rng):
    """Gradients at the outputs whose squares have the Fisher information as their mean."""
    if kind == "species":
        p = out[0]
        y = torch.multinomial(p.detach().clamp(min=0), 1, generator=rng)
        return (-(p.gather(1, y) + 1e-12).log()).sum()
    box, logit, turn, pose, hab = out
    q = logit[..., :4].sigmoid()
    d = q.detach()
    w = d.amax(-1, keepdim=True)
    n = lambda x: torch.randn(x.shape, generator=rng)
    t = (torch.rand(d.shape, generator=rng) < d).float()
    L = F.binary_cross_entropy_with_logits(logit[..., :4], t, reduction="sum")
    L = (
        L
        + (
            w.sqrt()
            * n(box)
            * box
            / (0.05 * box.detach()[..., [2, 3, 2, 3]].clamp(min=0.01))
        ).sum()
        + (d[..., :2].amax(-1, keepdim=True).sqrt() * n(turn) * turn / 0.1).sum()
    )
    b = d[..., :1].sqrt()
    y = torch.multinomial(pose.detach()[0], 1, generator=rng)
    L = L - (b[0] * (pose[0].gather(1, y) + 1e-9).log()).sum()
    y = torch.multinomial(hab.detach(), 1, generator=rng)
    return L - 4**0.5 * (hab.gather(1, y) + 1e-9).log().sum()


def matrix(op, w):
    return w.reshape(len(w), -1) if op == "Conv" else w if op == "Gemm" else w.T


def rows(op, a, x, limit, rng):
    """The inputs that the weights are multiplied with, one row for each position, and the positions."""
    if op != "Conv":
        u = x.reshape(-1, x.shape[-1])
    else:
        k = a.get("kernel_shape")
        p = a.get("pads", [0] * 4)
        st = a.get("strides", [1, 1])
        u = (
            (
                x[..., :: st[0], :: st[1]].flatten(2)
                if k == [1, 1]
                else F.unfold(x, k, padding=(p[0], p[1]), stride=st)
            )
            .transpose(1, 2)
            .flatten(0, 1)
        )
    if len(u) <= limit:
        return u, None
    j = torch.randperm(len(u), generator=rng)[:limit]
    return u[j], j


def main():
    kind, count, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    net = Net(onnx.load(MODEL[kind]))
    rng = torch.Generator().manual_seed(0)
    layers = {
        k: (op, i[1], a)
        for k, (op, i, o, a) in enumerate(net.nodes)
        if op in ("Conv", "Gemm", "MatMul")
        and i[1] in net.w
        and net.w[i[1]].numel() >= 1024
    }
    S = {
        k: dict(name=n, op=op, H=0, m=0, n=0, Hw=0, mw=0, nw=0, G=0)
        for k, (op, n, a) in layers.items()
        if op != "Conv" or a.get("group", 1) == 1
    }
    add = {
        k: next(v for v in i if v in net.w and net.w[v].numel() >= 4096)
        for k, (op, i, o, a) in enumerate(net.nodes)
        if op == "Add" and any(v in net.w and net.w[v].numel() >= 4096 for v in i)
    }
    params = {
        n: net.w[n].requires_grad_()
        for n in {s["name"] for s in S.values()}
        | {n for _, n, _ in layers.values()}
        | set(add.values())
    }
    P = {n: 0 for n in params}
    kept = {}

    def see(k, x):
        if k in S:
            op, _, a = layers[k]
            kept[k] = rows(op, a, x[0].detach(), 2048, rng)

    def after(k):
        def hook(g):
            s = S[k]
            u, j = kept.pop(k)
            g = g.detach()
            g = (
                g.flatten(2).transpose(1, 2).flatten(0, 1)
                if layers[k][0] == "Conv"
                else g.reshape(-1, g.shape[-1])
            )
            g = g**2
            s["G"] = s["G"] + g.sum(0).double()
            w = g.sum(1)
            w = w if j is None else w[j] * (len(g) / len(j))
            v = u * w[:, None]
            s["H"] = s["H"] + (u.T @ u).double()
            s["m"] = s["m"] + u.sum(0).double()
            s["n"] += len(u)
            s["Hw"] = s["Hw"] + (u.T @ v).double()
            s["mw"] = s["mw"] + v.sum(0).double()
            s["nw"] += float(w.sum())

        return hook

    def change(k, y):
        if k in S and y.requires_grad:
            y.register_hook(after(k))
        return y

    t = time.time()
    done = 0
    for x in photos(kind, *map(int, sys.argv[4:6])):
        for loc in [True] if kind == "detector" else [True, False]:
            f = dict(x)
            if not loc:
                f["place"] = torch.full_like(f["place"], torch.nan)
            pull(kind, net(f, see, change), rng).backward()
            for k, (u, j) in kept.items():
                S[k]["H"] = S[k]["H"] + (u.T @ u).double()
                S[k]["m"] = S[k]["m"] + u.sum(0).double()
                S[k]["n"] += len(u)
            kept.clear()
            for n, p in params.items():
                if p.grad is not None:
                    P[n] = P[n] + p.grad.double() ** 2
                    p.grad = None
        done += len(x["photo"])
        if done % 16 == 0 or done == 2:
            print(done, round(time.time() - t), flush=True)
            save(S, P, done, out)
        if done >= count:
            break
    save(S, P, done, out)


def save(S, P, done, out):
    torch.save(dict(S={k: s for k, s in S.items()}, P=P, done=done), out)


def merged(files):
    """The means from the sums of several processes."""
    R = [torch.load(f) for f in files]
    done = sum(r["done"] for r in R)
    r = dict(count=done, layers=[])
    for k, first in R[0]["S"].items():
        s = dict(first)
        for x in R[1:]:
            for a in ("H", "m", "n", "Hw", "mw", "nw", "G"):
                s[a] = s[a] + x["S"][k][a]
        if s["nw"] == 0:
            s["Hw"], s["mw"], s["nw"], s["G"] = s["H"], s["m"], s["n"], torch.zeros(1)
        for a, b in (("H", "n"), ("m", "n"), ("Hw", "nw"), ("mw", "nw")):
            s[a] = (s[a] / s[b]).float()
        s["G"] = (s["G"] / done).float()
        r["layers"].append(s)
    r["F"] = {
        n: (torch.as_tensor(sum(x["P"][n] for x in R)) / done).float()
        for n in R[0]["P"]
    }
    return r


main() if __name__ == "__main__" else None
