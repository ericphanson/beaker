"""Rounds the weights of a model so that each has about the same effect on the outputs. quantize.py detector|species STATISTICS EFFECT OUT [option=value]"""

import gzip
import sys

import numpy as np
import onnx
import torch
import zstandard
from collect import HERE, MODEL, matrix, merged
from onnx import helper
from onnx import numpy_helper as nh

torch.set_num_threads(1)


def zstd(b, l=22):
    return len(
        zstandard.ZstdCompressor(
            compression_params=zstandard.ZstdCompressionParameters.from_level(
                l, window_log=22
            )
        ).compress(b)
    )


def entropy(q):
    c = torch.bincount((q.flatten() - q.min()).long()).double()
    p = c / c.sum()
    return float(-(p[p > 0] * p[p > 0].log2()).sum())


def grid(x):
    return torch.exp2((4 * x.log2()).round() / 4)


def steps(H, G, theta, damp, c_rows):
    """Order of the columns, step sizes of rows and columns, and the matrix that spreads the errors."""
    H = H.double()
    n = len(H)
    H = H + damp * H.diag().mean() * torch.eye(n, dtype=H.dtype)
    o = H.diag().argsort(descending=True)
    inv = torch.cholesky_inverse(torch.linalg.cholesky(H[o][:, o]))
    U = torch.linalg.cholesky(inv, upper=True)
    kappa = 1 / U.diag() ** 2
    G = G.double() + c_rows * G.double().mean()
    return o, grid((24 * theta / G).sqrt()), grid(kappa**-0.5), U, kappa, G


f_wide = 70000


def gptq(M, o, r, c, U, price=0.1155, block=48):
    MOST = 127 * 128 if M.numel() < f_wide else 127
    """Rounds one column after the other, corrects the columns that follow, and prefers values that need fewer bits."""
    n = M.shape[1]
    r = r.numpy()
    c = c.numpy()
    M0 = M[:, o].numpy().astype(np.float32)
    grow = np.maximum((abs(M0) / (r[:, None] * c[None]) / (MOST - 1)).max(1), 1)
    r = r * 2 ** (np.ceil(4 * np.log2(grow)) / 4)
    X = M0 / (r[:, None] * c[None]).astype(np.float32)
    V = (
        ((U / U.diag()[:, None]) * (c[:, None] / c[None])).float().numpy()
    )  # everything in units of the steps
    top = int(abs(X).max()) + 9
    p = (
        np.bincount((np.round(X).astype(int) + top).ravel(), minlength=2 * top + 1)
        + 0.05
    )
    bits = np.float32(-np.log2(p / p.sum()) * price)
    X = np.asfortranarray(X)
    Q = np.zeros_like(X)
    E = np.zeros((len(X), block), np.float32, order="F")
    for a in range(0, n, block):
        b = min(a + block, n)
        for j in range(a, b):
            x = X[:, j]
            lo = np.clip(np.floor(x), -top + 1, top - 2)
            f = x - lo
            k = lo.astype(np.int32) + top
            q = np.where((1 - f) ** 2 + bits[k + 1] < f * f + bits[k], lo + 1, lo)
            z = x * x + bits[top] < (x - q) ** 2 + bits[q.astype(np.int32) + top]
            q[z] = 0
            Q[:, j] = q
            e = x - q
            E[:, j - a] = e
            if j + 1 < b:
                X[:, j + 1 : b] -= np.outer(e, V[j, j + 1 : b])
        if b < n:
            X[:, b:] -= E[:, : b - a] @ V[a:b, b:]
    i = o.argsort()
    return torch.from_numpy(Q[:, i.numpy()]).double(), torch.from_numpy(r), i


def main():
    kind, stat, theta, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
    opt = dict(a.split("=") for a in sys.argv[5:])
    f = lambda k, d: float(opt.get(k, d))
    model = onnx.load(MODEL[kind])
    r = merged(stat.split(","))
    g = model.graph
    for n in list(g.node):
        if (
            n.op_type == "Constant"
            and n.attribute[0].name == "value"
            and np.prod(n.attribute[0].t.dims) >= 1024
        ):
            t = n.attribute[0].t
            t.name = n.output[0]
            g.initializer.append(t)
            g.node.remove(n)
    init = {t.name: nh.to_array(t) for t in g.initializer}
    users = {}
    for n in g.node:
        for i in n.input:
            users.setdefault(i, []).append(n)
    layers = {}
    for s in r["layers"]:
        layers.setdefault(s["name"], []).append(s)
    new, bias, log = {}, {}, []
    extra = torch.load(opt["extra"]) if "extra" in opt else {}
    for name, ss in layers.items():
        w = init[name]
        op = ss[0]["op"]
        M = matrix(op, torch.from_numpy(w.copy())).double()
        a = f("plain", 0.1)
        tot = sum(float(s["G"].sum()) for s in ss) or 1
        G = sum(s["G"].double() for s in ss)
        mix = lambda x, y: sum(
            (float(s["G"].sum()) / tot if tot != 1 or len(ss) == 1 else 1 / len(ss))
            * ((1 - a) * s[x].double() + a * s[y].double())
            for s in ss
        )
        if G.sum() == 0:
            H = ss[0]["H"].double()
            m = ss[0]["m"].double()
        else:
            H, m = mix("Hw", "H"), mix("mw", "m")
        if name in extra:
            H, m = (v.double() for v in extra[name])
        F = matrix(op, r["F"][name]).double()
        rho = float(F.sum() / (G.sum() * H.diag().sum())) if G.sum() > 0 else 1.0
        n = users[name][0]
        b = None
        if len(ss) == 1:
            if op in ("Conv", "Gemm") and len(n.input) > 2:
                b = n.input[2]
            elif (
                op == "MatMul"
                and len(users.get(n.output[0], [])) == 1
                and users[n.output[0]][0].op_type == "Add"
            ):
                b = next(
                    (
                        i
                        for i in users[n.output[0]][0].input
                        if i in init and init[i].shape == (len(M),)
                    ),
                    None,
                )
        if b is not None and len(users[b]) == 1:
            H = H - torch.outer(m, m)
        else:
            b = None
        G = G * max(rho, 0.3) ** f("rho", 1)
        fine = G.sum() == 0 or sum(s["n"] for s in ss) < 4 * M.shape[1]
        if fine:
            G = torch.ones(len(M)).double() * 127**2 * 24 * theta * 4 / (M**2).amax()
            H = torch.eye(M.shape[1]).double()  # 8 bits
        c_rows = max(len(M) / (ss[0]["n"] * f("trust", 1)), 0.05)
        o, rs, cs, U, kappa, G2 = steps(
            H, G, theta / (1 if w.size > 6000 or fine else 30), f("damp", 0.01), c_rows
        )
        Q, rs, i = gptq(M, o, rs, cs, U, f("price", 0.1155))
        cs = cs[i]
        W2 = Q * rs[:, None] * cs[None]
        E = M - W2
        eff = 0.5 * float((G * ((E @ H) * E).sum(1)).sum())
        if b is not None:
            bias[b] = bias.get(b, torch.from_numpy(init[b].copy()).double()) + E @ m
        eff = 0.0 if fine else eff
        new[name] = (op, Q, rs, cs)
        log.append(
            (
                name,
                w.size,
                entropy(Q),
                eff,
                float((E**2).sum() / (M**2).sum()),
                b is not None,
                rho,
                float((Q == 0).double().mean()),
            )
        )
    N = sum(l[1] for l in log)
    print(
        "weights",
        N,
        "H0 bits",
        round(sum(l[1] * l[2] for l in log) / N, 3),
        "H0 MB",
        round(sum(l[1] * l[2] for l in log) / 8e6, 3),
        "predicted effect",
        round(sum(l[3] for l in log), 5),
    )
    if "v" in opt:
        for l in log:
            print(
                "%-34s %8d H0 %.2f effect %.6f rel %.4f bias %d rho %.2f zeros %.2f"
                % (l[0][-34:], *l[1:])
            )
    # write
    const = lambda n, v: nh.from_array(np.ascontiguousarray(v), n)
    tensors, nodes = [const("many", np.float32([128]))], []
    for t in g.initializer:
        n = t.name
        v = init[n]
        if n in new:
            op, Q, rs, cs = new[n]
            Q = Q.numpy().astype(np.int32)
            rs, cs = rs.numpy().astype(np.float32), cs.numpy().astype(np.float32)
            sh = v.shape
            if op == "Conv":
                q = Q.reshape(sh)
                one, two = rs.reshape(-1, 1, 1, 1), cs.reshape(1, *sh[1:])
            elif op == "Gemm":
                q = Q
                one, two = rs[:, None], cs[None]
            else:
                q = Q.T
                one, two = cs[:, None], rs[None]
            tensors += [const(n + ".a", one), const(n + ".b", two)]
            if abs(q).max() <= 127:
                tensors += [const(n + ".q", q.astype(np.int8))]
                nodes += [helper.make_node("Cast", [n + ".q"], [n + ".c"], to=1)]
            else:
                hi = np.round(q / 128).astype(np.int8)
                lo = q - 128 * hi.astype(np.int32)
                lo = np.where(lo == 64, 64, lo).astype(np.int8)
                tensors += [const(n + ".q", lo), const(n + ".p", hi)]
                nodes += [
                    helper.make_node("Cast", [n + ".q"], [n + ".lo"], to=1),
                    helper.make_node("Cast", [n + ".p"], [n + ".hi"], to=1),
                    helper.make_node("Mul", [n + ".hi", "many"], [n + ".up"]),
                    helper.make_node("Add", [n + ".up", n + ".lo"], [n + ".c"]),
                ]
            nodes += [
                helper.make_node("Mul", [n + ".c", n + ".a"], [n + ".d"]),
                helper.make_node("Mul", [n + ".d", n + ".b"], [n]),
            ]
        elif v.dtype == np.float32 and v.size >= 64 and v.ndim == 1 or n in bias:
            tensors.append(
                const(
                    n + ".h", (bias[n].numpy() if n in bias else v).astype(np.float16)
                )
            )
            nodes.append(helper.make_node("Cast", [n + ".h"], [n], to=1))
        elif (
            v.dtype == np.float32
            and v.size >= 1024
            and not n.endswith("anchors")
            and v.ndim > 1
        ):
            ax = (
                tuple(range(1, v.ndim))
                if v.ndim == 4
                else tuple(k for k in range(v.ndim) if k != 1)
            )
            s = np.maximum(abs(v).max(ax, keepdims=True) / 127, 1e-12).astype(
                np.float32
            )
            s = np.exp2(np.ceil(4 * np.log2(s)) / 4).astype(np.float32)
            tensors += [
                const(n + ".q", np.round(v / s).astype(np.int8)),
                const(n + ".a", s),
            ]
            nodes += [
                helper.make_node("Cast", [n + ".q"], [n + ".c"], to=1),
                helper.make_node("Mul", [n + ".c", n + ".a"], [n]),
            ]
        else:
            tensors.append(t)
    nodes += list(g.node)
    nodes = [onnx.NodeProto.FromString(n.SerializeToString()) for n in nodes]
    tensors = [onnx.TensorProto.FromString(t.SerializeToString()) for t in tensors]
    del g.initializer[:], g.node[:]
    g.initializer.extend(tensors)
    g.node.extend(nodes)
    sys.path.insert(1, str(HERE.parent))
    from shrink import rename

    rename(model)
    onnx.save(model, out)
    raw = open(out, "rb").read()
    print(
        out.split("/")[-1],
        "raw",
        len(raw),
        "gzip5",
        len(gzip.compress(raw, 5)),
        "zstd",
        zstd(raw),
    )


main() if __name__ == "__main__" else None
