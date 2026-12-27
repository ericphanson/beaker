"""Counts the multiply-adds of a model and profiles native ONNX Runtime on one thread: profile.py NAME=FILE[,dim:value...]"""

import sys
import json
import os
import collections
import resource
import numpy as np
import onnxruntime as ort

ort.set_default_logger_severity(3)
for a in sys.argv[1:]:
    name, _, f = a.partition("=")
    f, *fix = f.split(",")
    fix = dict(x.split(":") for x in fix)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.enable_profiling = True
    so.profile_file_prefix = f"run/prof-{name}"
    s = ort.InferenceSession(f, so, providers=["CPUExecutionProvider"])
    feed = {}
    for i in s.get_inputs():
        sh = [d if isinstance(d, int) else int(fix.get(d, 1)) for d in i.shape]
        t = np.int64 if "int64" in i.type else np.float32
        feed[i.name] = (
            np.full(sh, 2, t)
            if t == np.int64
            else np.random.default_rng(0).random(sh).astype(t)
        )

    def cpu():
        return sum(resource.getrusage(resource.RUSAGE_SELF)[:2])

    c0 = cpu()
    s.run(None, feed)
    c1 = cpu()
    s.run(None, feed)
    c2 = cpu()
    p = s.end_profiling()
    E = json.load(open(p))
    os.remove(p)
    ev = [e for e in E if e.get("cat") == "Node" and e["name"].endswith("_kernel_time")]
    ev = ev[len(ev) // 2 :]
    time = collections.Counter()
    macs = collections.Counter()
    count = collections.Counter()
    for e in ev:
        g = e["args"]
        op = g["op_name"]
        time[op] += e["dur"]
        count[op] += 1

        def sh(v):
            return [list(d.values())[0] for d in v]

        inputs, outputs = sh(g["input_type_shape"]), sh(g["output_type_shape"])
        if op in (
            "MatMul",
            "Gemm",
            "FusedMatMul",
            "FusedGemm",
            "MatMulInteger",
            "DynamicQuantizeMatMul",
            "MatMulIntegerToFloat",
        ):
            macs[op] += np.prod(outputs[0]) * (inputs[0][-1] if len(inputs[0]) else 0)
        elif op in ("Conv", "FusedConv", "ConvInteger", "DeformConv", "ConvTranspose"):
            w = inputs[1]
            blocked = len(outputs[0]) == 4
            macs[op] += (
                np.prod(outputs[0]) * np.prod(w[1:])
                if op != "ConvTranspose"
                else np.prod(inputs[0]) * np.prod(w[1:])
            )
    T = sum(time.values())
    M = sum(macs.values())
    print(
        f"{name}: {M / 1e9:.1f} GMAC { ({k: round(v / 1e9, 1) for k, v in macs.items()}) }; one run {c2 - c1:.2f} s of processor time, so {M / 1e9 / (c2 - c1):.1f} GMAC/s; {len(ev)} nodes; load {os.getloadavg()[0]:.0f}\n   share of time: "
        + ", ".join(
            f"{k} {100 * v / T:.0f}% ({count[k]})" for k, v in time.most_common(9)
        ),
        flush=True,
    )
