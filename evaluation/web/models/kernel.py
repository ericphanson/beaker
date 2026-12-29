"""Measures how fast one thread multiplies matrices in each browser, with kernel/lib.rs compiled to wasm."""

import os
import psutil
from playwright.sync_api import sync_playwright

JS = """async([f,n])=>{if(!self.x){const r=await WebAssembly.instantiate(await(await fetch('kernel.wasm')).arrayBuffer());self.x=r.instance.exports;x.fill();x.plain();const a=x.at(777);x.fused();self.same=[a,x.at(777)]}
 const t=performance.now();for(let i=0;i<n;i++)x[f]();return performance.now()-t}"""
G = 1296 * 384 * 1536 / 1e9
me = psutil.Process()


def mid(v):
    return sorted(v)[len(v) // 2]


def cpu():
    r = {}
    for p in me.children(recursive=True):
        try:
            r[p.pid] = sum(p.cpu_times()[:2])
        except psutil.Error:
            pass
    return r


with sync_playwright() as pw:
    for name in ("chromium", "firefox", "webkit"):
        b = getattr(pw, name).launch()
        g = b.new_page()
        g.goto("http://127.0.0.1:8471/run.html")
        out = []
        for f in ("plain", "fused", "bytes"):
            g.evaluate(JS, [f, 3])
            used = []
            clock = []
            for _ in range(5):
                a = cpu()
                clock.append(g.evaluate(JS, [f, 8]) / 8)
                c = cpu()
                used.append(max(c[p] - a.get(p, 0) for p in c) * 1000 / 8)
            out.append(
                f"{f} {G / max(mid(used), 1e-3) * 1000:.1f} GMAC/s of processor time, {G / min(clock) * 1000:.1f} by the clock at best"
            )
        print(
            name,
            b.version,
            "; ".join(out),
            g.evaluate("same"),
            "load",
            round(os.getloadavg()[0]),
            flush=True,
        )
        b.close()
