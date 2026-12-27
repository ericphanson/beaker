"""Opens the benchmark page, presses the button and prints the result: try_bench.py BROWSER QUERY [phone]"""

import sys
from playwright.sync_api import sync_playwright

name, query = sys.argv[1:3]
kw = {}
if name == "chromium" and "gpu" in query:
    kw = dict(
        channel="chromium",
        args=["--enable-unsafe-webgpu", "--use-webgpu-adapter=swiftshader"],
    )
with sync_playwright() as pw:
    b = getattr(pw, name).launch(**kw)
    c = b.new_context(
        viewport=dict(width=390, height=844)
        if "phone" in sys.argv
        else dict(width=1000, height=900)
    )
    g = c.new_page()
    g.set_default_timeout(1500000)
    g.on("console", lambda m: print("  console:", m.text[:300]))
    g.on("pageerror", lambda e: print("  pageerror:", str(e)[:300]))
    bad = []
    g.on("requestfailed", lambda r: bad.append(r.url[-60:]))
    g.goto("http://127.0.0.1:8473/index.html?" + query)
    g.wait_for_function("window.results", polling=500)
    r = g.evaluate("results")
    print(r["text"])
    print(
        "isolated",
        g.evaluate("crossOriginIsolated"),
        "failed requests",
        bad,
        "wide",
        g.evaluate("[document.documentElement.scrollWidth,innerWidth]"),
    )
    g.screenshot(
        path=f"out/bench-{name}{'-phone' if 'phone' in sys.argv else ''}.png",
        full_page=True,
    )
    b.close()
