"""Runs run.html in a browser: drive.py BROWSER PORT OUT.jsonl CONFIG_JSON...

Each configuration gets a new browser process, so nothing is cached. Records the time to open the session, of the first run and of the
later ones, the memory of the page's process, and its processor time, which is still meaningful when other programs are running.
"""

import sys
import json
import threading
import os
import psutil
from playwright.sync_api import sync_playwright

browser, port, out = sys.argv[1], sys.argv[2], sys.argv[3]
me = psutil.Process()


def procs():
    r = []
    for p in me.children(recursive=True):
        try:
            r.append((p.pid, p.name(), p.memory_info().rss, sum(p.cpu_times()[:2])))
        except psutil.Error:
            pass
    return r


def watch(seen, stop):
    while not stop.is_set():
        for pid, name, rss, _ in procs():
            seen[pid, name] = max(seen.get((pid, name), 0), rss)
        stop.wait(0.1)


def cpu(a, b):  # of the busiest process
    a = {x[0]: x[3] for x in a}
    return round(max((x[3] - a.get(x[0], 0) for x in b), default=0) * 1000)


with sync_playwright() as pw:
    for c in sys.argv[4:]:
        c = json.loads(c)
        kw = {k: c.pop(k) for k in ("args", "channel", "firefox_user_prefs") if k in c}
        count = c.pop("count", 10)
        save = c.pop("save", None)
        skip = c.pop("skip", False)
        load0 = os.getloadavg()[0]
        b = getattr(pw, browser).launch(**kw)
        g = b.new_page()
        g.set_default_timeout(1800000)
        logs = []
        g.on("console", lambda m: logs.append(m.text[: 4000 if c.get("log") else 300]))
        crashed = []
        g.on("crash", lambda *_: crashed.append(1))
        g.goto(f"http://127.0.0.1:{port}/run.html")
        seen = {}
        stop = threading.Event()
        t = threading.Thread(target=watch, args=(seen, stop))
        t.start()
        r = dict(c)
        try:
            p0 = procs()
            r.update(g.evaluate("o=>load(o)", c))
            p1 = procs()
            r["load_cpu"] = cpu(p0, p1)
            r["rss_load"] = max((v for v in seen.values()), default=0) // 10**6
            if "error" not in r:
                f = g.evaluate("()=>run(0,1)")
                p2 = procs()
                r["first_ms"] = f["ms"][0] if f["ms"] else None
                r["first_cpu"] = cpu(p1, p2)
                if "error" in f:
                    r["error"] = f["error"]
                elif count:
                    x = g.evaluate("([n,s])=>run(0,n,s)", [count, save])
                    p3 = procs()
                    r.update(x)
                    r["cpu_per_run"] = round(cpu(p2, p3) / count)
        except Exception as e:
            r["error"] = "page: " + str(e)[:300]
        stop.set()
        t.join()
        top = sorted(seen.items(), key=lambda x: -x[1])[:3]
        r.update(
            browser=browser,
            version=b.version,
            rss_mb=round(top[0][1] / 1e6),
            procs=[(k[1], round(v / 1e6)) for k, v in top],
            loadavg=(round(load0, 1), round(os.getloadavg()[0], 1)),
            logs=logs if c.get("log") else logs[-3:],
            crashed=bool(crashed),
        )
        b.close()
        with open(out, "a") as f:
            f.write(json.dumps(r) + "\n")
        s = sorted(r.get("ms") or [0])
        print(
            browser,
            c["file"],
            c.get("ep", "wasm"),
            "t",
            c.get("threads"),
            "| load",
            round(r.get("load_ms", 0)),
            "cpu",
            r.get("load_cpu"),
            "| first",
            round(r.get("first_ms") or 0),
            "| median",
            round(s[len(s) // 2]),
            "min",
            round(s[0]),
            "cpu",
            r.get("cpu_per_run"),
            "| heap",
            round((r.get("heap") or r.get("heap_load") or 0) / 1e6),
            "rss",
            r["rss_mb"],
            "iso",
            r.get("isolated"),
            r["loadavg"],
            r.get("error", ""),
            flush=True,
        )
