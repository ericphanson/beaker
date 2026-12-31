"""Makes the workers of a site tell when each run of a model starts and ends: python3 watch-runs.py SITE"""
import re, sys
from pathlib import Path
site = Path(sys.argv[1])
(session,) = site.glob("app-*/snippets/*/src/session_web.js")
text = session.read_text()
old = "    run: inputs => run(inputs),\n"
assert text.count(old) == 1
text = text.replace(old, """    async run(inputs) {
      const now = () => performance.timeOrigin + performance.now();
      globalThis.slept = 0;
      const start = now(), outputs = await run(inputs);
      (globalThis.channel ??= new BroadcastChannel('runs')).postMessage({ name: file?.name ?? '?', start, end: now(), slept });
      return outputs;
    },
""")
session.write_text(text)
for engine in site.glob("runtime-*/engine.js"):
    text = engine.read_text()
    old = "    sleep: (at, value) => +(Atomics.wait(numbers(), at >> 2, value, 1000) === 'timed-out'),\n"
    assert text.count(old) == 1
    engine.write_text(text.replace(old, """    sleep: (at, value) => {
      const start = performance.now(), result = +(Atomics.wait(numbers(), at >> 2, value, 1000) === 'timed-out');
      globalThis.slept = (globalThis.slept ?? 0) + performance.now() - start;
      return result;
    },
"""))
