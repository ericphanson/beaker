"""Times beaker's models in tract, on one thread of a browser, and compares the first answers with native.py's

tract_run.py BROWSER FILE:MODEL:SIDE..., for example tract_run.py chromium m/detect.onnx:detect:576

Needs `serve.py 8471`, the outputs of `native.py MODEL FILE native-MODEL`, and tract.wasm:

  RUSTFLAGS='-C target-feature=+simd128 --cfg getrandom_backend="unsupported"' cargo build --release \
      --target wasm32-unknown-unknown --manifest-path scripts/tract/Cargo.toml --target-dir tract-target
  cp tract-target/wasm32-unknown-unknown/release/tract_trial.wasm site/tract.wasm
  cp scripts/tract/tract.html site/
"""

import sys

import numpy as np
from playwright.sync_api import sync_playwright

# The outputs, and the size of the first photo's part
OUTPUTS = dict(
    detect=dict(boxes=1200, logits=1200, directions=600),
    species=dict(species=7306),
    quality=dict(output=1),
    cutout=dict(opacity=768 * 768),
)
RUNS = 6

with sync_playwright() as playwright:
    for job in sys.argv[2:]:
        file, model, side = job.split(":")
        browser = getattr(playwright, sys.argv[1]).launch()
        page = browser.new_page()
        page.set_default_timeout(600000)
        page.goto("http://127.0.0.1:8471/tract.html")
        opened = page.evaluate("job => load(...job)", [file, model, int(side)])
        if not opened["ok"]:
            print(file, "does not open:", opened["error"][:300], flush=True)
            browser.close()
            continue
        runs = [
            page.evaluate("job => run(...job)", [k, "tract.f32" if k == 0 else None])
            for k in range(RUNS)
        ]
        if errors := [r["error"] for r in runs if "error" in r]:
            print(file, "does not run:", errors[0][:300], flush=True)
            browser.close()
            continue
        times = sorted(r["ms"] for r in runs[1:])
        here = np.fromfile("out/tract.f32", np.float32)
        native = np.concatenate(
            [
                np.fromfile(f"out/native-{model}.{name}.f32", np.float32)[:size]
                for name, size in OUTPUTS[model].items()
            ]
        )
        print(
            f"{file}: opens in {opened['ms']:.0f} ms, median {times[len(times) // 2]:.0f} ms,",
            f"memory {runs[-1]['memory'] / 1e6:.0f} MB,",
            f"largest difference {abs(here[: native.size] - native).max():.2g}",
            flush=True,
        )
        browser.close()
