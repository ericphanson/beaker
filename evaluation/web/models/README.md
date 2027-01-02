# Beaker's models in a browser: scripts

These scripts prepare the models for a web page and make the measurements in [RESULTS.md](../RESULTS.md#onnx-runtime-web).

`setup.sh` prepares a work directory with the models, ONNX Runtime Web and the browsers, on an Ubuntu machine that you can throw away. Run
everything else inside that directory, on a machine that does nothing else while you measure time:

```bash
bash evaluation/web/models/setup.sh ~/work ~/photos
cd ~/work
beaker identify --json --device cpu --ignore-location $(cat in/photos.txt) > ref/identify.jsonl
.venv/bin/python scripts/inputs.py
.venv/bin/python scripts/serve.py 8471 isolated site out &
```

## Prepare the models

| Script | Purpose |
|---|---|
| `webgpu_graphs.py` | Rewrite the released models so that WebGPU supports every operator, in 32 and 16 bits. Beaker uses the files that [`tools/finish.py`](../../../tools/finish.py) makes, which only has the 32-bit version |
| `fix_quality.py` | Remove the wrong shapes from the released quality model, which otherwise does not open in a browser |
| `nbits.py` | Write models that multiply matrices in 8 or 4 bits, which is faster on a CPU |
| `ops_config.py` | List the operators that the models need, for [our build of ONNX Runtime Web](../../../beaker-gui/web/ort/build.sh) |

## Measure

| Script | Purpose |
|---|---|
| `drive.py`, `run.html` | Run one model in one browser, and record its times, memory and answers |
| `matrix.sh` | Run all models in all browsers |
| `native.py`, `compare.py` | Run a model natively, and compare the answers of two runs |
| `variants.py`, `loss.py` | Measure the size with fewer bits per weight, and how much the answers change |
| `fetch_alt.sh`, `alts.py`, `mask_head.py`, `altweb.py` | Compare other models for background removal with BiRefNet, natively and in a browser |
| `profile.py`, `kernel.py`, `kernel/lib.rs` | Count multiply-adds, and measure how fast a browser can multiply matrices |
| `builds.mjs` | Compare builds of ONNX Runtime Web: their times and answers in a browser |
| `loops.py`, `loops.mjs` | Measure how fast a processor runs different inner loops for matrix products |
| `tract_run.py`, `tract/` | Time the models in tract, an inference engine in Rust, instead of ONNX Runtime Web |
| `cache.py` | Measure how fast browsers store and read 120 MB |
| `gpu_errors.py` | Count how many errors beaker's check of a GPU notices ([below](#does-the-check-of-a-gpu-notice-errors)) |

```bash
.venv/bin/python scripts/native.py detect site/m/detect.onnx native-detect 10 4
bash scripts/matrix.sh 4 10 chromium detect
.venv/bin/python scripts/compare.py detect native-detect chromium-t4-detect 10
```

`setup.sh` downloads the models of beaker 0.7. Files of the species model from [`tools/finish.py`](../../../tools/finish.py) need −9999 instead of
NaN for an unknown location. `native.py` and `build_bench.py` recognize them, but the pages `run.html` and `benchmark.html` always pass NaN.

`variants.py` reads the 32-bit models in `full/`, for example `variants.py detect full/detect.onnx`. Run it before `nbits.py` and `loss.py`.

## Does the check of a GPU notice errors?

Before beaker uses a GPU, it compares the model's answers for two photos with stored ones ([`agree.rs`](../../../beaker/src/agree.rs)). The limits have
to allow for rounding, but not for the errors that shaders and conversions make. `gpu_errors.py` breaks the detector on purpose, in 185 ways, and also changes
each value of a pixel by at most 1 of 255, 40 times. A browser can cause the second kind, because it decodes and resizes photos with other code.

For version 3.1 of the detector, the first number in a column is the limit for a direction, and the second the lowest score at which a box counts:

| | Tries | 0.1, 0.23 (before) | 0.1, 0.38 | 0.2, 0.23 | **0.2, 0.38 (now)** | 0.1 if longer than 0.5, 0.38 | 0.1 of the length, 0.38 |
|---|---|---|---|---|---|---|---|
| Refused although only pixels changed slightly | 40 | 10 | 6 | 4 | **0** | 6 | 2 |
| Broken runs noticed | 185 | 117 | 117 | 104 | **103** | 117 | 102 |
| Of these, with visibly different answers | 63 | 63 | 63 | 63 | **63** | 63 | 63 |

"Visibly different" means that a box with a score of at least 0.5 is new or missing, moves by a tenth of its size, or that a bird or head turns by 15°.
We chose the new limits because they never refuse a GPU that is right, and still notice every visible error in the two photos. Limits only for long directions
don't help, because the long ones vary most. With version 3.0, the limits before refused 1 of the 40 runs, and the new ones none:
its directions typically changed by 0.05, and those of version 3.1 by 0.08.

- **The new limits notice fewer small errors**, mostly weights that are 10% too large (2 instead of 9 of 20). None of these changed the answers for the two photos visibly,
  but they could for others.
- **Below a score of 0.38, the check notices nothing.** This is the lowest default threshold, but `--confidence` accepts lower ones.
- **Weights must be unpacked in 32 bits.** If the steps that unpack them also use 16 bits, version 3.1 gives wrong answers, and the check notices it. If only the
  steps that depend on the photo use 16 bits, the answers stay the same.

The results by kind of error are in [`gpu-errors.json`](gpu-errors.json), and those for version 3.0 in [`gpu-errors-v3.0.0.json`](gpu-errors-v3.0.0.json).

## The benchmark page

`build_bench.py` writes `bench/index.html`, a page that times all models on wasm and WebGPU, checks the answers, and shows the result as text. If the browser closes the page for lack of memory, it says during which model. It is from December 2026: its cutout model is BiRefNet_lite, which it skips on the CPU of a phone. Threads and WebGPU
need HTTPS or localhost. To try it on this computer:

```bash
.venv/bin/python scripts/build_bench.py
.venv/bin/python scripts/serve.py 8473 plain bench out
```

To test a phone, copy `bench/` with its links resolved (`cp -rL`) to a static host with HTTPS. `try_bench.py` opens the page in a browser of Playwright.
