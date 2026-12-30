# Beaker's models in a browser: scripts

These scripts prepare the models for a web page and make the measurements in [docs/web.md](../../../docs/web.md).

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
| `webgpu_graphs.py` | Rewrite the released models so that WebGPU supports every operator, in 32 and 16 bits. Beaker uses the files that [`tools/web_models.py`](../../../tools/web_models.py) makes, which only has the 32-bit version |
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
| `products.py`, `products.mjs` | Check the matrix products of a build in 624 sizes |
| `loops.py`, `loops.mjs` | Measure how fast a processor runs different inner loops for matrix products |
| `tract_run.py`, `tract/` | Time the models in tract, an inference engine in Rust, instead of ONNX Runtime Web |
| `cache.py` | Measure how fast browsers store and read 120 MB |

```bash
.venv/bin/python scripts/native.py detect site/m/detect.onnx native-detect 10 4
bash scripts/matrix.sh 4 10 chromium detect
.venv/bin/python scripts/compare.py detect native-detect chromium-t4-detect 10
```

`variants.py` reads the 32-bit models in `full/`, for example `variants.py detect full/detect.onnx`. Run it before `nbits.py` and `loss.py`.

## The benchmark page

`build_bench.py` writes `bench/index.html`, a page that times all models on wasm and WebGPU and shows the result as text. Threads and WebGPU
need HTTPS or localhost. To try it on this computer:

```bash
.venv/bin/python scripts/build_bench.py
.venv/bin/python scripts/serve.py 8473 plain bench out
```

To test a phone, copy `bench/` with its links resolved (`cp -rL`) to a static host with HTTPS. `try_bench.py` opens the page in a browser of Playwright.
