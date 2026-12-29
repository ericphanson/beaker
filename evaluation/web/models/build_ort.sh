#!/usr/bin/env bash
# Builds ONNX Runtime Web 1.31.1 with relaxed SIMD and only the operators of beaker's models, in WORK_DIR/site/ort2:
#
#   bash evaluation/web/models/build_ort.sh WORK_DIR
#
# Run setup.sh and nbits.py first. It takes about 15 minutes on 16 cores. Only the wasm file and its loader are new; the rest is
# from the npm package.
set -euo pipefail
cd "$1"
python=$PWD/.venv/bin/python
$python scripts/ops_config.py ops.config site/m/{detect,species,cutout,quality-fixed}.onnx variants/*-{dyn8,nb8}.onnx
[ -d ort-src ] || git clone -q --depth 1 --branch v1.31.1 https://github.com/microsoft/onnxruntime ort-src
uv pip install -q -p "$python" pip setuptools cmake==4.1.2 ninja==1.13.0
(
    cd ort-src
    git submodule update -q --init --depth 1 cmake/external/emsdk
    (cd cmake/external/emsdk && ./emsdk install 4.0.23 && ./emsdk activate 4.0.23) >../log/emsdk.log 2>&1
    node=$(echo "$PWD"/cmake/external/emsdk/node/*/bin)
    PATH=$(dirname "$python"):$node:$PATH $python tools/ci_build/build.py --build_dir build/web --config Release \
        --allow_running_as_root --skip_submodule_sync --skip_tests --parallel "$(nproc)" --cmake_generator Ninja \
        --build_wasm --enable_wasm_simd --enable_wasm_relaxed_simd --enable_wasm_threads \
        --enable_wasm_api_exception_catching --disable_rtti --target onnxruntime_webassembly \
        --include_ops_by_config "$PWD/../ops.config" >../log/ort-build.log 2>&1
)
rm -rf site/ort2
cp -rL site/ort site/ort2
# The npm package imports the loader under its usual name, and the loader asks for the wasm file under the new one
built=ort-src/build/web/Release/ort-wasm-relaxedsimd-threaded
cp $built.mjs site/ort2/ort-wasm-simd-threaded.mjs
cp $built.wasm site/ort2/
ls -l site/ort2/*.wasm
