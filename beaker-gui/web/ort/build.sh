#!/usr/bin/env bash
# Builds ONNX Runtime Web with only the operators of beaker's models:
#
#   bash beaker-gui/web/ort/build.sh KIND WORK_DIR
#
# KIND is cpu, relaxed (the same for browsers with relaxed SIMD), jspi or asyncify (both for WebGPU). The result is in
# WORK_DIR/KIND. It takes 20 to 45 minutes on 4 cores.
set -euo pipefail
kind=$1 work=$(realpath -m "$2") here=$(cd "$(dirname "$0")" && pwd)
# The JavaScript of the npm package needs WebAssembly of the same version
version=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["dependencies"]["onnxruntime-web"])' "$here/../package.json")
mkdir -p "$work/$kind"
cd "$work"
[ -d ort-src ] || git clone -q --depth 1 --branch "v$version" https://github.com/microsoft/onnxruntime ort-src
python3 -m venv .venv
.venv/bin/pip install -q setuptools flatbuffers cmake==3.31.6 ninja==1.13.0
cd ort-src
git checkout -q --force # Without the changes for another kind
git submodule update -q --init --depth 1 cmake/external/emsdk
emscripten=$(python3 - <<'P'
import re, pathlib
text = pathlib.Path("tools/ci_build/build_args.py").read_text()
print(re.search(r'"--emsdk_version", default="([\d.]+)"', text)[1])
P
)
(cd cmake/external/emsdk && ./emsdk install "$emscripten" && ./emsdk activate "$emscripten") > /dev/null
cp "$here/ops.config" "$work/ops.config"
mlas=onnxruntime/core/mlas/lib
cp "$here/products.cpp" $mlas/wasm_simd/SgemmKernelWasmSimd.cpp
case $kind in
    cpu) options=(--enable_wasm_api_exception_catching) ;;
    relaxed)
        options=(--enable_wasm_api_exception_catching --enable_wasm_relaxed_simd)
        separate='wasm_f32x4_add(wasm_f32x4_mul(Vector1, Vector2), Vector3)'
        grep -qF "$separate" $mlas/mlasi.h
        sed -i "s/$separate/wasm_f32x4_relaxed_madd(Vector1, Vector2, Vector3)/" $mlas/mlasi.h
        ;;
    jspi) options=(--use_webgpu --enable_wasm_jspi) ;;
    asyncify) options=(--use_webgpu --enable_wasm_api_exception_catching) ;;
esac
# Everything is compiled for size, except for the loops that take the time
echo "target_compile_options(onnxruntime_mlas PRIVATE -O3)" >> cmake/onnxruntime_mlas.cmake
[[ " ${options[*]} " != *webgpu* ]] || python3 "$here/gpu_ops.py" . "$work/ops.config"
node=$(echo "$PWD"/cmake/external/emsdk/node/*/bin)
PATH=$work/.venv/bin:$node:$PATH python tools/ci_build/build.py --build_dir "$work/build-$kind" --config MinSizeRel \
    --compile_no_warning_as_error --skip_submodule_sync --skip_tests --parallel --cmake_generator Ninja \
    --build_wasm --enable_wasm_simd --enable_wasm_threads --target onnxruntime_webassembly \
    --disable_ml_ops --disable_generation_ops --disable_types string float4 float8 optional sparsetensor \
    --include_ops_by_config "$work/ops.config" --enable_reduced_operator_type_support "${options[@]}"
cp "$work/build-$kind/MinSizeRel"/ort-wasm-*.{mjs,wasm} "$work/$kind"
ls -l "$work/$kind"
