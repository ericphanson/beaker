#!/usr/bin/env bash
# Builds ONNX Runtime Web with only the operators of beaker's models:
#
#   bash beaker-gui/web/ort/build.sh KIND WORK_DIR
#
# KIND is cpu, int8 (cpu with relaxed SIMD and 8-bit arithmetic), jspi or asyncify (both for WebGPU). The result is in
# WORK_DIR/KIND. It takes about an hour on 4 cores.
set -euo pipefail
kind=$1 work=$(realpath -m "$2") here=$(cd "$(dirname "$0")" && pwd)
version=1.31.1
mkdir -p "$work/$kind"
cd "$work"
[ -d ort-src ] || git clone -q --depth 1 --branch "v$version" https://github.com/microsoft/onnxruntime ort-src
python3 -m venv .venv
.venv/bin/pip install -q setuptools flatbuffers cmake==3.31.6 ninja==1.13.0
cd ort-src
git submodule update -q --init --depth 1 cmake/external/emsdk
emscripten=$(python3 - <<'P'
import re, pathlib
text = pathlib.Path("tools/ci_build/build_args.py").read_text()
print(re.search(r'"--emsdk_version", default="([\d.]+)"', text)[1])
P
)
(cd cmake/external/emsdk && ./emsdk install "$emscripten" && ./emsdk activate "$emscripten") > /dev/null
cp "$here/ops.config" "$work/ops.config"
case $kind in
    cpu) options=(--enable_wasm_api_exception_catching) ;;
    int8)
        options=(--enable_wasm_api_exception_catching --enable_wasm_relaxed_simd)
        sed -i '/^com.microsoft/ s/$/,DynamicQuantizeMatMul,MatMulIntegerToFloat,MatMulNBits/;
            /^ai.onnx/ s/$/,ConvInteger,DequantizeLinear,DynamicQuantizeLinear,MatMulInteger,QuantizeLinear/' "$work/ops.config"
        ;;
    jspi) options=(--use_webgpu --enable_wasm_jspi) ;;
    asyncify) options=(--use_webgpu --enable_wasm_api_exception_catching) ;;
esac
[[ " ${options[*]} " != *webgpu* ]] || python3 "$here/gpu_ops.py" . "$work/ops.config"
node=$(echo "$PWD"/cmake/external/emsdk/node/*/bin)
PATH=$work/.venv/bin:$node:$PATH python tools/ci_build/build.py --build_dir "$work/build-$kind" --config Release \
    --skip_submodule_sync --skip_tests --parallel --cmake_generator Ninja \
    --build_wasm --enable_wasm_simd --enable_wasm_threads --target onnxruntime_webassembly \
    --disable_ml_ops --disable_generation_ops --disable_types string float4 float8 optional sparsetensor \
    --include_ops_by_config "$work/ops.config" --enable_reduced_operator_type_support "${options[@]}"
cp "$work/build-$kind"/Release/ort-wasm-*.{mjs,wasm} "$work/$kind"
ls -l "$work/$kind"
