#!/usr/bin/env bash
# Prepares a fresh Ubuntu machine for the scripts in this directory, in about 5 minutes. Run it as root; it installs packages.
#
#   bash evaluation/web/models/setup.sh WORK_DIR PHOTO_DIR
#
# WORK_DIR then has the models, ONNX Runtime Web, the browsers and a link to these scripts. Versions are pinned.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"
work=$(cd "$1" && pwd)
photos=$(cd "$2" && pwd)
cd "$work"
mkdir -p log out res site/m site/in full variants alt bench/m in ref npm released
ln -sfn "$here" scripts
ln -sfn "$here/run.html" site/run.html
ln -sfn "$here/sw.js" bench/sw.js

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq curl git build-essential pkg-config wabt >/dev/null
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=$HOME/.local/bin:$HOME/.cargo/bin:$PATH

python() {
    [ -d .venv ] || uv venv -q --python 3.12 .venv
    uv pip install -q -p .venv/bin/python -r scripts/requirements.txt
    .venv/bin/playwright install --with-deps chromium firefox webkit
}
runtime() { # ONNX Runtime Web, checked against the checksum in the npm registry
    cd npm
    curl -fsSLO https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-1.31.1.tgz
    echo "e46787f9b590f87c4cd74cfb7ab1a5b16aabcabc0c6d2be6ff5b6422c2934f8f20d1f235f555d5542e37e6de2ded5b0f75241e4bb366b993d7ad0ef793cd9447  onnxruntime-web-1.31.1.tgz" | sha512sum --check --quiet
    tar xzf onnxruntime-web-1.31.1.tgz
    cp -r package/dist ../site/ort
}
kernel() {
    command -v rustup >/dev/null || curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal
    rustup target add wasm32-unknown-unknown
    rustc --edition 2021 -C opt-level=3 -C panic=abort -C strip=symbols -C target-feature=+simd128 \
        --crate-type cdylib --target wasm32-unknown-unknown -o site/kernel.wasm scripts/kernel/lib.rs
}
models() {
    local release=https://github.com/ericphanson/beaker/releases/download
    get() { curl -fsSL --retry 3 -o "$2" "$release/$1"; }
    get bird-orientation-detector-v2.0.0/bird-orientation-detector-v2.0.0.onnx site/m/detect.onnx
    get bird-species-model-v1.0.0/bird-species-model-v1.0.0.onnx site/m/species.onnx
    get beaker-cutout-model-v3/birefnet-lite-768-8-bit.onnx site/m/cutout.onnx
    get quality-model-v1/quality-dynamic-int8.onnx site/m/quality.onnx
    get bird-orientation-detector-v2.0.0/bird-orientation-detector-v2.0.0-32-bit.onnx full/detect.onnx
    get bird-species-model-v1.0.0/bird-species-model-v1.0.0-32-bit.onnx full/species.onnx
    get beaker-cutout-model-v2/birefnet-lite-768.onnx full/cutout.onnx
}
python >log/python.log 2>&1 &
runtime >log/runtime.log 2>&1 &
kernel >log/kernel.log 2>&1 &
models >log/models.log 2>&1 &
(cd alt && bash ../scripts/fetch_alt.sh) >log/alt.log 2>&1 &
for job in $(jobs -p); do
    wait "$job" || echo "a part of the setup failed, see $work/log"
done

# The names under which beaker caches its models
for pair in detect:bird-orientation-detector-v2.0.0-2584a6a18bbea49020e3568943784044 \
    species:bird-species-model-v1.0.0-d21f1df4a77821702f722920355fee03 \
    cutout:birefnet-lite-768-8-bit-466128ea8a8ad1c282b6338b65ef0d05 \
    quality:quality-model-v1-8691fda05ee55c8552c412e5e62551cb; do
    ln -sf "$work/site/m/${pair%%:*}.onnx" "released/${pair#*:}.onnx"
done
.venv/bin/python scripts/fix_quality.py site/m/quality.onnx site/m/quality-fixed.onnx
.venv/bin/python scripts/webgpu_graphs.py site/m --released released
for m in detect species cutout quality; do
    ln -sf "../../site/m/$m.gpu-f32.onnx" "../../site/m/$m.gpu-f16.onnx" bench/m/
    ln -sf "../../site/m/$m.onnx" bench/m/
done
ln -sf ../../site/m/quality-fixed.onnx bench/m/quality.onnx
ln -sfn ../site/ort bench/ort
[ -s in/photos.txt ] || .venv/bin/python -c "
import glob, random, sys
photos = sorted(glob.glob(sys.argv[1] + '/*.jpg'))
random.Random(20261227).shuffle(photos)
print('\n'.join(photos[:100]))" "$photos" >in/photos.txt
echo "ready: $work"
