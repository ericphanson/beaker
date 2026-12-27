#!/usr/bin/env bash
# Installs what the scripts in this directory need on an Ubuntu machine that already has rustup:
#
#   bash evaluation/web/setup.sh [TOOLS_DIR]     # default: ~/web-tools
#   . ~/web-tools/env.sh
#
# Versions are pinned, and downloads are checked against their published checksums. Safe to run again.
set -euo pipefail
tools=${1:-$HOME/web-tools}
mkdir -p "$tools/npm"
cd "$tools"

NODE=26.15.1 BINDGEN=0.2.131 BINARYEN=134.a NIGHTLY=nightly
BINDGEN_SHA=98086fb6ceb07d67906c476c7d1ea86fa1a0c6b8ccf5d1023acdaf7088fec862
BINARYEN_SHA=1d36402f83ccef82f7d53ed5cc4a1f55b73b4e9e141e469397cdcdc33d46f6dd

fetch() { # URL SHA256 DIRECTORY
    [ -d "$3" ] && return
    curl -fsSL "$1" -o "$3.tmp"
    echo "$2  $3.tmp" | sha256sum --check --quiet
    mkdir "$3"
    tar xf "$3.tmp" -C "$3" --strip-components 1
    rm "$3.tmp"
}

install_node() {
    local file=node-v$NODE-linux-x64.tar.xz url=https://nodejs.org/dist/v$NODE
    fetch "$url/$file" "$(curl -fsSL "$url/SHASUMS256.txt" | sed -n "s/  $file\$//p")" node
    export PATH=$tools/node/bin:$PATH
    cd npm
    npm install --ignore-scripts --no-audit --no-fund --save-exact \
        playwright@1.66.1 onnxruntime-web@1.31.1 >/dev/null
    npx playwright install --with-deps chromium firefox webkit >/dev/null 2>&1
}

wasm_bindgen=https://github.com/wasm-bindgen/wasm-bindgen/releases/download/$BINDGEN
binaryen=https://github.com/WebAssembly/binaryen/releases/download/version_$BINARYEN
fetch "$wasm_bindgen/wasm-bindgen-$BINDGEN-x86_64-unknown-linux-musl.tar.gz" $BINDGEN_SHA bindgen
fetch "$binaryen/binaryen-version_$BINARYEN-x86_64-linux.tar.gz" $BINARYEN_SHA binaryen
rustup target add wasm32-unknown-unknown >/dev/null 2>&1
# Only for wasm with threads, which needs the standard library compiled with atomics
rustup toolchain install $NIGHTLY --profile minimal -c rust-src -t wasm32-unknown-unknown >/dev/null 2>&1
(install_node)
# For window.mjs: Firefox only has WebGL with Mesa's drivers and a display
apt-get install -y -qq libegl1 libgl1 libgl1-mesa-dri libgles2 xvfb >/dev/null 2>&1

cat > env.sh <<F
export PATH=$tools/bindgen:$tools/binaryen/bin:$tools/node/bin:\$PATH
export WEB_TOOLS=$tools NODE_PATH=$tools/npm/node_modules
F
# shellcheck source=/dev/null
. ./env.sh
node --version
wasm-bindgen --version
wasm-opt --version
npx --prefix npm playwright --version
