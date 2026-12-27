#!/usr/bin/env bash
# Builds a crate for browsers and prints the size of the result:
#
#   bash evaluation/web/build.sh CRATE_DIR WASM_NAME OUTPUT_DIR [LEVEL]
#
# LEVEL is passed to wasm-opt: -O3 (default), -Os or -Oz. `none` skips wasm-opt. THREADS=1 enables the feature `threads`,
# which needs a nightly compiler and, to run, a page that is cross-origin isolated.
set -euo pipefail
crate=$1 name=$2 output=$3 level=${4:--O3}
target=${CARGO_TARGET_DIR:-$crate/target}
# All browsers have had SIMD since March 2023. Resizing uses it.
flags=${WASM_FLAGS--C target-feature=+simd128}
build=(cargo build --quiet --release --target wasm32-unknown-unknown)
if [ -n "${THREADS:-}" ]; then
    flags+=" -C target-feature=+atomics,+bulk-memory -C link-arg=--shared-memory -C link-arg=--import-memory"
    flags+=" -C link-arg=--max-memory=4294967296"
    for name_in_wasm in __wasm_init_tls __tls_size __tls_align __tls_base; do
        flags+=" -C link-arg=--export=$name_in_wasm"
    done
    target=$target/threads
    build=(cargo +nightly "${build[@]:1}" -Z "build-std=panic_abort,std" --features threads --target-dir "$target")
fi
(cd "$crate" && CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS=$flags "${build[@]}")
rm -rf "$output"
wasm-bindgen --target web --no-typescript --out-dir "$output" \
    "$target/wasm32-unknown-unknown/release/$name.wasm"
wasm=$(echo "$output"/*_bg.wasm)
if [ "$level" != none ]; then
    # shellcheck disable=SC2086
    wasm-opt "$level" ${WASM_OPT_FLAGS:-} "$wasm" -o "$wasm.new"
    mv "$wasm.new" "$wasm"
fi
for file in "$output"/*.*; do
    node -e '
        const { readFileSync } = require("node:fs"), { brotliCompressSync, gzipSync } = require("node:zlib");
        const bytes = readFileSync(process.argv[1]);
        console.log([process.argv[1], bytes.length, "gzip", gzipSync(bytes, { level: 9 }).length,
            "brotli", brotliCompressSync(bytes).length].join("\t"));' "$file"
done
