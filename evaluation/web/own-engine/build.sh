#!/usr/bin/env bash
# Compiles the engine: bash build.sh OUTPUT_DIR
#
# There is one file for each kind of browser: with several threads or with one, and with relaxed SIMD, which has one instruction for
# "multiply and add", or without it. Threads need a standard library that was compiled for them. Rust has one for the target
# wasm32-wasip1-threads, of which the engine uses nothing else: the file imports only what engine.js provides.
set -euo pipefail
mkdir -p "$1"
output=$(realpath "$1")
cd "$(dirname "$0")"
target=${CARGO_TARGET_DIR:-target}
options="-Clink-arg=--import-memory -Clink-arg=--export=__stack_pointer -Clink-arg=--export=__heap_base -Clink-arg=-zstack-size=65536"
build() { # name, target, features
  RUSTFLAGS="$options -Ctarget-feature=$3 ${EXTRA:-}" cargo build --quiet --release --target "$2"
  cp "$target/$2/release/own_engine.wasm" "$1.wasm"
}
build "$output/one" wasm32-unknown-unknown +simd128
build "$output/one-relaxed" wasm32-unknown-unknown +simd128,+relaxed-simd
build "$output/threads" wasm32-wasip1-threads +simd128
build "$output/threads-relaxed" wasm32-wasip1-threads +simd128,+relaxed-simd
