# Tasks for development and CI. CI runs these same recipes.

import? 'beaker-gui/justfile'

# List the recipes
default:
    @just --list

# ── Checks ───────────────────────────────────────────────────

# Check code formatting
fmt-check:
    cargo fmt --all --check

# Format the code
fmt:
    cargo fmt --all

# Run clippy; every warning is an error
clippy target="":
    cargo clippy --all-targets {{ if target != "" { "--target " + target } else { "" } }} -- -D warnings

# Check formatting and run clippy
lint target="": fmt-check (clippy target)

# ── Build and test ───────────────────────────────────────────

# Build the release binary
build-release target="":
    cargo build --release {{ if target != "" { "--target " + target } else { "" } }}

# Run all tests, among them those with the real models
test target="":
    cargo nextest run --cargo-profile fast --all --run-ignored all --no-fail-fast --failure-output=final {{ if target != "" { "--target " + target } else { "" } }}
    cargo test --profile fast --doc {{ if target != "" { "--target " + target } else { "" } }}

# Check that the crates without models also build for web browsers
check-web:
    rustup target add wasm32-unknown-unknown
    cargo check -p beaker-animation -p beaker-collage -p beaker-world -p beaker-tree --target wasm32-unknown-unknown

# Play the same random games natively and as WebAssembly, and compare the check numbers. Needs Node.js
world-same count="200":
    #!/usr/bin/env bash
    set -euo pipefail
    rustup target add wasm32-unknown-unknown
    cargo build --profile fast -p beaker-world --example world
    cargo build --profile fast -p beaker-world --example browser --target wasm32-unknown-unknown
    target="${CARGO_TARGET_DIR:-target}"
    diff <("$target/fast/examples/world" numbers {{ count }}) \
        <(node beaker-world/examples/same.mjs "$target/wasm32-unknown-unknown/fast/examples/browser.wasm" {{ count }})
    node beaker-world/examples/flock.mjs --check
    echo "{{ count }} games are the same"

# Download beaker's models
models:
    cargo run --profile fast --bin beaker -- models --download

# Run the release binary on the example photos
smoke-test target="" device="auto":
    #!/usr/bin/env bash
    set -euo pipefail
    beaker="{{ justfile_directory() }}/target/{{ if target != "" { target + "/" } else { "" } }}release/beaker"
    [ -n "${CARGO_TARGET_DIR:-}" ] && beaker="$CARGO_TARGET_DIR/{{ if target != "" { target + "/" } else { "" } }}release/beaker"
    out=$(mktemp -d)
    trap 'rm -rf "$out"' EXIT
    cp example.jpg example-2-birds.jpg "$out"
    cd "$out"
    set -x
    "$beaker" version
    "$beaker" models --download
    "$beaker" detect --device {{ device }} --close-ups --json . > lines.jsonl
    "$beaker" crop --part=head lines.jsonl
    "$beaker" boxes lines.jsonl
    "$beaker" cutout --device {{ device }} --trim .
    "$beaker" quality --device {{ device }} .
    "$beaker" cull --device {{ device }} --sheet=sheet.html .
    test -s example_crop-head.jpg && test -s example_boxes.jpg && test -s example_cutout.png && test -s sheet.html
    grep verdict lines.jsonl

# Check that the engine, the library and both programs of the GUI compile for browsers (needs `rustup target add wasm32-unknown-unknown`)
web-check:
    cd beaker-engine && cargo fmt --check && cargo clippy --target wasm32-unknown-unknown -- -D warnings
    cd beaker-web && cargo fmt --check && cargo clippy --target wasm32-unknown-unknown -- -D warnings
    cd beaker-gui && cargo clippy --target wasm32-unknown-unknown -- -D warnings
    cd beaker-gui && cargo clippy --target wasm32-unknown-unknown --no-default-features --features page -- -D warnings
    cd beaker-gui && cargo clippy --target wasm32-unknown-unknown --features workers -- -D warnings

# Test how browsers download and open the models, and compare the results for the example photos with the native program. Needs npm and the wasm-bindgen version of beaker-web/Cargo.lock
web-compare browsers="chromium,webkit":
    #!/usr/bin/env bash
    set -euo pipefail
    cargo build --release --bin beaker
    bash evaluation/web/build.sh beaker-web beaker_web target/compare/pkg none
    npm ci --prefix beaker-gui/web --ignore-scripts --no-audit --no-fund
    mkdir -p target/compare/photos
    cp example.jpg example-2-birds.jpg target/compare/photos
    cp beaker-gui/web/models.md5 target/compare
    python3 scripts/pages.py models target/compare
    export NODE_PATH=beaker-gui/web/node_modules
    just web-runtime target/compare/runtime
    node evaluation/web/engine.mjs target/compare/models target/compare/runtime "{{ browsers }}"
    for device in threads thread; do
        node evaluation/web/whole.mjs target/compare/pkg target/compare/models target/compare/runtime \
            target/compare/photos "${CARGO_TARGET_DIR:-target}/release/beaker" 2 "$device" "{{ browsers }}"
    done

# ── Documentation ────────────────────────────────────────────

# Make the plots in models/ from the data in the repository, or only those with the given names
plots *names:
    uv run tools/plots.py {{ names }}

# Draw all designs and backgrounds on one sheet, or only those that have changed since a commit: `just look OLD`
look *args:
    uv run evaluation/looks/look.py {{ args }}

# ── What CI runs ─────────────────────────────────────────────

# Everything
ci target="" device="auto": (lint target) (build-release target) (test target) (smoke-test target device)
    @echo "✓ CI passed"

# Clippy and the unit tests
ci-dev target="": (clippy target)
    cargo nextest run --cargo-profile fast --lib --bins --no-fail-fast --failure-output=final {{ if target != "" { "--target " + target } else { "" } }}
    @echo "✓ Dev CI passed!"
