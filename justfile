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
    cargo nextest run --cargo-profile fast --all --run-ignored all -E 'not test(=cutout::tests::speed)' --no-fail-fast --failure-output=final {{ if target != "" { "--target " + target } else { "" } }}
    cargo test --profile fast --doc {{ if target != "" { "--target " + target } else { "" } }}

# Check that the collage maker also builds for web browsers
check-web:
    rustup target add wasm32-unknown-unknown
    cargo check -p beaker-collage --target wasm32-unknown-unknown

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

# Check that the library and the window compile for browsers (needs `rustup target add wasm32-unknown-unknown`)
web-check:
    cd beaker-web && cargo fmt --check && cargo clippy --target wasm32-unknown-unknown -- -D warnings
    cd beaker-gui && cargo clippy --target wasm32-unknown-unknown -- -D warnings

# ── What CI runs ─────────────────────────────────────────────

# Everything (REQUIRED before a pull request)
ci target="" device="auto": (lint target) (build-release target) (test target) (smoke-test target device)
    @echo "✓ CI passed"

# Clippy and the unit tests (REQUIRED before pushing)
ci-dev target="": (clippy target)
    cargo nextest run --cargo-profile fast --lib --bins --no-fail-fast --failure-output=final {{ if target != "" { "--target " + target } else { "" } }}
    @echo "✓ Dev CI passed! Run 'just ci' before finalizing PR."
