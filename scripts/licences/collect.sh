#!/bin/bash
# Prints the licences of what is inside the program: the crates, ONNX Runtime and the fonts.
# Needs cargo-about.
set -euo pipefail
cd "$(dirname "$0")/../.."

runtime=$(cargo metadata --format-version 1 --locked |
    grep -o '"manifest_path":"[^"]*ort-sys[^"]*"' | cut -d'"' -f4 | tr -s '\\' /)
version=$(grep -om1 'ms@[0-9.]*' "$(dirname "$runtime")/build/download/dist.tsv")
heading() { printf '\n%s\n%s\n%s\n\n' "$(printf '=%.0s' {1..80})" "$1" "$(printf '=%.0s' {1..80})"; }

cargo about generate --locked --fail --config scripts/licences/about.toml --manifest-path beaker-cli/Cargo.toml \
    scripts/licences/about.hbs
heading "The fonts Noto Sans, Alegreya and National Park"
cat beaker-collage/fonts/README.md <(echo) beaker-collage/fonts/OFL.txt
for file in LICENSE ThirdPartyNotices.txt; do
    heading "ONNX Runtime ${version#ms@}, $file"
    curl -fsSL --retry 5 "https://raw.githubusercontent.com/microsoft/onnxruntime/v${version#ms@}/$file"
done
