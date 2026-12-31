#!/bin/bash
# Prints the licences of what is inside the program: the crates, ONNX Runtime and the fonts. With the argument `gui`, it
# prints those of the GUI, and with `web` those of the website, which also contains a model by others.
# Needs cargo-about.
set -euo pipefail
cd "$(dirname "$0")/../.."

heading() { printf '\n%s\n%s\n%s\n\n' "$(printf '=%.0s' {1..80})" "$1" "$(printf '=%.0s' {1..80})"; }
fetch() { curl -fsSL --retry 5 "https://raw.githubusercontent.com/$1"; }
crates() {
    cargo about generate --locked --fail --config scripts/licences/about.toml "$@" scripts/licences/about.hbs
}

case "${1:-}" in
# beaker-engine only uses libm, which the GUI has, too
web) crates --manifest-path beaker-gui/Cargo.toml --target wasm32-unknown-unknown ;;
gui) crates --manifest-path beaker-gui/Cargo.toml ;;
*) crates --manifest-path beaker-cli/Cargo.toml ;;
esac
if [ -n "${1:-}" ]; then
    heading "The fonts Literata and Source Sans 3"
    cat beaker-gui/fonts/README.md <(echo) beaker-gui/fonts/OFL.txt
fi
if [ "${1:-}" = web ]; then
    version=$(node -p "require('./beaker-gui/web/package.json').dependencies['onnxruntime-web']")
    heading "fzstd"
    fetch 101arrowz/fzstd/master/LICENSE
    heading "PaQ-2-PiQ, the model that scores the technical quality of photos"
    fetch baidut/paq2piq/48c91e844e9f7a768f6ddcfc744dddfdd1160fea/LICENSE.md
else
    runtime=$(cargo metadata --format-version 1 --locked |
        grep -o '"manifest_path":"[^"]*ort-sys[^"]*"' | cut -d'"' -f4 | tr -s '\\' /)
    version=$(grep -om1 'ms@[0-9.]*' "$(dirname "$runtime")/build/download/dist.tsv")
fi
heading "The fonts Noto Sans, Alegreya and National Park"
cat beaker-collage/fonts/README.md <(echo) beaker-collage/fonts/OFL.txt
for file in LICENSE ThirdPartyNotices.txt; do
    heading "ONNX Runtime ${version#ms@}, $file"
    fetch "microsoft/onnxruntime/v${version#ms@}/$file"
done
