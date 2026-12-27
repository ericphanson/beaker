#!/bin/bash
# Builds engine/build/detect.dylib. The shaders go in as text and are compiled at run time.
# SOURCES tells the prepared files of one version from those of another.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
xxd -i shaders.metal > build/shaders.h
clang++ -DSOURCES="\"$(cat detect.mm onnx.hpp | shasum | cut -c1-40)\"" -std=c++20 -O2 -fobjc-arc -Wall -dynamiclib detect.mm -o build/detect.dylib -framework Metal -framework QuartzCore -framework Foundation
