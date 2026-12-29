#!/usr/bin/env bash
# Times every model in every browser on wasm, and saves the answers to compare them with compare.py. Start serve.py on port 8471 first:
#
#   bash scripts/matrix.sh THREADS COUNT [BROWSERS] [MODELS]
set -euo pipefail
threads=$1 count=$2
for browser in ${3:-chromium firefox webkit}; do
    for model in ${4:-quality species detect cutout}; do
        file=$model runs=$count
        [ "$model" = quality ] && file=quality-fixed
        [ "$model$threads" = cutout1 ] && runs=3
        .venv/bin/python scripts/drive.py "$browser" 8471 res/matrix.jsonl \
            "{\"file\":\"m/$file.onnx\",\"model\":\"$model\",\"threads\":$threads,\"count\":$runs,\"save\":\"$browser-t$threads-$model\"}"
    done
done
