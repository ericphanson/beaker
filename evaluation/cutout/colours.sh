#!/usr/bin/env bash
# Runs the variants of the colour estimate on the photos of a part whose colours are known, on this machine.
#
#   DATA=FOLDER colours.sh PART [NAME...]    all of these, or some; what is there stays
#
# The programs are those of gpu.sh. The levels are off, because the model file already gives the opacity.
set -euo pipefail
: "${DATA:?is the folder with the photos}"
cd "$(dirname "$0")"
part=$1
shift
while read -r variant set_; do
    [ $# -eq 0 ] || [[ " $* " = *" $variant "* ]] || continue
    [ ! -e "$DATA/runs/$variant/$part/colours.parquet" ] || continue
    program=beaker-variants
    [ "$variant" != after ] || program=beaker-after
    ONNX_MODEL_CACHE_DIR=$DATA/bin/models nice uv run --with-requirements score.py python -I score.py \
        --data "$DATA" colours "$variant" "$part" --beaker "$DATA/bin/$program" \
        --threads "${THREADS:-4}" --set "low=0,high=1,$set_" </dev/null
done <<'LIST'
after near=4
after-colour-photo color=photo
after-colour-nearest color=nearest
after-colour-wide color=wide
after-colour-local color=local
colour-block-4 block=4
colour-block-16 block=16
colour-reach-2 reach=2
colour-reach-10 reach=10
colour-near-1 near=1
colour-near-2 near=2
colour-near-8 near=8
LIST
