#!/usr/bin/env bash
# Runs beaker on the photos of a part on a rented GPU. The machine is rented before and terminated after,
# with tools/pod.py, which also explains the credentials.
#
#   gpu.sh push POD PART             photos, labels, programs and models
#   gpu.sh fetch POD PART            photos and labels from Bunny instead, by a link that ends in an hour
#   gpu.sh build POD COMMIT          build beaker there as of this commit
#   gpu.sh run POD PART VARIANT [SET] [-- OPTIONS]
#                                    cut out, measure, and fetch the results into DATA/runs/VARIANT/PART;
#                                    SET is for a build of variants.patch, such as margin=0.5, or `after`,
#                                    or `at=COMMIT` for a program built there, which keeps its own boxes
#   gpu.sh all POD PART [NAME...]    run what variants.txt lists, or these of it; what is there stays
#   gpu.sh times POD PART VARIANT [SET] [-- OPTIONS]
#                                    seconds per photo, with nothing else running
#
# DATA is the folder with the photos. DATA/bin holds three programs: beaker-base, built from commit 94b289a;
# beaker-variants, from the same commit with variants.patch; and beaker-after, with the rules of commit 403049d.
# Beside them are the libonnxruntime_providers_*.so of `cargo build --features cuda`, and in models/ the files
# of beaker's cache of models.
set -euo pipefail
: "${DATA:?is the folder with the photos}"
here=$(cd "$(dirname "$0")" && pwd)
pod() { "$here/../../../tools/pod.py" "$@"; }
libraries() {
    # ONNX Runtime wants CUDA 13, which needs a driver of version 580 or later.
    pod ssh "$name" 'pip install -q --break-system-packages --root-user-action ignore \
        onnx opencv-python-headless polars scipy "numpy>=2" && pip install -q --break-system-packages \
        --root-user-action ignore --no-deps nvidia-cublas nvidia-cuda-runtime nvidia-cudnn-cu13'
}
command=$1 name=$2 part=$3
shift 3

case $command in
fetch)
    link=$("$here/../../../tools/bunny.py" sign evaluation --hours 1)
    pod ssh "$name" 'mkdir -p /root/data'
    # The link goes through a pipe, so that no list of processes shows it.
    for file in "cutout-$part.tar.sha256" "cutout-$part.tar"; do
        printf 'url = "%s/%s"\n' "$link" "$file" | pod ssh "$name" "curl -sSfK - -o /root/$file"
    done
    # This also finds a faulty machine: one read the same file differently each time.
    pod ssh "$name" "cd /root && echo \"\$(cat cutout-$part.tar.sha256)  cutout-$part.tar\" | sha256sum -c --quiet && \
        tar -xf cutout-$part.tar -C data --strip-components 1 && rm cutout-$part.tar*"
    ;;
build)
    commit=$part
    pod push "$name" "$here/score.py" "$here/files.parquet" /root/
    libraries
    # shellcheck disable=SC2016 # the variables are the pod's
    pod ssh "$name" 'mkdir -p /root/data /root/bin/models; mv /root/score.py /root/files.parquet /root/data/
        command -v ~/.cargo/bin/cargo >/dev/null || curl -sSf https://sh.rustup.rs | sh -s -- -y -q --profile minimal'
    pod ssh "$name" "rm -rf /root/code && mkdir /root/code"
    # Earlier commits have all of beaker in one folder.
    code=$(cd "$here/../../.." && git ls-tree --name-only "$commit" beaker beaker-cli)
    # shellcheck disable=SC2086 # one or two folders
    git -C "$here/../../.." archive "$commit" $code Cargo.toml Cargo.lock README.md |
        pod ssh "$name" 'tar -xm -C /root/code'
    pod ssh "$name" "cd /root/code && CARGO_TARGET_DIR=/root/target ~/.cargo/bin/cargo build -q --release --locked \
        --features cuda && cp -L /root/target/release/beaker /root/bin/beaker-$commit && \
        cp -L /root/target/release/libonnxruntime_providers_*.so /root/bin/"
    ;;
push)
    archive=$(mktemp --suffix .tar)
    trap 'rm -f "$archive"' EXIT
    tar -cf "$archive" -C "$DATA" --exclude 'inat-*' "$part/photos" "$part/labels" "small/$part"
    tar -rf "$archive" -C "$here" score.py files.parquet
    pod ssh "$name" 'mkdir -p /root/data'
    pod push "$name" "$archive" /root/part.tar
    sum=$(md5sum <"$archive")
    [ "$(pod ssh "$name" 'md5sum </root/part.tar')" = "$sum" ] || { echo "damaged on the way" >&2; exit 1; }
    pod ssh "$name" 'tar -xf /root/part.tar -C /root/data && rm /root/part.tar'
    pod push "$name" "$DATA/bin" /root/
    (cd "$DATA/bin" && find . -type f -exec md5sum {} +) | pod ssh "$name" 'cd /root/bin && md5sum -c --quiet && chmod +x beaker-*'
    libraries
    ;;
run | times)
    variant=$1
    shift
    set_="" own="" boxes=runs/boxes/$part.jsonl
    if [ $# -gt 0 ] && [ "$1" != -- ]; then set_=$1; shift; fi
    case $set_ in
    "") program=beaker-base ;;
    after) program=beaker-after set_="" ;;
    at=*) program=beaker-${set_#at=} set_="" own=--own-boxes boxes="" ;;
    *) program=beaker-variants ;;
    esac
    commit=$(git -C "$here" rev-parse --short HEAD)
    [ -z "$own" ] || commit=${program#beaker-}
    # ONNX Runtime would start a thread per core of the host.
    more="--jobs ${JOBS:-3}" after="python3 -I score.py --data /root/data measure $variant $part"
    [ "$command" = run ] || more="" after=true
    pod ssh "$name" "cd /root/data && export ONNX_MODEL_CACHE_DIR=/root/bin/models \
        LD_LIBRARY_PATH=\$(python3 -c 'import glob, site; print(\":\".join(d for p in site.getsitepackages() for d in sorted(glob.glob(p + \"/nvidia/*/lib\"), key=lambda d: \"cu13\" not in d)))') && \
        python3 -I score.py --data /root/data $command $variant $part --beaker /root/bin/$program \
            --device cuda --threads 2 $more --commit $commit --set '$set_' $own $* && $after"
    pod ssh "$name" "tar -cf - -C /root/data runs/$variant/$part $boxes" | tar -xf - -C "$DATA"
    ;;
all)
    while read -r variant set_ options; do
        [[ $variant = [a-z]* ]] || continue
        [ $# -eq 0 ] || [[ " $* " = *" $variant "* ]] || continue
        [ ! -e "$DATA/runs/$variant/$part/facts.parquet" ] || continue
        [ "$set_" != - ] || set_=""
        # shellcheck disable=SC2086 # options are several words
        "$0" run "$name" "$part" "$variant" ${set_:+"$set_"} -- ${options//MODELS//root/bin/models} </dev/null
    done <"$here/variants.txt"
    ;;
*)
    sed -n '2,16p' "$0"
    exit 1
    ;;
esac
