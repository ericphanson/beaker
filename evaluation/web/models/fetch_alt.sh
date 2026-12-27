#!/usr/bin/env bash
# Downloads other models for background removal into the current directory. Revisions are pinned.
set -euo pipefail
get() { # DIRECTORY REPOSITORY REVISION FILE [NAME]
    mkdir -p "$1"
    [ -s "$1/${5:-$4}" ] || curl -fsSL --retry 3 -o "$1/${5:-$4}" "https://huggingface.co/$2/resolve/$3/onnx/$4"
}
get seg-nano Younicorn/rf-detr-seg-nano-ONNX 23de68c72e31ae35373be9a4f5b582a03097c987 model.onnx
get seg-small Younicorn/rf-detr-seg-small-ONNX 6d296b3922367529922291eb5497791f6e1ee40a model.onnx
get seg-medium Younicorn/rf-detr-seg-medium-ONNX 71280b307fa1cacf57c3b60768a09260e3eecfd4 model.onnx
get birefnet-512 studioludens/birefnet-lite-512 962e67969ec6acec9c19fab76acee4f5e22e990c model_fp16.onnx
for part in vision_encoder prompt_encoder_mask_decoder; do
    get slimsam Xenova/slimsam-77-uniform 5850ab45f587c112167512ffef949107115e26a0 $part.onnx
    get mobilesam HRusby/mobilesam-onnx c67a738797c29b09d4eb593e46578719e67a926f $part.onnx
    for extension in onnx onnx_data; do
        get edgetam onnx-community/EdgeTAM-ONNX 9c77c7bff7fd0f3079585fa17af7f730ddc531ed $part.$extension
        get sam2-tiny onnx-community/sam2.1-hiera-tiny-ONNX b9034919d2d898944252ac8984061e0efa48ed21 $part.$extension
    done
done
get slimsam-boxes ArAnirudh/slimsam-77-uniform-boxes 6a74f508b2cb129eda9f9519d67574f1ec27429f \
    prompt_encoder_mask_decoder.onnx decoder.onnx
mkdir -p u2netp
[ -s u2netp/model.onnx ] || curl -fsSL -o u2netp/model.onnx \
    https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx
