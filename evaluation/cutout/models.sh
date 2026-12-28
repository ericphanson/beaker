#!/usr/bin/env bash
# Prepares a rented Ubuntu machine with an NVIDIA GPU for models.py: installs packages, and downloads the models to m/.
# Run it in an empty directory. The other models are downloaded by adapters.py when they are used. Some of them come as
# PyTorch files or with code of their own, so do not run this on a computer that you want to keep.
set -euo pipefail
mkdir -p m
pip install -q --break-system-packages --root-user-action ignore timm einops kornia onnx onnxscript onnxruntime-gpu \
    'opencv-contrib-python-headless<5' polars pandas pyarrow scipy transformers huggingface_hub hydra-core iopath loguru
get() { [ -s "m/$1" ] || curl -fsSL --retry 5 -o "m/$1" "$2"; }
rembg=https://github.com/danielgatis/rembg/releases/download/v0.0.0
hub=https://huggingface.co
for name in isnet-general-use u2net u2netp silueta ben3; do get $name.onnx $rembg/$name.onnx; done
get birefnet-lite-768-8-bit.onnx \
    https://github.com/ericphanson/beaker/releases/download/beaker-cutout-model-v3/birefnet-lite-768-8-bit.onnx
get ormbg.onnx $hub/onnx-community/ormbg-ONNX/resolve/main/onnx/model.onnx
get modnet.onnx $hub/Xenova/modnet/resolve/main/onnx/model.onnx
get ben2.onnx $hub/onnx-community/BEN2-ONNX/resolve/main/onnx/model_fp16.onnx
get inspyrenet.onnx $hub/OS-Software/InSPyReNet-SwinB-Plus-Ultra-ONNX/resolve/main/onnx/model_fp16.onnx
get finegrain.onnx $hub/MarcinEU/finegrain-box-segmenter-ONNX/resolve/main/onnx/model.onnx
sam=$hub/HRusby/mobilesam-onnx/resolve/c67a738797c29b09d4eb593e46578719e67a926f/onnx
get mobilesam-e.onnx $sam/vision_encoder.onnx
get mobilesam-d.onnx $sam/prompt_encoder_mask_decoder.onnx
get slimsam-e.onnx $hub/Xenova/slimsam-77-uniform/resolve/5850ab45f587c112167512ffef949107115e26a0/onnx/vision_encoder.onnx
get slimsam-d.onnx \
    $hub/ArAnirudh/slimsam-77-uniform-boxes/resolve/6a74f508b2cb129eda9f9519d67574f1ec27429f/onnx/prompt_encoder_mask_decoder.onnx
for part in vision_encoder_fp16 prompt_encoder_mask_decoder_fp16; do
    for extension in onnx onnx_data; do
        get $part.$extension $hub/onnx-community/sam3-tracker-ONNX/resolve/main/onnx/$part.$extension
    done
done
clone() { [ -d "$2" ] || { git clone -q "https://github.com/$1/$2" && git -C "$2" checkout -q "$3"; }; }
clone yformer EfficientSAM d525f622e6f640acf5a0fc37c7ca1f243da5bde0
clone yformer EfficientTAM abcd061ebd3cc6e7527d152d75b890126aaa53f6
clone ArgoHA D-FINE-seg 95ee7676d3de8679257296dc59a43e44387bd1f2
(cd EfficientSAM/weights && python3 -m zipfile -e efficient_sam_vits.pt.zip .)
