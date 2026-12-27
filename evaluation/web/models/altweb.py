"""Times the alternatives for background removal in a browser, on wasm: altweb.py BROWSER THREADS"""

import json
import subprocess
import sys

b, th = sys.argv[1], int(sys.argv[2])


def im(s, k="pixel_values"):
    return {k: ["float32", [1, 3, s, s]]}


emb = {
    "image_embeddings.0": ["float32", [1, 32, 256, 256]],
    "image_embeddings.1": ["float32", [1, 64, 128, 128]],
    "image_embeddings.2": ["float32", [1, 256, 64, 64]],
    "input_boxes": ["float32", [1, 1, 4]],
    "input_points": ["float32", [1, 1, 0, 2]],
    "input_labels": ["int64", [1, 1, 0]],
}
slim = {
    "image_embeddings": ["float32", [1, 256, 64, 64]],
    "image_positional_embeddings": ["float32", [1, 256, 64, 64]],
    "input_points": ["float32", [1, 1, 2, 2]],
    "input_labels": ["int64", [1, 1, 2]],
}
J = [
    ("u2netp", im(320, "input.1")),
    ("seg-nano", im(312)),
    ("seg-nano-boxes", im(312)),
    ("seg-small", im(384)),
    ("seg-small-boxes", im(384)),
    ("seg-medium", im(432)),
    ("seg-medium-boxes", im(432)),
    ("birefnet-512", im(512, "input_image")),
    ("slimsam-vision_encoder", im(1024)),
    ("slimsam-prompt_encoder_mask_decoder", slim),
    ("edgetam-vision_encoder", im(1024)),
    ("edgetam-prompt_encoder_mask_decoder", emb),
    ("mobilesam-vision_encoder", im(1024)),
    ("sam2-tiny-vision_encoder", im(1024)),
]
subprocess.run(
    [
        sys.executable,
        "scripts/drive.py",
        b,
        "8471",
        "res/alt.jsonl",
        *[
            json.dumps(dict(file=f"a/{n}.onnx", model=n, threads=th, count=5, feeds=f))
            for n, f in J
        ],
    ]
)
