"""Measures what the mask head of RF-DETR Seg costs, by timing the network with and without it in native ONNX Runtime

Also links the alternatives from alt/ to site/a/, as single files, so that altweb.py can time them in a browser.
"""

import os
import time
import numpy as np
import onnx
import onnxruntime as ort


def median_ms(file, inputs, threads, runs=7):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.log_severity_level = 3
    session = ort.InferenceSession(file, options, providers=["CPUExecutionProvider"])
    session.run(None, inputs)
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        session.run(None, inputs)
        times.append((time.perf_counter() - start) * 1e3)
    return sorted(times)[runs // 2]


def link(file, name):
    path = f"site/a/{name}.onnx"
    if not os.path.lexists(path):
        os.symlink(os.path.abspath(file), path)


os.makedirs("site/a", exist_ok=True)
for size, side in (("nano", 312), ("small", 384), ("medium", 432)):
    masks = f"alt/seg-{size}/model.onnx"
    boxes = f"alt/seg-{size}/boxes.onnx"
    if not os.path.exists(boxes):
        onnx.utils.extract_model(
            masks, boxes, ["pixel_values"], ["logits", "pred_boxes"]
        )
    noise = np.random.default_rng(0).normal(size=(1, 3, side, side)).astype(np.float32)
    for threads in (1, 4):
        a, b = (median_ms(f, {"pixel_values": noise}, threads) for f in (masks, boxes))
        print(
            f"{size}, {threads} threads: {a:.0f} ms, without masks {b:.0f} ms",
            flush=True,
        )
    link(masks, f"seg-{size}")
    link(boxes, f"seg-{size}-boxes")
for model in ("edgetam", "sam2-tiny"):  # their weights are in a second file
    for part in ("vision_encoder", "prompt_encoder_mask_decoder"):
        path = f"site/a/{model}-{part}.onnx"
        if not os.path.exists(path):
            onnx.save(onnx.load(f"alt/{model}/{part}.onnx"), path)
link("alt/slimsam/vision_encoder.onnx", "slimsam-vision_encoder")
link("alt/slimsam-boxes/decoder.onnx", "slimsam-prompt_encoder_mask_decoder")
link("alt/mobilesam/vision_encoder.onnx", "mobilesam-vision_encoder")
link("alt/birefnet-512/model_fp16.onnx", "birefnet-512")
link("alt/u2netp/model.onnx", "u2netp")
