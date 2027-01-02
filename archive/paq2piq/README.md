# PaQ-2-PiQ

This directory exports PaQ-2-PiQ to ONNX. It was the model behind `beaker quality` until beaker 0.7. It scores the technical quality of a whole photo. We didn't train it, and it isn't specific to birds. [models/README.md](../../models/README.md#quality) describes what we know about its results.

[`models/quality/training/`](../../models/quality/training/README.md) has the training code of a much smaller network that copies its scores, which beaker has used since version 0.8.

## Source code

paq2piq comes from:

- repo: https://github.com/baidut/paq2piq
- commit: 48c91e844e9f7a768f6ddcfc744dddfdd1160fea
- license: MIT

## Pretrained model

Supplied by paq2piq, `RoIPoolModel-fit.10.bs.120.pth`.

## Steps

1. download model
2. `uv run python export.py` - creates `RoIPoolModel.onnx`
3. `uv run run_onnx.py` - check onnx model works
4. quantize: ONNX Runtime's `quantize_dynamic(..., weight_type=QuantType.QUInt8)`, last done with
   [`quantizations/quality.py`](https://github.com/ericphanson/beaker/tree/221631b/quantizations/quality.py)
5. Can use this with `run_onnx.py` to check results
