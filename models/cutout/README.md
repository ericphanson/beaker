# Cutout model

The cutout model separates a bird from the background. It gets the part of the photo around a detected bird, and returns the opacity of every pixel. `beaker cutout` and `beaker collage` use it. [Models](../README.md#cutouts) describes how accurate it is.

The current file is `bird-cutout-768` of release [`beaker-cutout-model-v4.1`](https://github.com/ericphanson/beaker/releases/tag/beaker-cutout-model-v4.1). Version 3 is BiRefNet_lite, a model by others, which `beaker cutout --any-subject` still uses.

## Training

| Page or directory | Contents |
|---|---|
| [`training/`](training/README.md) | The network, the data, the code, the commands and the training curves |
| [`training/decisions.md`](training/decisions.md) | Why we trained it like this, and what went wrong |
| [`training/parts/`](training/parts/README.md) | A map of a bird's parts, for which we didn't train a model |
| [`training/results/`](training/results) | The logs, and the results on the test photos |

## Evaluation

| Page or directory | Contents |
|---|---|
| [`evaluation/RESULTS.md`](evaluation/RESULTS.md) | The choice of the model, and the rules that beaker applies to its output ([plan](evaluation/PLAN.md)) |
| [`evaluation/MODELS.md`](evaluation/MODELS.md) | The comparison of existing models |
| [`evaluation/PLAN-small-model.md`](evaluation/PLAN-small-model.md), [`PLAN-legs.md`](evaluation/PLAN-legs.md), [`PLAN-pieces.md`](evaluation/PLAN-pieces.md) | The plans for our own model, for a second version that loses fewer legs, and for loose pieces |
| [`evaluation/OPENED.md`](evaluation/OPENED.md) | Every use of the test photos |
| [`evaluation/labels/`](evaluation/labels), [`checks/`](evaluation/checks), [`reports/`](evaluation/reports) | The answers of the judges, and the complete reports |
