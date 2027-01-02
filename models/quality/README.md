# Quality model

The quality model scores the technical quality of a photo. It is a small network that copies the scores of [PaQ-2-PiQ](../../archive/paq2piq/README.md). `beaker quality` uses it. [Models](../README.md#quality) describes what we know about its results.

The current file is [`quality-model-v2.1`](https://github.com/ericphanson/beaker/releases/tag/quality-model-v2.1).

## Training

| Page or directory | Contents |
|---|---|
| [`training/`](training/README.md) | The network, the data, the code, the commands and the training curves |
| [`training/decisions.md`](training/decisions.md) | Why we trained it like this, and what went wrong |
| [`training/results/`](training/results) | The logs of the pilots and of both trainings |

## Evaluation

| Page or directory | Contents |
|---|---|
| [`evaluation/RESULTS.md`](evaluation/RESULTS.md) | The test. Its [plan](../smaller-files/PLAN-smaller-models.md#quality-model) also covers the species model |
| [`evaluation/OPENED.md`](evaluation/OPENED.md) | Every use of the test photos |
| [`evaluation/results/`](evaluation/results) | The results as tables |
