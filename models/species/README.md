# Species model

The species model names the species of a bird. It combines a network for the picture with another one that predicts how common each species is at the location and date of the photo. `beaker identify` uses it. [Models](../README.md#species) describes how accurate it is.

The current file is [`bird-species-model-v2.1.0`](https://github.com/ericphanson/beaker/releases/tag/bird-species-model-v2.1.0). Version 2 is a smaller network that learned from version 1.

## Training

| Page or directory | Contents |
|---|---|
| [`training/`](training/README.md) | The training of both versions: data, networks, code, commands, results of version 1, and training curves |
| [`training/decisions-v2.md`](training/decisions-v2.md) | Why we trained version 2 like this, and what went wrong |
| [`training/decisions-v1.md`](training/decisions-v1.md) | The same for version 1 |
| [`training/results/`](training/results) | The logs, and the results of version 1 |

`training/` also has the scripts for the tables with the [families](training/README.md#families) and the [size and way of life](training/README.md#size-and-way-of-life) of each species.

## Evaluation

| Page or directory | Contents |
|---|---|
| [`evaluation/RESULTS.md`](evaluation/RESULTS.md) | The test of version 2. Its [plan](../smaller-files/PLAN-smaller-models.md#species-model) also covers the quality model |
| [`evaluation/OPENED.md`](evaluation/OPENED.md) | Every use of the test photos |
| [`evaluation/results/`](evaluation/results) | The results as tables |
