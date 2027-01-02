# Detector

The detector finds the birds in a photo, and their heads, eyes and beaks. It also predicts which way each bird is facing, what it is doing, and the habitat in the photo. All commands except `quality` use it. Two additions read what the detector has calculated inside, and only work together with it. [Models](../README.md#detector) describes how accurate all of them are.

| Current file | Purpose |
|---|---|
| [`bird-orientation-detector-v3.1.0`](https://github.com/ericphanson/beaker/releases/tag/bird-orientation-detector-v3.1.0) | The detector, with the poses and habitats |
| [`bird-joints-v1.0.0`](https://github.com/ericphanson/beaker/releases/tag/bird-joints-v1.0.0) | The addition for the joints of birds |
| [`stage-surfaces-v1.0.0`](https://github.com/ericphanson/beaker/releases/tag/stage-surfaces-v1.0.0) | The addition for water, ground and sky |

## Training

| Page or directory | Contents |
|---|---|
| [`training/`](training/README.md) | The training of version 3: network, code, commands and training curves |
| [`training/decisions-v3.md`](training/decisions-v3.md) | Why we trained version 3 like this, and what went wrong |
| [`training/DATA.md`](training/DATA.md) | The photos |
| [`training/joints/`](training/joints/README.md) | The joints: labels, training, criteria and tests |
| [`training/stages/`](training/stages/README.md) | Water, ground and sky: labels, training, criteria and test |
| [`training/details/`](training/details/README.md) | View, contact, activity and light, for which we didn't train a model |
| [`training/results/`](training/results) | The logs of all these trainings |
| [`training/decisions-v2.md`](training/decisions-v2.md) | Why we trained version 2 like this. Its code and logs are in [`archive/detector_v2/`](../../archive/detector_v2/README.md) |

## Evaluation

| Page or directory | Contents |
|---|---|
| [`evaluation/PLAN-small.md`](evaluation/PLAN-small.md) | Version 3 in comparison with version 2: criteria, test results, and thresholds. The scripts and tables are in [`evaluation/small/`](evaluation/small) |
| [`evaluation/RESULTS.md`](evaluation/RESULTS.md) | The rules that beaker applies to the output, such as thresholds and duplicate removal, tested with version 2 ([plan](evaluation/PLAN.md)) |
| [`evaluation/pose/`](evaluation/pose/RESULTS.md) | Poses and habitats, tested with version 2 ([plan](evaluation/pose/PLAN.md)) |
| [`evaluation/OPENED.md`](evaluation/OPENED.md) | Every use of the test photos |
| [`evaluation/labels/`](evaluation/labels) | The answers of the judges |
