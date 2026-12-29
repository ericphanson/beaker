# How the species model was trained, and why

This chapter explains the decisions behind the model of `beaker identify` in beaker 0.7, which Macs still use. Since version 0.8, browsers, Linux and Windows use a [smaller version](small-species.md) that learned from it. Complete results and commands are in the [README of the model](../../identify/README.md).

Claude, an AI model, made these decisions on 25 and 26 December 2026 with little supervision. Species identification was on the project's wish list, and the author had set the overall budget for GPUs.

## In short

| | |
|---|---|
| Image network | DINOv2 ViT-S/14 with registers |
| Starting weights | Meta's pretrained weights |
| Location network | 4 million parameters, trained from scratch |
| Photos | 779,386 of 7,306 species |
| Training | 9 million samples at 224 px, then 1.9 million at 336 px |
| GPU and time | RTX 4090, 130 minutes |
| Cost | about $3.20, including data and tests |
| Result | 87.2% correct without and 92.8% with location (balanced test photos) |

A sample is one photo shown to the network once. The most important decision was to use the location. It increased the accuracy by 5.5 percentage points, while the better of two networks and the larger input were worth about one point each.

## The problem

Beaker 0.6 found birds but couldn't identify them. These were the requirements at the start:

- **Worldwide coverage.** Users travel, so the model should know thousands of species instead of the 1,486 birds in the iNat21 dataset, as long as the accuracy didn't suffer.
- **Calibrated answers.** Beaker should report the species if it's sure, and otherwise the genus, the family, or only "bird".
- **A small model that runs on a CPU.** The goal was a file of 25 to 60 MB, based on weights with a permissive license.
- **Limited cost.** We had $6 and about four hours.

We didn't set a goal for the accuracy.

## Why DINOv2

The plan named DINOv2 ViT-S, ConvNeXt-Tiny and EfficientNetV2-S as examples, and asked for a brief comparison of two networks. We trained the first two for 650,000 samples each, on 120,158 photos of 1,133 species, with the same settings (224 px, CPU time with four threads):

| Network | Correct | CPU time |
|---|---|---|
| DINOv2 ViT-S | 83.6% | 36 ms |
| ConvNeXt-Tiny | 82.6% | 25 ms |

We chose DINOv2 because it was more accurate. With a single run each, one point is weak evidence. We didn't record why we left out EfficientNetV2-S.

We only measured the speed of native code, as the plan had asked. In the later browser version of beaker, some networks with convolutions are 3 to 8 times as fast as this model with one thread.

## The data

**Source.** iNaturalist publishes its observations with photos, locations and dates. We used "research-grade" observations, for which several users agree on the species, with photos under CC0, CC BY or CC BY-NC.

**Why 7,306 species?** These are all species with at least 30 training photos. We set this limit before we knew how many species it would include, and we didn't record why. A limit of 50 would have left 6,486 species, and a limit of 100, 5,380. We counted the photos before the detector dropped those in which it found no bird, so some species have fewer. The great spotted kiwi went from 32 to 8.

**Why at most 130 photos per species?** The first plan suggested a limit of about 100 to 150, spread over photographers, places and dates. There are 34 million photos of these species, so some limit was necessary. We didn't compare different limits or record why we chose 130.

**Split by photographer.** 12% of the photographers are in the test set, 6% in the validation set, and the others in the training set. The split was a requirement from the start. We didn't record the reason for the percentages.

There are two kinds of validation and test photos: a few of each species ("balanced"), and a random sample in which common birds dominate ("natural").

**Large photos.** Crops of distant birds from the 500 px version of a photo are small, so we downloaded all 948,022 photos with 1,024 px. We cropped the birds with a half-trained version of the new detector, because `beaker identify` also gets its crops from the detector. If a photo showed several birds, we used the main one, although the label may belong to another one.

## The recipe

**Two input sizes.** From the start, the training script was meant to begin with small inputs, which train twice as fast (1,700 instead of 790 photos per second), and to finish with larger ones. In a pilot with 1,133 species, 200,000 samples at 336 px increased the accuracy from 83.6% to 86.2%. We then did the same in the real training, although the larger input doubles the time per bird. There, the gain was smaller: 87.5% to 88.4%. We didn't continue at 224 px for comparison, so a part of both gains may come from the additional training. Why we chose 336 px isn't recorded.

**Settings that we didn't compare.** These include the learning rate (0.001, and 0.0003 at 336 px), label smoothing, the averaging of the weights, and the augmentation (random crops, rotation, blur and color). We didn't record our reasons. The batch size is 384 because 512 didn't fit into the memory of the GPU.

**Location network.** Few species occur everywhere, so the location rules out many wrong answers. The plan allowed a table on a grid or a small network such as [SINR](https://arxiv.org/abs/2306.02564). We didn't record why we chose the network. It takes the location and the date, and was trained on 29 million observations. We left out locations with an error of more than 30 km, because they say little.

We first trained a version with 1.5 million parameters. The correct species was among its first 100 for 90.5% of the observations, compared to 91.7% for the version with 4.1 million. That version was also trained longer (10 passes instead of 8, with smaller batches), so its size may not be the only reason. Together with the half-trained image network, it was better by 0.25 points on balanced and 0.1 points on natural validation photos, so we kept it.

**8 bits.** With 32 bits, the file has 115 MB, and with 8 bits, 30 MB. Calculating in 8 bits as well was 1.7 times as fast on a half-trained model, but 2.5% of the answers changed. So we only store the weights in 8 bits, which changed 4 of 1,000 answers.

## How long

The first run had 9 million samples, or 11.5 passes through the photos, and the second one 1.9 million. We didn't record why. The limits were the budget and the four hours.

![Loss, accuracy and learning rate during the two runs. The accuracy reaches 93% on training photos in the first run, and 88.4% on validation photos after the second.](../models/species-training.svg)

The training script didn't use the validation photos until the end of a run. We only tested one checkpoint by hand, after 3.8 million samples: 85.3% of the balanced validation photos were correct, compared to 87.5% at the end. So the rest of the run helped.

## From probabilities to answers

The probability of a genus or family is the sum of the probabilities of its species. We fitted two temperatures and the weight of the location on the validation photos. For each rank, the threshold is the lowest one at which at least 90%, 95% or 98% of the validation answers were correct.

We first suggested 95% as the default without a location and 98% with one, but then chose 98% for both. At 95%, a probability of 42% is enough for a species name if the location is known, so a name could be little more than a guess. The price is that fewer birds get a name: 70% instead of 85% of the natural test photos without a location. We later removed the 90% setting, because with a location, it also gave a species name to 99% of the birds that the model doesn't know.

## What gave us confidence, and what were the risks

We didn't write down what we expected. Before the long run, we only had a short test of the training script and the pilots, which had reached 86% with 1,133 species. We tested the evaluation and the export during the long run.

BioCLIP 2, a much larger public model, was our reference, but we only compared it during and after the training. Without training on our species, it got 69.9% of the balanced and 84.6% of the natural test photos right.

| Risk | What we did | What happened |
|---|---|---|
| Overconfident answers | Fitted temperatures, thresholds per rank | 98% setting: 98.0% correct without and 98.3% with location (natural photos) |
| Species that the model doesn't know | Added test photos of 3,356 such species during the training | Not solved: at the 98% setting, 9% get a wrong species name without and 11% with location |
| Location rules out the right species | Spread part of the probability over all species | No species is ruled out, but some island species are mistaken for common relatives |
| Wrong location | Swapped the locations of validation photos | 79% correct on natural photos, compared to 87% without location. Added `--ignore-location` |
| Wrong labels | Looked at 48 confident mistakes | About 18 were errors of the label |

## The test had no written plan

Beaker's [test protocol](../../evaluation/README.md#protocol) requires a plan with criteria before anybody opens the test photos. We had committed this protocol two hours earlier, for beaker's hand-written rules, and didn't record why we didn't apply it here. So there were no criteria that the model could have failed, and there are no confidence intervals.

We scored the final model on the test photos once. However, several technical checks had used test photos before: dry runs of the evaluation with unfinished networks and with BioCLIP 2, and checks of the exported files. We made our choices on validation photos, except for the decision against 8-bit calculations, which came from a check with 400 test photos.

Later, we noticed that 7,530 of the 9,335 test photos of unknown species are by photographers who also have training photos, so this part of the test isn't independent.

## Mistakes on the way

- 925 of the 7,306 English names were wrong or unusual, because we took the first name in iNaturalist's table. We corrected them before the release.
- The first model file claimed the Apache license of DINOv2. We changed that to non-commercial use, because most of the training photos are under CC BY-NC.
- The training logs were in a temporary directory and were lost. We recovered 27 of 178 lines from the terminal output.

## What we would do differently

- Write the plan for the test first, with criteria and intervals.
- Evaluate on validation photos regularly during the training.
- Count the photos per species after the detection.
- Repeat a comparison if the difference is only one point, and measure the speed in browsers, too.

We don't know whether more photos per species, a longer training or another network would have been better.
