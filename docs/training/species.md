# How the species model was trained, and why

This chapter explains the decisions behind the model of `beaker identify` in beaker 0.7. The complete results and the commands are in the [README of the model](../../identify/README.md).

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

A sample is one photo shown to the network once. The decision that mattered most was to use the location. It increased the accuracy by 5.5 points, while the better of two networks and the larger input were worth about one point each.

## The problem

Beaker 0.6 found birds but couldn't identify them. These were the requirements at the start:

- **Worldwide coverage.** Users travel, so we wanted thousands of species instead of the 1,486 birds in the iNat21 dataset, as long as the accuracy didn't suffer.
- **Calibrated answers.** Beaker should report the species if it's sure, and otherwise the genus, the family, or only "bird".
- **A small model that runs on a CPU.** The goal was a file of 25 to 60 MB, based on weights with a permissive license.
- **Limited cost.** We had $6 and about four hours.

We didn't set a goal for the accuracy, and we didn't write down what we expected.

## Why DINOv2

The plan named three candidates: DINOv2 ViT-S, ConvNeXt-Tiny and EfficientNetV2-S. We trained the first two for 650,000 samples each, on 120,158 photos of 1,133 species, with the same settings:

| Network | Correct | CPU time at 224 px |
|---|---|---|
| DINOv2 ViT-S | 83.6% | 36 ms |
| ConvNeXt-Tiny | 82.6% | 25 ms |

We chose DINOv2 because it was more accurate, although it was slower. With a single run of each network and no confidence interval, a difference of one point is weak evidence. We never tried EfficientNetV2-S, and we didn't record why.

We only measured the speed with native code, because beaker didn't run in browsers yet. Later, we found that some networks with convolutions are 3 to 8 times as fast there as this model.

## The data

**Source.** iNaturalist publishes its observations with photos, locations and dates. We used "research-grade" observations, for which several users agree on the species, with photos under CC0, CC BY or CC BY-NC.

**Why 7,306 species?** These are all species with at least 30 training photos. We set this limit before we knew how many species it would include, and we didn't record why it is 30. A limit of 50 would have left 6,486 species, and a limit of 100, 5,380. We counted the photos before the detector dropped those in which it found no bird, so some species have fewer. The great spotted kiwi, for example, went from 32 photos to 8.

**Why at most 130 photos per species?** The first plan suggested a limit of about 100 to 150, spread over photographers, places and dates. There are 34 million photos of these species, so some limit was necessary, but we neither compared different limits nor recorded why we chose 130.

**Split by photographer.** 12% of the photographers are in the test set, 6% in the validation set, and the others in the training set. The split was a requirement from the start, but we didn't record the reason for the percentages.

**Large photos.** Crops of distant birds from the 500 px version of a photo are small, so we downloaded all 948,022 photos, including those for validation and testing, with 1,024 px. We cropped the birds with a half-trained version of the new detector, because `beaker identify` also gets its crops from the detector.

## The recipe

**Two input sizes.** We trained at 224 px first and then at 336 px, because small inputs train twice as fast (1,700 instead of 790 photos per second). In a pilot with 1,133 species, 200,000 samples at 336 px increased the accuracy from 83.6% to 86.2%. That convinced us, although the larger input doubles the time per bird. In the real training, the gain was smaller: 87.5% to 88.4%. We didn't continue at 224 px for comparison, so a part of both gains may come from the additional training. Why we chose exactly 336 px isn't recorded.

**Settings that we didn't compare.** These include the learning rate (0.001, and 0.0003 at 336 px), label smoothing, the averaging of the weights, and the augmentation (random crops, rotation, blur and color). We didn't record the reasons, so don't take them as recommendations. The batch size of 384 is what fit into the memory of the GPU, after 512 had failed.

**Location network.** Few species occur everywhere, so the location rules out many wrong answers. The plan allowed a table on a grid or a small network such as [SINR](https://arxiv.org/abs/2306.02564). We chose the network, but didn't record why. It takes the location and the date, and was trained on 29 million observations. We left out locations with an error of more than 30 km, because they say little about where the bird was.

We first trained a version with 1.5 million parameters. The correct species was among its first 100 for 90.5% of the observations, compared to 91.7% for the version with 4.1 million. The complete model was slightly better with the larger one as well (by 0.25 points on balanced photos), so we kept it.

**8 bits.** With 32 bits, the file has 115 MB, and with 8 bits, 30 MB. Doing the calculations in 8 bits as well was 1.7 times as fast on a half-trained model, but 2.5% of the answers changed. So we only store the weights in 8 bits, which changed 4 of 1,000 answers.

## How long

The first run had 9 million samples, or 11.5 passes through the photos, and the second one 1.9 million. We didn't record why we chose these numbers. The limits were the budget and the four hours.

![Loss, accuracy and learning rate during the two runs. The accuracy on the training photos rises to 93% in the first run. On the validation photos, it is 87.5% after the first run and 88.4% after the second.](../models/species-training.svg)

The training script didn't use the validation photos until the end of a run. We only tested one checkpoint by hand, after 3.8 million samples: 85.3% of the balanced validation photos were correct, compared to 87.5% at the end. So the rest of the run helped, although the network was memorizing some of its training photos.

## From probabilities to answers

The probability of a genus is the sum of the probabilities of its species, and the same applies to families. We fitted two temperatures and the weight of the location on the validation photos. For each rank, the threshold is the lowest one at which 90%, 95% or 98% of the validation answers were correct.

Our first suggestion was 95% as the default without a location and 98% with one. In the end, we chose 98% for both. At 95%, a probability of 42% is enough for a species name if the location is known, so a name could be little more than a guess. The price is that fewer birds get a name: 70% instead of 85% without a location. We later removed the 90% setting, because with a location, it also gave a species name to 99% of the birds that the model doesn't know.

## What gave us confidence, and what were the risks

We didn't write down how confident we were. Before the long run, we had tested the whole pipeline with a few photos, and the pilots had reached 86% with 1,133 species. BioCLIP 2, a much larger public model, was our reference. Without training on our species, it got 69.9% of the balanced and 84.6% of the natural test photos right (natural photos are a random sample, so common birds dominate).

| Risk | What we did | What happened |
|---|---|---|
| Overconfident answers | Fitted temperatures, thresholds per rank | 98% setting: 98.0% and 98.3% correct |
| Species that the model doesn't know | Added test photos of 3,356 such species during the training | Not solved: 9% of the photos get a wrong species name without and 11% with location |
| Location rules out the right species | Spread part of the probability over all species | No species is ruled out, but some island species are mistaken for common relatives |
| Wrong location | Tested with shuffled locations | 79% on natural photos, worse than without one. Added `--ignore-location` |
| Wrong labels | Looked at 48 confident mistakes | About 18 were errors of the label |

## The test had no written plan

Beaker's [test protocol](../../evaluation/README.md#protocol) requires a plan with criteria before anybody opens the test photos. We committed it an hour after the work on this model had started, and wrote it for beaker's hand-written rules. Why we didn't apply it to this test, two hours later, isn't recorded. So there were no criteria that the model could have failed, and there are no confidence intervals.

We made the choices on validation photos and scored the final model on the test photos once. However, two technical checks had used test photos before: a dry run of the evaluation, and the comparison of 8-bit files above, which should have used validation photos.

## Mistakes on the way

- 925 of the 7,306 English names were wrong or unusual, because we took the first name in iNaturalist's table. We replaced them before the release.
- The first model file claimed the Apache license of DINOv2. We changed that to non-commercial use, because most of the training photos are under CC BY-NC.
- The training logs were in a temporary directory and were lost. We recovered 27 of 178 lines from the terminal output.

## What we would do differently

- Write the plan for the test first, with criteria and intervals.
- Evaluate on validation photos regularly during the training.
- Count the photos per species after the detection.
- Repeat a comparison of networks if the difference is only one point, and measure the speed in a browser as well.

We still don't know whether more photos per species, a longer training or another network would have been better, because we didn't try any of them at full size.
