# Training the detector

This page explains the decisions behind version 2 of the detector, which beaker 0.7 used, and what we got wrong. Since version 0.8, beaker has used a [smaller version](small-detector.md) that learned from it. [archive/detector_v2/README.md](../../archive/detector_v2/README.md) has the commands and measurements.

Claude, an AI model, made almost all of these decisions, most of them in the night of 25 December 2026. The author of beaker had asked for improvements in general, and provided the budget.

## In short

| | |
|---|---|
| Network | RF-DETR Medium at 576 pixels, starting from its COCO weights |
| Photos | 117,067, of which 41,994 have no bird and 2,282 were for validation |
| Length | three runs of 32,000, 74,455 and 750,000 samples |
| GPU | RTX 4090, 4 hours for the last run |
| Cost | about $7 (estimate), including failed machines |
| Birds found in flocks | 76% (before: 23%) |
| Other animals with a false positive | 1.8% (before: 86%) |

In the last two rows, each detector uses the threshold that suits it best.

The most important decisions were to change the photos instead of the network, and to train a second network, the teacher, that labeled heads, eyes, beaks and directions where nobody had marked them.

## The problem

RF-DETR is a transformer-based object detector, published with weights trained on COCO, a dataset of everyday photos. The detector of beaker 0.6 (v1) was an RF-DETR Medium, fine-tuned on 5,994 photos from CUB-200-2011 that each show one large bird. Another project of the author had found that v1 missed most birds in flocks, and that the network with its COCO weights found many more.

We built the test set first: 19,138 photos from six sources, each chosen to show a different failure. At a confidence threshold of 0.5, it confirmed the problem:

| | v1 | COCO weights |
|---|---|---|
| Birds found, CUB | 99.5% | 99.3% |
| Birds found, flocks | 14% | 36% |
| Other animals with a "bird" | 55% | 10% |

So v1's training had done more harm than good. But v1 predicted the directions of birds well, and the new detector had to keep that. We didn't set any numeric goal, which was a mistake.

## Why this network

We didn't compare RF-DETR Medium with other networks, and we didn't record why. We did have evidence that the network wasn't the problem: it was much better with other weights, and the other project had fine-tuned it on flock photos, where it then found 81 to 86% of the birds. The code that adds directions also existed already.

The input size of 576 pixels is the network's default, which v1 also used. As we measured after the training, 704 pixels would find 5 percentage points more of the birds in flocks, but take 1.5 times as long.

## The data

We chose the sources by what v1 did wrong:

| Source | Photos | Why |
|---|---|---|
| CUB-200-2011 | 5,994 | the only labels for heads, eyes, beaks and directions |
| iNaturalist 2017 | 52,448 | small birds and several birds, boxed by people |
| Open Images, iNaturalist, COCO | 17,000 | flocks and everyday scenes |
| COCO without birds | 20,000 | false positives in everyday scenes |
| Other animals and plants | 21,589 | false positives on what looks most like a bird |

From iNaturalist 2017, we took nearly every photo with several birds or a small one, but only a sample of those with a large bird. The 6,000 flock photos from iNaturalist came from the other project, with boxes that two large detectors had proposed and a classifier had confirmed. In a check of 400 photos, less than 1% of such boxes weren't birds.

**Missing labels.** CUB marks one bird even if there are more, and nobody but CUB marks heads. We therefore stored which classes were labeled in each photo and which regions the loss should ignore. Otherwise, the network would learn that an unlabeled head isn't one.

**Shares.** The sources differ 60-fold in size, so we fixed how often each one is used, for example 15% for photos without birds. We didn't record why, and never tested other numbers.

## The teacher

We trained another RF-DETR Medium on close-ups of the birds in CUB (160,000 samples on an RTX 3090) and let it label close-ups of the birds in the other photos.

The first labels were bad. Their number looked fine, with a head on 90% of the birds. But samples showed that the heads, accepted from a score of 0.08, included tails, prey and whole birds, and that blurred eyes and beaks were marked as absent. We changed the rules: a head needs a score of 0.5, a part counts as absent below 0.1, and the loss ignores the rest. In a new sample of 48 birds, we counted two clear mistakes. The teacher only learned from CUB's large, clear birds, so its labels may still be worse for unusual views.

## The recipe

- **Taken over from RF-DETR or v1:** the learning rates (1e-4, and 1.5e-4 for the backbone), the weights of the losses, and the direction loss, which is 1 minus the cosine of the error.
- **Changed for a reason:** 15% of the samples are mosaics of four photos, for more small birds and different backgrounds. The "bird" class starts from COCO's, so it works from the first step.
- **Fixed:** photos are squeezed into a square, which changes angles. v1 ignored this, so its directions were wrong unless the photo was square.
- **Limited by the GPU's memory:** batches of 20 photos at 576 pixels.
- **Not compared with alternatives:** input sizes from 448 to 704 pixels, the share of mosaics, and the averaging of the weights.

## How long

With a budget of $24 for the whole project, we planned 600,000 to 1 million samples for the main run, and then chose 750,000. We expected 4.5 hours and $4. We didn't record why it was exactly 750,000, and there was no rule for stopping early.

![Four losses during the three training runs. In run 3, all of them fall quickly over the first 20,000 photos, and then slowly until the end. The direction loss is near zero in run 2, jumps to 0.15 at the start of run 3, and ends at 0.065.](../models/detector-training.svg)

We stopped run 1 early to make the training faster, and run 2 only kept the GPU busy until the teacher's labels were ready. The direction loss jumps where run 3 starts to use them: before, only 9% of the objects had a direction, and then 61% did.

The long run didn't help to find more birds in flocks: 77% before and 76% after it, each at its own threshold. But false positives on other animals fell from 5% to 1.8%, the median error of the body's direction from 8.1° to 2.2°, and the average precision rose on every source. The loss was still falling at the end, by 0.6% in the last tenth, so a longer one might help a little.

## What gave us confidence, and what were the risks

Before the training, we only had the results of the other project and of the COCO weights. The first good sign was a checkpoint after 85,000 samples, which found 73% of the birds in flocks at a threshold of 0.5. Its directions, measured on 1,000 photos, were worse than v1's (5.5° instead of 3.6°), because only CUB's labels had taught them. These numbers didn't influence the long run, which we had started a few minutes earlier.

Our records of that night mention the first four of these risks, but not overfitting:

| Risk | What we did | What happened |
|---|---|---|
| It learns from missing labels | ignored regions | not measured |
| It copies the teacher's mistakes | looked at samples, dropped uncertain labels | many mistakes at first, few in the second set |
| Directions get worse than v1's | measured before and after | 2.2° at the end |
| More false positives | 42,000 photos without birds | rare in ordinary photos, common in hard ones |
| Overfitting | nothing, we only logged the training loss | the test results were better after the long run than before |

## What we changed on the way

**Machines.** Two cheap RTX 5090s never started, and CUDA didn't work on a cheap RTX 4090. We then paid $0.89 per hour instead of $0.34 for a 4090 in a data center.

**Speed.** During run 1, the author advised us to look for bottlenecks before long runs. It processed 28 photos per second and only used 22% of the GPU. The loss took 42% of each step, because it handled each photo and layer separately in Python. Computing it as one batch raised this to 44 photos per second with the same values. Compiling the layers and forming batches with equal numbers of pixels raised it to 53.

**Failures.** The first complete labeling run crashed after 23 minutes, while saving its table. Since then, each job first runs on 40 photos. At the end, we wasted most of an hour of GPU time because ONNX Runtime started too many threads.

**The 8-bit file.** Storing the weights in 8 bits reduces the file from 121 to 31 MB, and changes the average precision by at most .002. Calculating in 8 bits as well is 30% faster on a CPU, but makes the results a little worse, so we don't.

## Expected and actual results

The new detector is better than v1 on every source ([table](../../archive/detector_v2/README.md#results)). In everyday scenes, it is no better than the COCO weights.

Three of our statements were wrong at first:

- We compared all detectors at a threshold of 0.5, which is unfair to the COCO weights. At their best one, they find 52% of the birds in flocks.
- A draft said that the training and test photos had different photographers. But 89% of the test photos from iNaturalist 2017 are by photographers from the training set. On the others, the lead over the COCO weights is no smaller, but recall is 4 points lower.
- We first reported 79% for flocks. With the threshold that beaker uses now, it's 76%.

A [later test](../../evaluation/detector/RESULTS.md) of `beaker detect` on new sources had fixed criteria for 16 rules, of which 7 passed, 8 were undecided and one failed clearly: beaker reports a bird in 20.6% of 281 photos without birds that had fooled another classifier. The limit was 5%.

## What we would do differently

- Write down the criteria before the training.
- Evaluate on validation photos during the training.
- Separate photographers completely. For iNaturalist 2017, we only left out photos with the same photographer and species as a test photo.
- Keep the teacher's training log, which is lost.

We also planned to train without the teacher's labels for comparison, but dropped this and didn't record why.

## Poses and habitats

On 27 December, the author suggested predicting the pose of each bird and the habitat from features that the detector already computes. Its other outputs had to stay bit-identical and it could take at most 2% longer, so we only added two small classifiers.

**Features.** We hoped that the features from which the detector predicts its boxes would be enough, but doubted it, because they were never trained to tell poses apart. In cross-validation, they got 69% of the poses right. Layers 9 and 12 of the backbone got 84%, and 86% with the area below the bird.

**Labels.** A Claude model had labeled 2,046 training photos for the author's other project. Doubling the number of labels still raised the accuracy by 1.1 points, so we added about 26,000 photos labeled by other models. This helped poses by 1 point and habitats by 3.

**Result.** We wrote down the [criteria](../../evaluation/pose/PLAN.md) before the test, and [all were met](../../evaluation/pose/RESULTS.md): 90% of the test photos get a pose, 94% of those poses agree with the Claude model's label, and the detector takes 0.5% longer. With BioCLIP 2, about ten times as large, the accuracy is 4 points higher for poses and 7 for habitats. On photos from other sites, only 84% of the poses are right.
