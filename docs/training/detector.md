# Training the detector

This page explains how we trained the detector of beaker 0.7, why we made each decision, and what we got wrong. [docs/models.md](../models.md#detector) describes the results, and [detector/README.md](../../detector/README.md) has the commands and all measurements.

Claude, an AI model, made almost all of these decisions, most of them in the night of 25 December 2026. The author of beaker set the goal and the budget. Where we didn't record a reason at the time, we say so.

## In short

| | |
|---|---|
| Network | RF-DETR Medium at 576 pixels, starting from its COCO weights |
| Photos | 117,067, of which 41,994 have no bird and 2,282 were for validation |
| Length | three runs of 32,000, 74,455 and 750,000 samples |
| GPU | RTX 4090, 4 hours for the last run |
| Cost | about $7, including failed machines |
| Birds found in flocks | 76% (before: 23%) |
| Other animals with a false positive | 1.8% (before: 86%) |

The most important decision was to change the photos and keep the network. The second one was to train a separate network, the teacher, that labeled heads, eyes, beaks and directions in photos where nobody had marked them.

## The problem

The detector of beaker 0.6 (v1) was an RF-DETR Medium, fine-tuned on 5,994 photos from CUB-200-2011 that each show one large bird. Another project of the author had already found that v1 missed most birds in flocks, and that the same network with its original COCO weights found many more.

We built the test set first: 19,138 photos from six sources, each chosen to show a different failure. At a confidence of 0.5, the first measurement confirmed the problem:

| | v1 | COCO weights |
|---|---|---|
| Birds found, CUB | 99.5% | 99.3% |
| Birds found, flocks | 14% | 36% |
| Other animals with a "bird" | 55% | 10% |

So v1's training had done more harm than good. However, v1 was good at the direction of a bird, which the COCO weights can't predict at all, and the new detector had to keep that.

We didn't set a numeric goal for the new detector. That was a mistake, which we avoided for the smaller detector and for the poses.

## Why this network

We didn't compare RF-DETR Medium with other networks, and we didn't record why. We did have evidence that the network wasn't the problem: it was much better with other weights, and the other project had fine-tuned it on flock photos with good results. The code that adds directions to it also existed already.

The input size of 576 pixels came from v1. As we measured after the training, 704 pixels would find 5 percentage points more of the birds in flocks, but take 1.5 times as long.

## The data

We chose the sources by what v1 did wrong:

| Source | Photos | Why |
|---|---|---|
| CUB-200-2011 | 5,994 | the only labels for heads, eyes, beaks and directions |
| iNaturalist 2017 | 52,448 | small birds and several birds, boxed by people |
| Open Images, iNaturalist, COCO | 17,000 | flocks and everyday scenes |
| COCO without birds | 20,000 | false positives in everyday scenes |
| Other animals and plants | 21,589 | false positives on what looks most like a bird |

From iNaturalist 2017, we took every photo with several birds or a tiny one, but only a sample of those with a large bird. For the flock photos from iNaturalist, two large detectors proposed boxes, and an AI agent checked each one.

**Missing labels.** CUB marks one bird even if there are more, and Open Images sometimes draws one box around a group. We therefore stored for each photo which classes were labeled and which regions the loss should ignore. Otherwise, the network would learn that an unlabeled head isn't a head.

**Shares.** The sources differ 60-fold in size, so we fixed how often each one is used: 36% for iNaturalist 2017, 18% for CUB, 15% for photos without birds. These numbers were a guess that we never tested.

## The teacher

We trained another RF-DETR Medium on close-ups of the birds in CUB (160,000 samples on an RTX 3090) and let it label close-ups of the birds in the other photos.

The first labels were bad. We looked at samples before using them. Heads accepted at a score of 0.08 included tails, prey, a wire and whole birds. Blurred eyes had been marked as absent. We changed the rules: a head needs a score of 0.5, a part only counts as absent below 0.1, and the loss ignores everything in between. On a new sheet of 48 birds, we counted two clear mistakes. This left 122,265 heads, 52,925 eyes and 38,687 beaks.

The teacher learned from portraits, so its labels may still be worse for unusual views.

## The recipe

- **Taken over from RF-DETR or v1:** the learning rates, the weights of the losses, 13 groups of queries, and the direction loss, which is 1 minus the cosine of the error.
- **Changed for a reason:** 15% of the samples are mosaics of four photos, for more small birds and different backgrounds. The "bird" class starts from COCO's, so that it works from the first step.
- **Fixed:** a photo is squeezed into a square, which changes angles. v1 ignored this, so its directions were wrong in all photos that aren't square.
- **Not compared with alternatives:** input sizes from 448 to 704 pixels, the share of mosaics, and the averaging of the weights.

## How long

We planned 600,000 to 1 million samples for the main run, and then chose 750,000. We expected 4.5 hours and $4. The limit was the budget of $24 for the whole project. We didn't record why it was exactly 750,000, and there was no rule for stopping early.

![Four losses during the three training runs. In run 3, all of them fall quickly over the first 20,000 photos, and then slowly until the end. The direction loss is near zero in run 2, jumps to 0.15 at the start of run 3, and ends at 0.065.](../models/detector-training.svg)

We stopped run 1 early to make the training faster, and run 2 only kept the GPU busy until the teacher's labels were ready. The direction loss jumps where run 3 starts to use them: before, only 9% of the objects had a direction, and then 61% did.

The loss was still falling at the end, by 0.6% in the last tenth of the run, so a longer one might help a little.

## What gave us confidence, and what were the risks

The best sign was a checkpoint after 85,000 samples, which already found 73% of the birds in flocks at a confidence of 0.5. Its directions were worse than v1's (a median error of 5.5° instead of 3.6°), but only CUB's labels had taught them so far. We had started the long run a few minutes before we saw these numbers, so they didn't influence that decision.

| Risk | What we did | What happened |
|---|---|---|
| It learns from missing labels | ignored regions | not measured separately |
| It copies the teacher's mistakes | looked at samples, dropped uncertain labels | the first set of labels was unusable |
| Directions get worse than v1's | measured before and after | 2.2° at the end |
| More false positives | 42,000 photos without birds | rare in ordinary photos, common in hard ones |
| Overfitting | nothing, we only logged the training loss | better on every source of the test set after the long run |

## What we changed on the way

**Machines.** Two cheap RTX 5090s never started, and CUDA didn't work on a cheap RTX 4090. With $23.60 left, we paid $0.89 per hour for one in a data center instead of $0.34.

**Speed.** The author had advised us to look for bottlenecks before long runs. The first run processed 28 photos per second, with the GPU at 22%. The loss took 42% of each step, because it handled each photo and each layer separately in Python. Computing it as one batch gave the same values to within 10⁻⁶ and 44 photos per second. Compiling the layers and forming batches with equal numbers of pixels raised this to about 53.

**Failures.** The first complete labeling run crashed after 23 minutes, while saving its table. Since then, each job first runs on 40 photos from start to finish. At the end, we lost most of an hour because ONNX Runtime started far too many threads.

**The 8-bit file.** Storing the weights in 8 bits reduces the file from 121 to 31 MB, and the average precision stays within .002. Calculating in 8 bits as well would be 30% faster on a CPU, but lowers it by up to .004 and makes the directions worse, so we don't.

## Expected and actual results

The new detector is better than v1 on every source ([table](../../detector/README.md#results)). Two of our statements were wrong at first:

- We compared all detectors at a confidence of 0.5, which is unfair to the COCO weights. At their best threshold, they find 52% of the birds in flocks, not 36%.
- A draft said that no photographer was in both the training and the test set. For iNaturalist 2017, 89% of the test photos are by photographers from the training set. The lead over the COCO weights is no smaller on the other photos.

A [later test](../../evaluation/detector/RESULTS.md) on new sources had fixed criteria. One failed clearly: beaker reports a bird in 20.6% of 281 photos without birds that had fooled another classifier. The limit was 5%.

## What we would do differently

- Write down the criteria before the training.
- Evaluate on validation photos during the training.
- Separate the photographers of the training and test photos from the start.
- Keep the teacher's training log, which is lost.

We still don't know whether another network, other shares or a longer run would be better. We also planned a comparison with a training without the teacher's labels, but dropped it and didn't record why.

## Poses and habitats

On 27 December, the author suggested getting the pose of each bird and the habitat from features that the detector already computes. Its existing outputs had to stay bit-identical, and it could take at most 2% longer. So we didn't train the detector further, and only added two small classifiers.

**Features.** We hoped that the features from which the detector predicts its boxes would be enough, but doubted it, because they were never trained to tell poses apart. In cross-validation, they got 69% of the poses right. Layers 9 and 12 of the backbone got 84%, and 86% with the area below the bird. The final classifier reached 87.5%. The best one had 87.9%, but the plan preferred a simpler one within 0.5 points.

**Labels.** A Claude model had labeled 2,046 photos for another project of the author. Doubling the number of labels still raised the accuracy by 1.1 points, so we added about 26,000 photos labeled by other models. This helped poses by 1 point and habitats by 3.

**Result.** We wrote down the [criteria](../../evaluation/pose/PLAN.md) before the test, and [all were met](../../evaluation/pose/RESULTS.md): 90% of the birds get a pose, 94% of those are right, and the detector takes 0.5% longer. The accuracy is 4 points lower for poses and 7 for habitats than with BioCLIP 2, which is about ten times as large. On photos from sites other than iNaturalist, only 84% of the poses are right.
