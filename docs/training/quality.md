# How the quality model was trained

This page explains the decisions behind the model of `beaker quality` since version 0.8. The [README of the
model](../../quality_model/small/README.md) describes how to train it, and [RESULTS.md](../../evaluation/quality/RESULTS.md) has the
complete test results. Claude, an AI model, made these decisions on 29 December 2026. The author had set the goal and the overall budget.

## In short

| | |
|---|---|
| Network | HGNetV2 b0 and one linear layer, 224 × 224 pixels |
| Starting weights | ImageNet |
| Data | 121,454 photos, scored by PaQ-2-PiQ during the training |
| Length | 9 million samples (one photo shown once), about 74 per photo |
| Time | 75 minutes on an RTX 3090, and 9 minutes to prepare the photos |
| Cost | About $0.65 for all runs and the test |
| Result | Rank correlation of 0.978 with PaQ-2-PiQ, with a file of 2.0 MB instead of 11.8 MB |

The decision that mattered most was to copy the scores of the existing model and not to look for a better score. The training then needed no
labels, and the test was simple. But the new model is also no better at rating photos of birds than the old one.

## The problem

Until version 0.7, beaker used PaQ-2-PiQ, a ResNet-18 that rates the technical quality of a photo. Little depends on it: it provides the
output of `beaker quality`, and one line and one sort order in the GUI. `beaker cull` doesn't use it. In 389 series of similar photos, it
didn't measurably help to find the best shot.

But the score is on by default in browsers, so every visitor downloaded the model. The new [cutout model](cutouts.md) had just replaced one
of 46 MB with 2.6 MB, and the author asked us to shrink the others as well where possible. We considered three ways:

- **Store the weights more coarsely.** This needs no training, but it only saved 1.4 MB of a compressed download of 7.8 MB, and the rank
  correlation with the original scores was only 0.983.
- **Switch the score off by default.** This was our plan if the training failed.
- **Train a small copy.** We expected it to cost $0.50, allowed $1.00, and thought that this was worth it to keep the feature.

## Why copy PaQ-2-PiQ

The task was to make the existing model smaller, so a copy was the only kind of training in our plan. We didn't record a comparison with
training on ratings by people.

Copying has practical advantages. Any photo can be used for training, because PaQ-2-PiQ provides the target. It can also score every altered
version of a photo during the training, for example a blurred one. We only used datasets with ratings by people to choose the network and to
check the result.

We rejected one other design, a few layers on top of the detector's features. It would have needed a new training for each new detector, and
a smaller detector was being trained at the time.

## Why this network

We measured the candidates before the training:

| Network | File | Time, 2 threads | Memory |
|---|---|---|---|
| PaQ-2-PiQ | 11.8 MB | 55 ms | 192 MB |
| MobileNetV4 small | 1.3 MB | 9 ms | 29 MB |
| HGNetV2 b0 | 1.9 MB | 12 ms | 35 MB |

We started with MobileNetV4 small, the smallest and fastest. HGNetV2 b0 was the second choice. At first, the plan allowed one attempt with
it if MobileNetV4 failed the test, but then we would have run the test twice. We corrected this before the training: only the validation
photos could decide between the two.

**Why we switched.** The first run reached a rank correlation of 0.968 with PaQ-2-PiQ. But on two small validation sets with ratings by
people, it seemed to agree with them less than PaQ-2-PiQ does. With only 240 photos, the intervals were too wide to be sure. We had already
started a longer run with MobileNetV4, but stopped it and trained both networks for 512,000 samples. We then compared them on 11,242 photos
with ratings (KonIQ-10k and LIVE in the Wild):

| | Correlation with PaQ-2-PiQ | Agreement with people, KonIQ | LIVE |
|---|---|---|---|
| Run 1, MobileNetV4 | 0.968 | −0.002 | −0.020 |
| Pilot, MobileNetV4 | 0.959 | +0.004 | −0.013 |
| Pilot, HGNetV2 | 0.960 | +0.014 | +0.003 |
| **Run 2, HGNetV2** | 0.975 | +0.001 | −0.006 |

All values are rank correlations, and those for people are differences from PaQ-2-PiQ. Both networks copied the scores equally well, but
HGNetV2 agreed better with people, so we accepted another 0.6 MB.

**This advantage became smaller during the long run.** On KonIQ, it was +0.014 after 0.5 million samples, +0.005 about halfway, and +0.001
at the end. A closer copy may also copy more of the original's errors, but that is a guess that we only made for this page. We never trained
MobileNetV4 for as long and didn't repeat the pilots, so we don't know whether the larger network was necessary.

## The data

Our first plan was to use 142,000 training photos of the detector. Before the training, we noticed that they included photographers whose
photos we use for evaluation, and photos from COCO and CUB-200-2011, which don't name their photographers. We replaced them with a list of
the same length: 80,126 other photos from Open Images, and 61,874 photos from iNaturalist and Open Images that the detector had used.

**Licenses.** While run 1 was training, we noticed that 56,167 of its photos came from iNaturalist collections that include photos for
non-commercial use. PaQ-2-PiQ has an MIT license, so our model would have been more restricted than the original. For run 2, we only used
photos that are listed as CC BY or CC0: 103,941 from Open Images and 17,513 from iNaturalist.

**Photos made worse on purpose.** Good photos have similar scores, with a standard deviation of only 3.5 points. So we altered half of the
pictures at random to get a wider range: blur, enlargement, noise, JPEG compression, wrong exposure, changed contrast. A pilot with a
quarter instead of half was equally good (0.959), so the exact share isn't important. We didn't try a training without them.

## The recipe

- **Input:** the whole photo, squeezed into a square of 224 pixels, as for PaQ-2-PiQ. In 30% of the cases, we used a random crop instead.
- **Loss:** the difference between the two scores (smooth L1). The network also had to predict the features of PaQ-2-PiQ's last layer, with
  a weight of 0.2. This part is only used in training.
- **Optimizer:** AdamW, batches of 256, a learning rate of 0.002 (0.001 for the encoder) with a cosine schedule, and averaged weights.

We chose these values without comparing them with others, and we didn't test whether the features help.

## How long

We planned 3 million samples, about 30 minutes. Run 1 needed only 19. It ended just below our goal of 0.97 and was still improving, so we
made run 2 three times as long. We didn't record why three times and not more or less.

![Loss, rank correlation and mean difference during the training of the quality model](../models/quality-training.svg)

Run 2 passed 0.97 after about 2 million samples. After 6 million, the loss still went down on the training photos, but the rank correlation
stayed at 0.975. The last third of the run was therefore nearly useless, although it only cost about 10 cents.

If neither run had reached 0.965 on the validation photos, we would have stopped without using the test photos.

## What gave us confidence, and what were the risks

The speed and size were known before the training, because they don't depend on the weights. The first run then reached 0.95 after 0.5
million samples. So the main question was how close a copy can get.

To find out, we mirrored the photos. This changes PaQ-2-PiQ's own score by 1.1 points on average, and the rank correlation between the two
scores is only 0.91. So a part of our goal was to copy arbitrary details. We learned this after run 1, and kept the criteria as they were.

| Risk | What we did | What happened |
|---|---|---|
| The copy isn't close enough | Limits for money and runs, and a fallback | It passed |
| It agrees less with people | Compared it on 11,242 rated photos | We changed the network |
| The same photographers in training and test | Compared names, photo numbers and small versions of the photos | We found 43 photographers and left them out of the test |
| 8-bit weights change the score | Compared both versions | 0.08 points on average |

The 43 photographers belonged to an evaluation set that our list of exclusions hadn't fully covered. Run 2 had already started, and we
removed 73 of 893 series and 4 other photos from the test instead of changing the training.

## Expected and actual results

We wrote down the criteria before the training, and ran the test once. By then we knew that the file was small and fast enough, and thought
that the other criteria had "a fair chance". There were limits for the 95% intervals as well, which the model also passed.

| | Criterion | Result |
|---|---|---|
| Rank correlation with PaQ-2-PiQ | at least 0.97 | 0.978 |
| Mean difference | at most 1 point | 0.59 points |
| Same order of two shots in a series that differ by 1 point or more | at least 90% | 95.5% |
| Agreement with people, 10,794 phone photos | at most 0.01 lower | 0.005 higher |
| File | at most 3 MB | 2.0 MB |
| Speed in browsers, 1 and 2 threads | at least 3 times | 4.7 and 3.8 times |

The file is larger than the 1.3 MB that we had hoped for, because we changed the network.

## What we would do differently

- **Check licenses and photographers before the first run.** We could only have released the model from run 1 for non-commercial use.
- **Change one thing at a time.** Run 2 had another network, other photos and more samples, so we can't tell how much each of them helped.
- **Use more photos and not a longer training** for a closer copy.
- **Test the score itself.** We still don't know how well PaQ-2-PiQ or its copy rates photos of birds. When the copy
  replaced it, we also hadn't run the trained model on a phone, on a Mac or with WebGPU.
