# Training a smaller detector

This page explains how we trained version 3 of the detector, which beaker has used since version 0.8, and why it took two attempts. It has a third of the size of [version 2](detector.md), the detector of beaker 0.7. The code and all measurements are in [detector_model/small/README.md](../../detector_model/small/README.md), and the criteria are in the [plan](../../evaluation/detector/PLAN-small.md).

Claude, an AI model, made almost all of the decisions, on 28 and 29 December 2026. The author of beaker asked for a smaller detector, provided the budget, and asked for more training after the first attempt had failed.

## In short

| | First attempt | Second attempt |
|---|---|---|
| Network | D-FINE-S, 10.2 million weights | the same |
| Starts from | Objects365 and COCO weights | the first attempt and 300,000 more samples |
| Photos | 125,600, later 28,404 more | 410,197 |
| Samples | 0.6 + 1.5 million | 7.6 million, and 1.3 million that were [lost](#the-overflow) |
| GPU | RTX 3090, about 5 hours of training | RTX 5090, about 12 hours of training |
| Cost | about $2 | about $15 with all experiments and the test (estimate) |
| Result | 2.6 times as fast, but not good enough | 2.9 times as fast, and finds about as many birds, or more in flocks; [details](#result) |

We fixed 14 criteria before the first training. The first detector failed two of them on the validation photos, so we never used it. The second one passed 9 in the final test and failed 5, but the author had decided before the test that a small difference to version 2 is acceptable.

## The problem

Version 2 took most of the time per photo on a phone. Its file has 31 MB, and without a GPU it needed 440 MB of memory and 0.6 to 2 seconds per photo in the browser, depending on the number of threads. For the cutouts, a network of 2.6 MB had just replaced a much larger one, so the author asked whether this would also work for other models, and chose the detector.

The goal was a file of at most 10 MB that is at least 2.5 times as fast and about as good. We didn't record why we chose these two numbers. "About as good" was defined by 14 criteria. For example, the small detector may find at most 2 percentage points fewer birds.

## Why D-FINE-S

D-FINE is a family of object detectors, published with weights trained on the everyday photos of COCO and Objects365. An untrained network is as fast as a trained one, so we measured the speed (in a browser engine with two threads) before paying for any training. The last column shows how many birds the published COCO weights find in our validation photos, at the same rate of false positives:

| Network, input size | File | Speed | Birds found |
|---|---|---|---|
| Version 2 of the detector, RF-DETR Medium, 576 | 31.4 MB | 1 × | 76% (89% after our training) |
| RF-DETR Nano, 384 | 27.8 MB | 2.5 × | 70% |
| **D-FINE-S, 640** | 8.6 MB | 3.2 × | 67% |
| D-FINE-N, 640 | 3.8 MB | 8.5 × | 60% |
| LW-DETR tiny, 640 | 11.2 MB | 3.0 × | not measured |
| Simple convolutional network, 768 | 2.8 MB | 5.1 × | no weights |

RF-DETR Nano and LW-DETR tiny are larger than 10 MB. We rejected the others for these reasons:

- **D-FINE-N** was planned as a second pilot. We dropped it, because D-FINE-S already had to improve by 19 points to be useful, and D-FINE-N by more.
- **The simple network** is about as fast as a D-FINE-N of the same input size, but there are no weights for it from other detection data. In another project of the author, a similar one gave large birds scores that were too low.
- **ECDet-S** found more birds than D-FINE-S (72%), but was only 2.4 times as fast, and its license excludes commercial use. We ruled out Ultralytics YOLO because of its AGPL license.

The compressed files of D-FINE in this measurement produced invalid boxes, because the compression had damaged some infinite values. We therefore decided that only the speed of the trained file counts.

## The teacher

Version 2 was trained partly on labels from other models, and the author asked whether we needed a better teacher. At the same rate of false positives, we got:

| Detector | All birds | Birds under 5% of the photo |
|---|---|---|
| Version 2 | 88.6% | 71.3% |
| D-FINE-X | 82.3% | 57.9% |
| RF-DETR Large | 77.6% | 51.4% |
| Version 2, also on quarters of the photo, averaged with D-FINE-X | **91.0%** | **77.4%** |

No other detector was better than version 2, but the average was, because D-FINE-X finds more of the large birds. So these two label birds. Boxes drawn by people always take precedence.

Version 2 labels heads, eyes, beaks and directions, but on close-ups. For birds that we had shrunk to 8% of the photo, this raised the percentage of correct eyes from 6% to 92%.

## The first attempt

**Length.** We planned 1.5 million samples, 12 passes through the photos, within a limit of $3 for the whole training. Only after the attempt had failed did we compare this with D-FINE's own recipe, which uses about 15 million samples for COCO.

**Recipe.** The loss comes from D-FINE, and the mosaics of several photos from the training of version 2. The learning rate was 2.5e-4, for reasons that we didn't record. We trained with inputs of 512 to 768 pixels and chose the size afterwards. At 704 pixels, the result was slightly better, but the speed was only 2.46 times that of version 2, so we took 672.

**Early check.** We wrote down that equal quality was possible, but not shown. After 250,000 samples, the network therefore had to find 78% of the birds at version 2's rate of false positives, which is halfway from the COCO weights to version 2. It found 80.5%.

**A change.** After 600,000 samples, most false positives were people, other animals and things. We stopped, and added 28,404 photos without birds and three classes that only teach the network what isn't a bird. Then we trained for 1.5 million samples from the weights we had. The result rose from 82.8% to 86.1%, compared to 88.6% for version 2.

**Result.** The file has 9.8 MB and is 2.6 times as fast. It is at least as good as version 2 in flocks, and it has false positives in fewer of the photos without birds. But two criteria failed on the validation photos:

| | Version 2 | Small | Limit |
|---|---|---|---|
| Birds found | 88.7% | 85.8% | 2 points lower |
| False positives per 100 photos | 22.0 | 26.9 | 1 more |

The median error of the body's direction was 3.2°, also slightly above the limit of 3°. We skipped several other criteria, because the result was clear.

A single photo of a sumac bush caused 83 of the 522 false positives. The plan had no exception for this, so we didn't use the detector and left the test photos unopened.

## Looking for the cause

The author then added $30 to the budget. We limited the second attempt to $20, and first spent about $3 to find out what was wrong. We had three suspicions:

- **Too little training.** The result was still rising at the end, although slowly.
- **The wrong photos.** Everyday photos of single birds were rare. We had 906, all from COCO.
- **An unfair comparison.** The extra boxes of version 2 had been checked for birds without a label, but not those of the small one.

We ruled out the last one. We judged 226 disputed boxes and photos without knowing which detector they came from, and the differences stayed the same.

The small detector does find the birds, but its scores are too low. It has a box for 95% of the birds that only version 2 reports. It misses about as many birds in its training photos as in new ones, but it has more false positives in new photos.

Then we ran nine short trainings, mostly with 200,000 or 300,000 samples. The table shows the change in recall in percentage points, averaged over eight rates of false positives. "Evaluation photos" are the validation photos without flocks and without those from the training sources. Version 2 is 3.8 points ahead there.

| Change | Evaluation photos | Flocks |
|---|---|---|
| 300,000 more samples | +0.1 | +0.3 |
| 500,000 more samples | +0.3 | +0.1 |
| Learning the scores and features of version 2 | +0.7 | −2.7 |
| ... no scores in photos with more than four birds | +0.2 | −0.6 |
| Its features, and another loss for the scores | +0.2 | −0.7 |
| Only the other loss | +0.2 | −0.4 |
| Other shares of the sources | +0.2 | −0.2 |
| Other shares, scores and features (up to four birds) | +0.4 | −0.7 |
| Averaged weights of five trainings | +0.1 | −0.1 |

Only the +0.7 is clearly larger than the noise, and it cost 2.7 points in flocks. Training without mosaics made no difference, and a second network that checks close-ups of uncertain birds made the result worse. So no change of the recipe was enough on its own. The experiments say little about more photos and a much longer training, also because they only used half of the learning rate.

## The second attempt

- **Photos.** We added 261,817 photos, chosen against the known mistakes: everyday scenes, camera traps, and many photos of other animals, statues and toys. 28.5% of the samples have no bird, and 40% come from photos on which the first small detector made a mistake. In a check of about 170 labeled birds, one wasn't a bird and four were drawings or ornaments.
- **Length.** We planned 8.5 million samples, or 21 passes, which is what we could train for $9 and within 14 hours. Because of the [overflow](#the-overflow), 7.6 million of them count. An RTX 3090 is cheaper per sample, but too slow for this. We had stored the photos on a rented network drive, but the chosen machine couldn't use it, so we packed them again.
- **Teacher.** During the training, the network now also learns the scores of version 2, except in photos without birds or with more than four. We never tested this exact combination.

After 40% of the training, the result has to be better than at the start, or the training ends. We had first proposed a stricter check, 1.5 points after 2 million samples. We changed it because the learning rate is still high at that point.

**What we expected.** After the experiments, we expected 1 to 2 points more recall, and put the chance of at least 2 points at one in five. Before the start, we put the chance that both failed criteria pass at one in four.

![Losses and recall of all trainings. In the first attempt, recall rises from 78% to 86% and stays below the 88.6% of version 2. In the second attempt, the losses fall slowly until 7.1 million samples, where all of them jump. The new end from 6.8 million samples continues the old curves. Recall on the second validation set exceeds that of version 2 after 2 million samples, recall in flocks does so from the start, and recall on the evaluation photos stays 1.2 points below.](../models/small-detector-training.svg)

The faint lines are the values in the log, and the strong lines are running medians. The two attempts have different photos and losses, so only the shapes of their curves can be compared, not the values.

### The overflow

After 7.1 million samples, the training broke, and we only noticed it more than an hour later.

**What we saw.** The recall in flocks fell from 88% to 85% and then to 82%, while recall on the other validation photos fell by one point or less. At first, we took this for a normal effect of the end of the schedule: D-FINE's own recipe has a last phase with other augmentations, after which results can dip. But our recipe has no such phase. Then we looked at the loss. At 7.1 million samples it had jumped to 3.6 times its value and stayed there.

**The cause.** To save time, we train with 16-bit numbers, the largest of which is 65,504. The attention scores in the last layer of the decoder were already at 61,700 in the first small detector and grew by a few percent during the long training, until some of them became infinite. The training skips a step whose loss isn't a number, and also halves the factor by which the loss is multiplied to keep small gradients above zero. After many skipped steps, this factor was so small that all gradients became zero. From then on, the network didn't learn anything, and its weights drifted.

**Why nothing stopped it.** The training was supposed to end by itself if the loss wasn't a number, or if the results fell by 3 points twice in a row. But the loss of the steps that weren't skipped was a number, just a large one. And the check of the results only looked at the evaluation photos and the second validation set, where recall fell by one point or less. The flocks fell by 4 and 7 points, but we had left them out of this check.

**The fix.** We stopped the training at 8.1 million samples. Then we trained for 800,000 more samples from the average after 6.8 million, which was intact, with the attention in 32 bits and the learning rate that the schedule had at that point. The program now also stops if the factor becomes too small.

The large scores don't even have a purpose. Nearly all of their size comes from a bias in the keys of the attention that adds the same number to all scores of a query, and the softmax cancels it. The exported file doesn't have this bias anymore, so the largest score in this layer is a few hundred instead of 60,200. This doesn't mean that engines with 16-bit numbers are safe: when we checked the finished file, one step of the decoder, a division by a very small number, reached 100,000. We haven't tested such an engine.

**The cost.** About $1.80 and two and a half hours for the broken part and its replacement. The result hardly suffered, because it had almost stopped rising: the last 800,000 samples added 0.1 points.

## What gave us confidence, and what were the risks

Before the first attempt, we knew that D-FINE-S was fast, and the small network for cutouts had shown what good labels can do. Whether the quality would be enough was open. Our main hope for the second attempt was that the first one was still improving after 2.1 million samples, while D-FINE's own recipe uses 15 million. But in the experiments, 500,000 more samples only brought 0.3 points.

| Risk | What we did | What happened |
|---|---|---|
| Fast, but never good enough | a check after 250,000 samples | passed, but the final criteria failed |
| A long training for nothing | short experiments first, and the check at 40% | average recall rose from 85.2% to 87.4% by then, so it went on |
| Training photos too close to validation or test photos | compared pictures and photographers | 4,381 copies left out, and 40 photos in a last check |
| Choices fit the validation photos too well | 1,947 new validation photos | the first detector is behind there, too (94.1% and 97.2%); the final test agrees with the validation of the second one |
| A failure at night, with nobody watching | the training ends if the loss isn't a number or the results fall twice | neither happened when the training [broke](#the-overflow), partly because the check left out the flocks. This cost more than an hour |
| The small file is worse than the trained network | both possible files compared with the 32-bit weights | recall on one of three validation sets is almost a point lower, and we don't know why |
| The file doesn't run everywhere | speed measured in WebAssembly, natively and with WebGPU | WebGPU couldn't open the tested file, which we only noticed in the last measurement. We changed how the weights are stored |

## What we would do differently

- Compare the length with the published recipe before the first training, not after it.
- Use a second validation set from the start. We chose the input size and the thresholds of the first detector on the same photos that we used to judge it.
- Open the packed file with every engine before the training. A file of the first attempt would have shown the problem with WebGPU a day earlier.
- Record the largest values inside the network during a long training with 16-bit numbers, and let the automatic check look at all validation sets.

The second attempt worked, but we don't know which change helped. The budget only allowed one long training, and we changed the photos, the length and the teacher at the same time.

## Result

**A decision before the test.** After 7.4 million samples, the author of beaker looked at the validation results: the small detector found 87.6% of the birds in our validation photos, and version 2 found 88.9%. In flocks it was 88.4% and 85.2%, and on the second validation set 97.9% and 97.2%. The author decided that a difference of this size doesn't keep the small detector out of beaker, even if one of our criteria fails. We didn't change the criteria. The small detector would only have been rejected if the test had shown something clearly worse, or clearly more false positives.

**The test.** Then we ran both detectors once on photos that we had kept aside. We judged the 148 boxes and photos on which they disagreed without knowing which detector had drawn a box. The last column shows the 95% interval of the difference:

| | Version 2 | Version 3 | Difference |
|---|---|---|---|
| Birds found | 89.1% | 89.7% | −1.0 to +2.5 points |
| Birds found in photos of flocks | 82.5% | 85.2% | +1.5 to +4.0 |
| Photos without birds that get one | 23.5% | 17.2% | −11.1 to −1.4 |
| False positives per 100 photos | 22.4 | 23.7 | −6.1 to +10.5 |
| Heads right | 91.5% | 93.7% | +0.2 to +4.4 |
| Beaks right | 90.0% | 86.5% | −6.0 to −0.9 |
| Time per photo in WebAssembly, 2 threads | 1,022 ms | 358 ms | 2.9 times as fast |
| File, compressed for the download | 28.4 MB | 8.5 MB | |

Most of the photos without birds in this test are difficult on purpose: they show things that resemble birds.

**What failed.** Five of the 14 criteria:

- **False positives.** The limit was 1 more per 100 photos, and the small detector has 1.3 more. The interval is wide, because a single photo can decide: on one beach, it mistakes 44 seals for birds, and version 2 mistakes 16.
- **Beaks.** It misses 3.5 points more of them. The limit was 2.
- **Habitats.** It reported one less often, but it wasn't wrong more often when it did. This could be [corrected](#after-the-test).
- **Culling.** `beaker cull` puts the shots that people preferred above others in 59.7% of the comparisons instead of 61.5%. The limit was 1 point, and the interval includes no difference.
- **WebGPU.** The tested file couldn't be opened with it, because the engine is missing one conversion that our 5-bit weights need. The [released file](#after-the-test) opens, but it takes 30.2 ms instead of 28.9.

**What we noticed later.** A second check of the test found three weaknesses that the criteria don't cover. The small detector misses more birds that are right in front of a camera trap, where they are often blurred or cut off by the edge of the photo: it finds 56 of 77, and version 2 finds 69. It draws a second box around a part of a large bird about twice as often, in 2% instead of 1% of the cases. It is also more confident when it is wrong, so beaker marks fewer of its false positives as doubtful. The numbers are in the [plan](../../evaluation/detector/PLAN-small.md#second-check-of-the-test).

So version 3 mainly helps phones and computers without a fast GPU, and it makes the download smaller. It doesn't make beaker faster where WebGPU works.

**Did the prediction hold?** Before the start, we put the chance of at least 2 points more recall at one in five, and expected 1 to 2. On the validation photos, the average recall rose from 85.2% to 87.6%, or 86.7% in the packed file. So the long training on more varied photos did more than our short experiments had suggested. We had also put the chance that both failed criteria would pass at one in four. Recall passed, but false positives didn't.

### After the test

The file that beaker downloads has the same trained weights as the tested one, and finds the same boxes with the same scores. Two things are different:

- **The weights are stored in another way.** Three weights of about 5 bits share two bytes. These were one 16-bit number, which WebGPU can't unpack, and are now two separate bytes. The outputs on the CPU are identical to the last bit. So browsers and the native program use the same file.
- **It has its own thresholds for poses and habitats.** The tested file still had those of version 2. We chose new ones on 1,475 other photos, by the same rule as for version 2: the lowest thresholds at which 94% of the poses, 96% of the birds in flight and 87% of the habitats are correct. In a second look at the test photos, beaker reports a habitat for 80% of them instead of 70%, and for 74% with version 2. But 85.3% of these habitats are correct, and 88.0% with version 2.

All rows of the test are in the [plan](../../evaluation/detector/PLAN-small.md), and the file, its export and its limitations are described in [detector_model/small/README.md](../../detector_model/small/README.md#second-attempt).
