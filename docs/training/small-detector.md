# Training a smaller detector

This page explains how we are trying to replace the detector of beaker 0.7 with a much smaller one: why we made each decision, what we expected, and what happened. The code and all measurements are in [detector/small/README.md](../../detector/small/README.md), and the criteria are in the [plan](../../evaluation/detector/PLAN-small.md).

Claude, an AI model, made almost all of the decisions, on 28 and 29 December 2026. The author of beaker asked for a smaller detector, set the budget, and asked for a second attempt after the first one had failed.

## In short

| | First attempt | Second attempt |
|---|---|---|
| Network | D-FINE-S, 10.2 million weights | the same |
| Starts from | Objects365 and COCO weights | the first attempt |
| Photos | 125,600, later 28,404 more | 410,237 |
| Samples | 0.6 + 1.5 million | 8.5 million |
| GPU | RTX 3090, about 7 hours | RTX 5090, about 11.5 hours |
| Cost | about $2 | about $14 with all experiments (estimate) |
| Result | 2.6 times as fast, but not good enough | [see below](#result) |

The decision that mattered most in the first attempt was to fix the criteria before the training. The small detector looked good in many ways, but it failed two of them, so beaker doesn't use it.

## The problem

The present detector takes most of the time per photo on a phone. Its file has 31 MB, and without a GPU it needs 440 MB of memory and at least 0.75 seconds per photo in the browser. For the cutouts, a network of 2.6 MB had just replaced a much larger one, so the author asked whether this would also work for the detector.

The goal was a file of at most 10 MB that is at least 2.5 times as fast and about as good. We didn't record why we chose these two numbers. "About as good" was defined by 14 criteria. For example, the small detector may find at most 2 percentage points fewer birds.

## Why D-FINE-S

An untrained network is as fast as a trained one, so we measured the speed of the candidates before paying for any training. The last column shows how many birds the published COCO weights find in our validation photos, at the same rate of false positives:

| Network | File | Speed | Birds found |
|---|---|---|---|
| Present detector | 31.4 MB | 1 × | 76% (89% after our training) |
| RF-DETR Nano | 27.8 MB | 2.5 × | 70% |
| **D-FINE-S** | 8.6 MB | 3.2 × | 67% |
| D-FINE-N | 3.8 MB | 8.5 × | 60% |
| LW-DETR tiny | 11.2 MB | 3.0 × | not measured |
| Simple convolutional network | 2.8 MB | 5.1 × | no weights |

- **D-FINE-N** was planned as a second pilot. We dropped it before the training: D-FINE-S already had to improve by 19 points to be useful, and D-FINE-N by more.
- **The simple network** is no faster than D-FINE at the same input size. In another project of the author, a similar one gave large birds scores that were too low.
- **ECDet-S** found more birds (72%), but was only 2.4 times as fast, and its license excludes commercial use. We ruled out Ultralytics YOLO because of its AGPL license.

One of our measurements was wrong. The compressed files of D-FINE produced invalid boxes, because the compression had damaged some infinite values. We noticed this when we checked the plan, and decided that only the speed of the trained file counts.

## The teacher

The present detector was trained partly on labels from other models, and the author asked whether we needed a better teacher. We compared several, again at the same rate of false positives:

| Detector | All birds | Birds under 5% of the photo |
|---|---|---|
| Present | 88.6% | 71.3% |
| D-FINE-X | 82.3% | 57.9% |
| RF-DETR Large | 77.6% | 51.4% |
| Present, also on quarters of the photo, averaged with D-FINE-X | **91.0%** | **77.4%** |

No single detector was better than the present one, but the average was, because D-FINE-X finds more of the large birds and the present one more of the small ones. So these two label birds. Boxes drawn by people always take precedence.

The present detector labels heads, eyes, beaks and directions, but on close-ups. For small birds, this raises the share of eyes that are found from 6% to 92%.

## The first attempt

**Length.** We planned 1.5 million samples, 12 passes through the photos, because this fit into the limit of $3. We only compared this with D-FINE's own recipe after the attempt had failed: it uses about 15 million.

**Recipe.** The loss comes from D-FINE, and the mosaics of several photos from the training of the present detector. We trained with inputs of 512 to 768 pixels and chose the size afterwards. At 704 pixels, the result was slightly better, but the speed was only 2.46 times that of the present detector, so we took 672.

**Early check.** We wrote down that equal quality was possible, but not shown. The training therefore had to reach 78% after 250,000 samples, halfway from the COCO weights to the present detector. It reached 80.5%.

**A change.** After 600,000 samples, most false positives were people, other animals and things. We stopped and added three classes for them, whose only purpose is to teach the network what isn't a bird, and 28,404 photos without birds. Then we trained for 1.5 million samples from the weights we had. The result rose from 82.8% to 86.1%.

**Result.** The file has 9.8 MB and is 2.6 times as fast. It is at least as good as the present detector in flocks, and it has false positives in fewer of the photos without birds. But two criteria failed on the validation photos:

| | Present | Small | Limit |
|---|---|---|---|
| Birds found | 88.7% | 85.8% | 2 points lower |
| False positives per 100 photos | 22.0 | 26.9 | 1 more |

A single photo of a sumac bush caused 83 of the 522 false positives. The plan had no exception for such a case, so we didn't use the detector and left the test photos unopened.

## Looking for the cause

The author then added $30 to the budget and asked for more training. We limited the second attempt to $20, and first spent about $3 to find out what was wrong. There were three suspicions:

- **Too little training.** The result was still rising at the end, although slowly.
- **The wrong photos.** Everyday photos of single birds were rare. We had 906, all from COCO.
- **An unfair comparison.** The extra boxes of the present detector had been checked for birds without a label, but not those of the small one.

We ruled out the last one. We judged 226 disputed boxes and photos without knowing which detector they came from, and the difference stayed the same.

The small detector does find the birds, but its scores are too low. It has a box for 95% of the birds that only the present detector reports. It also misses about as many birds in its training photos as in new ones, while it has more false positives in new photos than in its training photos.

Then we ran nine short experiments with 200,000 to 500,000 samples each. The table shows the change in recall in percentage points, averaged over eight rates of false positives. On the evaluation photos, the present detector is 3.8 points ahead.

| Change | Evaluation photos | Flocks |
|---|---|---|
| 300,000 more samples | +0.1 | +0.3 |
| 500,000 more samples | +0.3 | +0.1 |
| Learning the scores and features of the present detector | +0.7 | −2.7 |
| ... no scores in photos with more than four birds | +0.2 | −0.6 |
| Its features, and another loss for the scores | +0.2 | −0.7 |
| Only the other loss | +0.2 | −0.4 |
| Other shares of the sources | +0.2 | −0.2 |
| Other shares and the scores of the present detector | +0.4 | −0.7 |
| Average of five trainings | +0.1 | −0.1 |

Only the +0.7 is clearly larger than the noise. A second network that checks close-ups of uncertain birds made the result worse. So no change of the recipe was enough on its own. The experiments couldn't tell us what many more photos and a much longer training would do.

## The second attempt

- **Photos.** We added 261,817 photos, chosen against the known mistakes: everyday scenes, camera traps, and many photos of other animals, statues and toys. 28.5% of the samples have no bird, and 40% come from photos on which the first small detector made a mistake. In a check of about 170 labeled birds, one wasn't a bird and four were drawings or ornaments.
- **Length.** 8.5 million samples, or 21 passes, are what $9 and 14 hours allow. An RTX 3090 is cheaper per sample, but too slow for this.
- **Teacher.** During the training, the network also learns the scores of the present detector, except in photos without birds or with more than four. We never tested this exact combination.

After 40% of the training, the result has to be better than at the start, or the training ends. We had first proposed a check after 2 million samples that required 1.5 points. We moved it because the learning rate is still high at that point.

**What we expected.** Before the start, we wrote down 1 to 2 points more recall, and a chance of one in four that both failed criteria pass. An earlier estimate, after the experiments, was one in five for at least 2 points.

## The risks

| Risk | What we did | What happened |
|---|---|---|
| Fast, but never good enough | a check after 250,000 samples | passed, but the final criteria failed |
| A long training for nothing | short experiments first, and the check at 40% | recall rose from 85.2% to 87.4%, so it went on |
| Training photos too close to validation or test photos | compared pictures and photographers | 40 photos removed |
| Choices fit the validation photos too well | 1,947 new validation photos | the first detector is behind there, too (94.1% and 97.2%) |

## What we would do differently

- Compare the length with the published recipe before the first training, not after it.
- Use a second validation set from the start. We chose the input size and the thresholds of the first detector on the same photos that we used to judge it.

Even if the second attempt works, we won't know which change helped, because we changed the photos, the length and the teacher at the same time. The budget only allowed one long training.

## Result

The training is still running.
