# Joints of birds

**Work in progress.** The head is trained and tested, but beaker doesn't include it yet.

To move the head, the tail, the legs and the wings of a cutout, beaker has to know where they begin and end. We want to read that from the detector, instead of running another model: a small head gets the final feature of a bird's query and the detector's feature maps inside its box, and returns the joints. The detector itself stays as it is, so none of its results change.

On the test birds, the head finds 89% of the visible joints, and 92% of those are off by less than 10% of the bird's length. For each bird, it needs 1.2% of the multiplications of one run of the detector.

## Joints

There are 16, and each can be hidden: the tip of the bill, the base of the neck, the base and the tip of the tail, and on both sides the leg (where it leaves the feathers), ankle, foot, shoulder, wrist and wing tip. [LABELS.md](../../detector_model/joints/LABELS.md) defines them.

Which leg is the left one doesn't matter for an animation, and it is hard to tell in side views and silhouettes. So the loss and the errors use whichever assignment of the two legs fits better, and the same for the wings. A leg must still have its own ankle and foot.

## Birds

All photos are from iNaturalist, with a CC0 or CC BY license. We screened about 3,180 of them with the detector, and kept birds that aren't cut off, are at least 200 pixels long and 12% of the photo, and have no other bird in front of them. Only about 2% of the birds in a random draw are flying, so we searched for observations whose description mentions flight.

| | Flying | Long legs | Other | Photographers |
|---|---|---|---|---|
| Test | 80 | 30 | 90 | 200 |
| Dev | 30 | 15 | 45 | 81 |
| Training | 210 | 90 | 270 | 517 |

No photographer is in two of these sets. Those of dev and test have an iNaturalist account that is newer than the photos of iNaturalist 2017, and aren't among the photographers of the detector's training photos as far as we know them. For about 5,100 photos of flocks and 20,800 photos of other organisms in the detector's training set, we don't have the names.

## Labels

Agents (Claude Sonnet) marked the joints by eye, on crops of 640 pixels with rulers from 0 to 100. Two agents labeled each test bird independently. Distances are in percent of the longer side of the bird, for joints that both marked:

| Joint | Median | Below 5% | Below 10% | Same answer whether it is visible |
|---|---|---|---|---|
| Bill | 0.6 | 93% | 98% | 98% |
| Neck | 2.5 | 82% | 100% | 98% |
| Base of the tail | 2.7 | 83% | 99% | 95% |
| Tip of the tail | 1.3 | 87% | 99% | 97% |
| Leg | 1.2 | 92% | 99% | 93% |
| Ankle | 1.2 | 81% | 92% | 95% |
| Foot | 1.2 | 88% | 99% | 96% |
| Shoulder | 3.8 | 66% | 98% | 94% |
| Wrist | 2.7 | 75% | 95% | 90% |
| Wing tip | 1.2 | 89% | 97% | 94% |
| All | 1.7 | 84% | 98% | 94% |

One of the six agents placed its points too low, by 2 units of the ruler at the median. Another agent labeled its 67 birds again, with instructions that warn of this error, and the table has these labels. Before that, the median of all joints was 2.5%. All labelers are the same model, so they may share errors that this comparison doesn't show.

The 90 dev birds were labeled in two batches, and the 570 training birds in nine, each by its own agent. We compared the bills with the detector's boxes around the beaks, and the outermost joints with the sides of the bird's box, to find agents that place all points too far to one side. The offsets were at most 0.65 units of the ruler at the median, so we repeated no batch. 20 of the training pictures were not usable, mostly because the bird is too blurred or hidden.

43 dev birds were labeled a second time. The two labelings are 2.5% apart at the median, and 99% of the joints are within 10%. But both have some of the same errors, for example at a few bills, so the labels are less accurate than their agreement suggests.

## Head

`detector_model/joints/head.py` samples four feature maps of the detector on a grid of 32 x 32 places, which covers 1.15 times the box of the bird. One map comes from the backbone, and three from the encoder. A linear layer reduces their 832 channels to 208 principal components of the training birds. Four residual blocks with depthwise convolutions follow, with 96 channels and dilations of 1, 2, 4 and 1. For each joint, the head returns a map whose maximum is the place of the joint, and a score for whether it is visible, from the features at that place and the query of the bird.

The head has 181,000 weights including the principal components, which are 740 kB with 32 bits and would be about 180 kB with 8 bits. It needs 0.15 billion multiplications per bird, and one run of the detector needs 12.6 billion. On one core of a server, the head takes 7 ms and the detector 390 ms.

## Training

Since the detector is frozen, we computed its features only once, for 52 views of each training bird: the whole photo, a close-up, the mirror images of both, and 48 random views with other sizes, places, angles, colors and contrasts. After that, one training takes about a minute on an RTX A4500, or about 20 minutes on one core of a CPU. The features and all trainings for the comparisons below took 35 minutes on that GPU.

The loss is the divergence between the map and a normal distribution around the label, plus the distance between the mean of the map and the label, plus the cross-entropy of the visibility. We trained for 120 epochs with AdamW, a learning rate of 0.003 with cosine decay, dropout of 0.3 and batches of about 50 birds, and used an exponential moving average of the weights.

![Losses and errors by epoch, and errors by the number of training birds](../models/joints-training.svg)

The first two plots show three seeds. The loss on dev doesn't improve after about 40 epochs, and the errors stay the same after 60. Dropout and the moving average affect only one of the two losses, so the gap between them is not only overfitting. In the third plot, heads with 12 random views per bird were trained on fewer birds, with the same number of steps. More birds still help: with 550 instead of 300, about 1.5 points more of the joints are within 10%.

## Choice of the head

Dev has only 90 birds, which is too few to choose between similar heads. So we compared four sizes by cross-validation on the 550 training birds: each of five heads was trained on 440 birds and measured on the 110 others. "Within 10%" counts all visible joints, whether the head takes them for visible or not. The last column is the difference to the head with 96 channels and its 95% interval.

| Channels | Dropout | Multiplications (% of the detector) | Median error (%) | Within 10% (%) | Difference |
|---|---|---|---|---|---|
| 48 | 0.2 | 0.7 | 2.6 | 87.7 | −0.9 (−1.7 to 0.0) |
| 64 | 0.3 | 0.8 | 2.5 | 88.0 | −0.5 (−1.4 to 0.4) |
| 96 | 0.3 | 1.2 | 2.5 | 88.5 | |
| 128 | 0.5 | 1.7 | 2.3 | 89.4 | +0.8 (−0.1 to 1.8) |

The differences are small. If a joint must also be recognized as visible, the head with 128 channels is no better than the one with 96 (0.1 points, −1.0 to 1.1), while the one with 48 is worse by 1.8 points (0.7 to 2.9). So we chose 96 channels. More layers and more random views made no clear difference on dev, and more dropout helped a little. `detector_model/results/joints-variants.jsonl` has the options and results of these 31 trainings. Seed 0 is the head that we would release, which we decided before we saw the results of the seeds.

The table is for the features of the whole photo. If the detector runs again on a close-up of the bird, 1.2 points more of the joints are within 10% (0.3 to 2.2), and 1.8 points more of birds that are smaller than 30% of the photo. That isn't worth another run of the detector for each bird, so the head uses the features of the photo, on every device.

The limit for the visibility is the one at which the head finds 10% of the hidden joints of the training birds in the cross-validation. The dev birds were not used for it, and the rate there is the same.

## Results on dev

This is for the 90 dev birds with the features of the whole photo, as means of three seeds. We chose the options of the head on the same birds, so the numbers may be slightly too good. In the cross-validation, 91% of the joints that the head found were within 10%, and it found 86% of them. "Found" is how many of the visible joints the head finds, and "false" how many of the hidden joints it finds. Distances are in percent of the longer side of the bird.

| Joint | Labels | Median | Below 5% | Below 10% | Found | False |
|---|---|---|---|---|---|---|
| Bill | 81 | 1.1 | 88% | 99% | 96% | 59% |
| Neck | 89 | 3.5 | 67% | 96% | 94% | – |
| Base of the tail | 80 | 4.0 | 67% | 97% | 93% | 80% |
| Tip of the tail | 81 | 2.3 | 71% | 94% | 94% | 70% |
| Leg | 57 | 2.3 | 76% | 89% | 71% | 8% |
| Ankle | 16 | 5.1 | 52% | 91% | 69% | 3% |
| Foot | 82 | 2.4 | 80% | 93% | 73% | 14% |
| Shoulder | 47 | 3.2 | 65% | 85% | 98% | 6% |
| Wrist | 96 | 4.0 | 62% | 86% | 78% | 10% |
| Wing tip | 106 | 2.3 | 68% | 85% | 86% | 10% |
| All | 735 | 2.8 | 71% | 92% | 87% | 10% |

| Birds | Median | Below 5% | Below 10% | Found | False |
|---|---|---|---|---|---|
| Flying (30) | 2.5 | 75% | 91% | 90% | 14% |
| Long legs (15) | 2.6 | 70% | 93% | 88% | 7% |
| Other (45) | 3.3 | 68% | 92% | 83% | 9% |

Only 9 or 10 of these birds hide their bill or their tail. In the cross-validation, with 32 hidden bills and 55 hidden tails, the head still finds 66% of the hidden bills and 47% of the hidden tails. So it often can't tell whether they are hidden.

For 43 of these birds, we can compare the head with the second labeling, and with the rig that the animation derives from the outline of the cutout. Both are measured against the first labeling. The numbers are the visible joints that were found and are within 10%.

| Joint | Labels | Second labeling | Head | Rig from the outline |
|---|---|---|---|---|
| Bill | 38 | 97% | 94% | – |
| Neck | 43 | 95% | 89% | 67% |
| Base of the tail | 37 | 89% | 91% | 51% |
| Tip of the tail | 38 | 92% | 92% | 50% |
| Leg | 21 | 100% | 65% | 33% |
| Ankle | 4 | 75% | 50% | – |
| Foot | 37 | 95% | 72% | 19% |
| Shoulder | 23 | 100% | 84% | – |
| Wrist | 44 | 86% | 77% | – |
| Wing tip | 51 | 96% | 76% | – |
| All | 336 | 94% | 82% | 24% |

The rig has no bill, ankles or wings, and its neck begins at the head, so it isn't fair to compare all joints. For the base and the tip of the tail, the legs and the feet of the 86 dev birds for which there is a rig, the head finds 80% of the joints within 10%, and the rig 46%. The 95% interval of the difference is 26 to 43 points for seed 0.

## Criteria for the test

We wrote these criteria down before anyone looked at the results on the test birds. The test runs once, with seed 0, the features of the whole photo and the limit from the cross-validation. Whatever the result is, neither the head nor the limit changes afterwards. Each number is the mean over both labelings of the 200 test birds, and the criterion applies to the number itself, not to its interval.

1. Of the visible joints that the head finds, at least 88% are within 10%, and their median error is at most 3.5%.
2. The head finds at least 82% of the visible joints, and reports at most 13% of the hidden ones.
3. For flying birds, birds with long legs, and other birds separately, at least 84% of the visible joints that the head finds are within 10%.
4. For the base and the tip of the tail, the legs and the feet, the head finds at least 20 points more of the visible joints within 10% than the rig from the outline, and the lower end of the 95% interval of the difference is above 10 points.
5. Of the birds that the detector finds, at most 20% have a visible joint that the head finds and places more than 20% off, because one such joint spoils the animation of the whole bird.

If the detector doesn't find a bird, all of its joints count as not found, and the same applies to the rig if there is none for a bird, for example because beaker makes no cutout of it. The fourth criterion is decided on the birds that have both, and we also report it for all birds.

The limits come partly from what we expect after dev and the cross-validation. So passing them mainly confirms those results, and only the comparison with the rig shows that the head is worth having.

A joint that fails doesn't decide about the head, but the animation only uses joints of which at least 80% are within 10%, with a median error of at most 5%. It doesn't use the visibility of the bill, the neck and the tail.

There is one more condition for including the head in beaker, which doesn't need the test birds: the outputs of the detector stay bit for bit the same, the head needs at most 2% of the detector's multiplications and 1 MB, and 99% of the joints from the engine for browsers are within 0.5% of the bird's length of those from ONNX Runtime.

`detector_model/joints/criteria.py` checks the five criteria.

## Results of the test

The head passes all five criteria. 198 of the 200 test birds count: two were not usable in either labeling, and one more in only one of them. The detector found all of them, and one had no rig.

| Criterion | Limit | Result | 95% interval | |
|---|---|---|---|---|
| 1. Found joints within 10% | at least 88% | 92.1% | 90.6 to 93.7 | passed |
| 1. Median error | at most 3.5% | 2.4% | 2.3 to 2.6 | passed |
| 2. Visible joints that are found | at least 82% | 88.9% | 86.9 to 90.8 | passed |
| 2. Hidden joints that are reported | at most 13% | 10.5% | 8.8 to 12.2 | passed |
| 3. Within 10%, flying birds | at least 84% | 92.2% | 89.8 to 94.3 | passed |
| 3. Within 10%, birds with long legs | at least 84% | 92.6% | 87.5 to 96.7 | passed |
| 3. Within 10%, other birds | at least 84% | 91.8% | 89.2 to 94.1 | passed |
| 4. Tail, legs and feet, more than the rig | at least 20 points, interval above 10 | 29.2 points | 23.6 to 34.8 | passed |
| 5. Birds with a joint more than 20% off | at most 20% | 18.5% | 13.6 to 24.0 | passed |

The fifth criterion is the closest one. Its interval includes the limit, and against one of the two labelings alone the result would be 20.2%, against the other 16.8%. For the fourth one, the head finds 80% of these joints within 10% and the rig 51%. Counting the bird without a rig, the difference is 29.4 points.

The columns are the same as for dev, as means over both labelings, with 95% intervals for some of them:

| | Labels | Median | Below 5% | Below 10% | Found | False |
|---|---|---|---|---|---|---|
| Bill | 184 | 0.9 | 87% | 95% (91 to 98) | 98% (95 to 99) | 43% (19 to 69) |
| Neck | 190 | 2.9 | 79% | 95% (92 to 98) | 99% (97 to 100) | 71% (33 to 100) |
| Base of the tail | 173 | 3.5 | 64% | 93% (89 to 96) | 98% (96 to 100) | 72% (54 to 88) |
| Tip of the tail | 170 | 1.8 | 82% | 91% (87 to 95) | 97% (94 to 99) | 69% (51 to 85) |
| Leg | 116 | 2.6 | 79% | 92% (86 to 97) | 75% (66 to 84) | 4% (2 to 7) |
| Ankle | 46 | 2.2 | 82% | 91% (82 to 98) | 83% (71 to 93) | 3% (1 to 4) |
| Foot | 154 | 2.2 | 81% | 93% (89 to 97) | 72% (64 to 80) | 13% (8 to 18) |
| Shoulder | 146 | 3.4 | 69% | 92% (88 to 96) | 89% (83 to 94) | 6% (3 to 9) |
| Wrist | 230 | 3.7 | 64% | 88% (84 to 92) | 83% (78 to 88) | 15% (11 to 20) |
| Wing tip | 256 | 1.7 | 82% | 91% (87 to 95) | 87% (83 to 91) | 13% (8 to 18) |
| Flying (80 birds) | 757 | 2.3 | 77% | 92% (90 to 94) | 94% (93 to 96) | 10% (7 to 13) |
| Long legs (30) | 277 | 2.4 | 78% | 93% (88 to 97) | 93% (90 to 96) | 16% (12 to 21) |
| Other (88) | 632 | 2.6 | 75% | 92% (89 to 94) | 80% (76 to 84) | 9% (7 to 12) |

The results are about the same as on dev and in the cross-validation. All joints are good enough for the animation, according to the limits above. The least accurate one is the wrist. The false rates of the bill, the neck and the tail are for only 7 to 28 birds.

This table compares the head with the second labeling and the rig, for the 196 birds that all of them have. The numbers are the visible joints that were found and are within 10%. For the second labeling, it is the mean of each labeling measured against the other one.

| | Labels | Second labeling | Head | Rig from the outline |
|---|---|---|---|---|
| All | 1661 | 93% (92 to 94) | 82% (80 to 84) | 27% (25 to 30) |
| Bill | 183 | 97% (95 to 99) | 93% (89 to 96) | – |
| Neck | 190 | 99% (98 to 100) | 94% (91 to 97) | 76% (70 to 82) |
| Base of the tail | 172 | 96% (94 to 98) | 91% (87 to 95) | 59% (52 to 66) |
| Tip of the tail | 169 | 98% (96 to 99) | 88% (83 to 93) | 66% (59 to 73) |
| Leg | 116 | 87% (82 to 91) | 69% (60 to 78) | 44% (35 to 52) |
| Ankle | 46 | 75% (61 to 86) | 76% (63 to 86) | – |
| Foot | 154 | 94% (91 to 96) | 67% (58 to 75) | 30% (23 to 37) |
| Shoulder | 146 | 90% (86 to 94) | 82% (75 to 88) | – |
| Wrist | 230 | 87% (82 to 91) | 74% (68 to 79) | – |
| Wing tip | 254 | 93% (90 to 96) | 80% (74 to 84) | – |
| Flying birds (79) | 756 | 94% (92 to 96) | 87% (84 to 90) | 21% (19 to 23) |
| Birds with long legs (30) | 277 | 92% (90 to 94) | 86% (80 to 92) | 34% (28 to 41) |
| Other birds (87) | 628 | 92% (90 to 94) | 74% (69 to 78) | 32% (28 to 36) |

A second labeling is 11 points better than the head (9 to 13). Most of that is from joints that the head doesn't find, in particular feet and legs. The head is about as good as a second labeling only for ankles, about which the labelers agree least.

## Second round: rules

This section was written on January 1, 2027 at 02:00 UTC, when the teacher was measured, and before any head was trained with birds that it had marked.

**The teacher** is DINOv2 (ViT-B/14), fine-tuned on our labels. It is much larger than the detector, so beaker can't use it, but it can mark the joints of thousands of other birds from which the head learns. Five teachers were trained in the same cross-validation as the head. The rule for which joints they may mark was written down after the first fold and before the other four. For legs and feet, it asked for at least 6 points more standing feet with the same share of false ones, and a 95% interval without zero. That was met. For wings, it asked for a higher share of birds with all visible wings in place in each of the five folds. That wasn't met: the teacher is better in four folds and by 15 points over all, but in the first fold it has 28 of 34 birds right, and the head has 29. This fold was already known when the rule was written, so the rule was badly chosen. We keep to it nevertheless, and the marks for wings don't count as confirmed.

Two questions are left, which are about the head and not about the teacher. All results are from the cross-validation on the 550 birds of the first round, and each variant counts as the mean of two seeds. The teacher of a fold hasn't seen its birds, and no photographer of the held-out birds has a marked bird in the training. Two measures decide:

- **Feet:** the share of the labeled feet of standing birds that are found within 10%, with the limit for the visibility at which 15% of the hidden feet are reported.
- **Wings:** the share of flying birds with all visible wings in place, which means that the shoulder is within 10% and the tip within 15%.

1. **Do marked birds help?** We first add 1,000 of them for each fold. They help if feet or wings are better than without marked birds, and neither is worse by more than 2 points. If they don't help with wings marked or masked, we stop there. If they help, we add all marked birds. These are kept unless feet or wings are worse than with 1,000 by more than 2 points, or both are worse.
2. **Do the marks for wings count?** They do only if more birds have all visible wings in place than with these marks masked in the loss, compared bird by bird, with a 95% interval without zero, and if feet are worse by at most 2 points. Otherwise the wings are masked. This is decided with the number of marked birds that is kept after the first question, and there is no third variant.

## Limitations

- The head misses more than a quarter of the legs and feet that the labelers saw. Of the 37 legs and feet of flying test birds, it finds only 28%.
- Wrists of folded wings are often more than 5% off. The labelers agree less about them, too.
- Sometimes both sides end up in the same place. If the head finds both wrists of a test bird, that is wrong for 1 in 13 birds, and for 1 in 28 with the tips of the wings. In long-legged birds that fly, the head can mistake the feet for the tail, and in silhouettes the front of the bird for its back.
- About 40% of the birds have at least one joint that is off by more than 10%, and 15 to 20% have one that is off by more than 20%. An animation must be able to cope with that, for example by leaving out a wing whose parts have impossible lengths.
- The labels come from a language model. Where the head and a label disagree, the label is sometimes wrong.

We looked at the ten test birds with the largest errors after the results were written down:

- In five flying birds, joints of both wings are on the same wing. In three of them, the other wing is blurred, seen from its edge or partly hidden, and in two it is easy to see.
- In four birds, the tip of a wing and the tip of the tail are mixed up, or the tip of a wing is on the body. One of these is a dead owl with a spread wing, and one is also among the five above.
- One bird holds up a leg, and the head puts both legs on the other one.
- In one blurred bird, both labelings have the head and the tail in the wrong places, and the head is right. We left the labels as they are.

