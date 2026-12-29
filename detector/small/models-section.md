<!-- Proposal for the section "Detector" of docs/models.md, if beaker uses the small detector. Its first two paragraphs, "Labels" and
"Training", describe the present detector, which becomes the teacher of this one. In the table of all models: D-FINE-S, 10.2 million
parameters, input of 640 × 640 pixels, 9.8 MB (8.5 MB with gzip), 410,000 training photos. -->

## Detector

All commands that work on birds start by detecting them, so their results depend on the detector. Beaker 0.8 has a new one, which is a third of the size of the detector of beaker 0.7 and almost three times as fast without a GPU.

**Labels.** We started from the 125,600 photos of the old detector and of more flocks, and added 285,000 others: photos without birds, everyday scenes, photos from camera traps, and photos of animals, statues and toys that resemble birds. Where people had drawn bounding boxes, we kept them. The other birds were labeled by the old detector together with D-FINE-X, a much larger model, because the average of both was better than each of them. The old detector also labeled the heads, eyes, beaks, orientations, poses and habitats.

**Training.** The network is D-FINE-S, with weights from Objects365 and COCO at the start. A first training with 2.1 million samples wasn't enough: the detector missed 3 points more birds than the old one. The second one used 7.6 million samples from 410,000 photos and took about 12 hours on an RTX 5090.

![Losses and recall of all trainings. In the first attempt, recall rises from 78% to 86% and stays below the 88.6% of the old detector. In the second attempt, the losses fall slowly until 7.1 million samples, where all of them jump. The new end from 6.8 million samples continues the old curves. Recall on the second validation set exceeds that of the old detector after 2 million samples, recall in flocks does so from the start, and recall on the evaluation photos stays 1.2 points below.](models/small-detector-training.svg)

The faint lines are the values in the log, and the strong lines are running medians. The losses jump after 7.1 million samples because the attention scores became too large for 16-bit numbers. We [repeated the end of the training](training/small-detector.md#the-overflow) with 32-bit attention.

**Results.** We compared both detectors once on photos that hadn't been used before:

| | Beaker 0.7 | Beaker 0.8 | Difference (95% interval) |
|---|---|---|---|
| Birds found | 89.1% | 89.7% | +0.6 [−1.0, +2.5] |
| Birds found in photos of flocks | 82.5% | 85.2% | +2.7 [+1.5, +4.0] |
| Photos without birds that get one, difficult ones | 23.5% | 17.2% | −6.3 [−11.1, −1.4] |
| The same, 2,000 photos of other animals | 1.65% | 1.45% | −0.20 [−0.80, +0.40] |
| False positives per 100 photos | 22.4 | 23.7 | +1.3 [−6.1, +10.5] |
| Beaks right | 90.0% | 86.5% | −3.5 [−6.0, −0.9] |
| Median error of the orientation, head and body | 2.9° and 2.3° | 2.8° and 2.8° | |
| Time per photo in WebAssembly, 2 threads | 1,022 ms | 358 ms | 2.9 times as fast |

Cutouts, collages and species are about as good as before. The [test](../evaluation/detector/PLAN-small.md) had 14 criteria, of which the new detector passed 9.

**What didn't work.** Nine [short experiments](../detector/small/README.md#what-limited-the-first-attempt) with other losses, other shares of the photos and a second network for uncertain birds improved the first detector by less than a point.

**Weaknesses.** The detector misses 14% of the visible beaks instead of 10%, and it reports a habitat in 70% instead of 74% of the photos. `beaker cull` agrees with the choices of photographers slightly less often (60% instead of 61% of the comparisons, which may be chance). Dense groups of other animals, such as seals on a beach, can still result in dozens of false positives. The new detector misses more birds that are right in front of a camera trap, and it is more confident when it is wrong, so beaker marks fewer false positives as doubtful. With WebGPU, it isn't faster than the old one.
