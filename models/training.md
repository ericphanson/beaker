# How we trained the models, and why

[README.md](README.md) describes how well beaker's models work. The pages here explain how we got there: why we chose a network, which photos we used and how many, how long we trained, what we expected, what the risks were, and what went wrong.

| Model | Network | Photos | Cost |
|---|---|---|---|
| [Detector](detector/training/decisions-v2.md), version 2 | RF-DETR Medium | 115,000 | $7 |
| [Detector, version 3](detector/training/decisions-v3.md) | D-FINE-S | 410,000 | $17 |
| [Species](species/training/decisions-v1.md), version 1 | DINOv2 ViT-S/14 | 779,000 | $3.20 |
| [Species, version 2](species/training/decisions-v2.md) | 8 of the 12 blocks of version 1 | 1,439,000 | $3.80 |
| [Cutouts](cutout/training/decisions.md) | HGNetV2 b0 | 30,000 | $2.50 |
| [Quality](quality/training/decisions.md) | HGNetV2 b0 | 121,000 | $0.65 |

The detector also has an addition that finds the [joints](detector/training/joints/README.md) of a bird. It was trained on 869 labeled birds and 1,000 that a larger model had marked, for about $1.50 for rented GPUs. Another one finds the [water, the ground and the sky](detector/training/stages/README.md) in a photo that becomes the background of a [scene](../docs/development/scenes.md). It was trained on 12,000 photos with labels for each pixel, on a server without a GPU.

[Smaller files](smaller-files/README.md) explains how we later reduced the downloads of all four models by a quarter, without training them again.

Two more pages are about birds that move through a scene: [A map of a bird's parts](cutout/training/parts/README.md) and [View, contact, activity and light](detector/training/details/README.md) describe two models that we tested by hand and then didn't train.

The costs are estimates from running times and account balances, and each page says what they include. The detector's page also covers the classifiers for poses and habitats. Version 3 of the detector and version 2 of the species model are smaller than the versions before them, and beaker has used both since version 0.8.

Claude, an AI model, made most of these decisions between 25 and 29 December 2026. The author of beaker set the goals and the budget, and changed the direction several times. The pages say where. They are based on the plans, logs and notes from that time. If we found no record of a reason, the page says so instead of making one up.

## What the trainings have in common

**We measured existing models first.** For the detector, we built a test set with a source of photos for each kind of failure. It showed that the same network worked much better with its original weights than after the training for beaker 0.6, so we changed the photos. For the cutouts, we compared more than 30 existing models and variants.

**All networks started from published weights.** This limited the choice to networks with pretrained weights under a suitable license. The exceptions are small parts, such as the decoder of the cutout model and the network for locations.

**Larger models made many of the labels.** People have labeled which bird a photo shows, and often where it is, but rarely where its eye is or its exact outline. So we let a larger or more specialized model label the photos, and trained a small one on the result. The risk is that the small model learns the mistakes of the large one. We looked at samples of the labels, ignored the places where a model was unsure or where two models disagreed, and tested against labels by people where they existed.

**Later, we measured the speed before the training.** The speed of a network doesn't depend on its training, so for version 3 of the detector and the cutout and quality models, we timed untrained networks first, and only trained those that were fast enough. For version 1 of the species model, we had only measured the speed of native code, and noticed later that other networks are much faster in browsers. For version 2, we tried two of these networks, but they were not accurate enough.

**Pilots decided between networks,** except for the detector. For version 2, we didn't compare any, and for version 3 only their speed and their published weights. A pilot is a short training of each candidate with the same settings. For the cutout model, each took 4 to 7 minutes. Pilots are good at finding candidates that don't work. They are less reliable for small differences, because we ran each comparison only once: the advantage that decided for the network of the quality model had mostly disappeared at the end of its long training. They also don't predict well how much a long training closes the gap to a larger model: for version 2 of the species model, we expected a gap of 1 point, and there was none.

## How long we trained

We rarely recorded why a training had a certain length. The budget set the limit, and we never stopped a final training because the model had stopped improving. We can only tell afterwards whether it was enough:

| Model | Samples | GPU time | Was it enough? |
|---|---|---|---|
| Detector, version 2 | 750,000 (6.5 passes) in the last run | 4 hours | Not entirely, the loss was still falling slightly |
| Detector, version 3 | 2.1 million, then 7.6 million (19 passes) | 5 hours, then 12 hours | Yes, the last 800,000 samples added 0.1 points |
| Species | 9 million (11.5 passes), then 1.9 million | 2.2 hours | We don't know. After 3.8 million samples, it still improved by 2.2 points |
| Species, version 2 | 12 million (8.3 passes) | 4.7 hours | Yes, it gained less than 0.1 points between the last checks |
| Cutouts | 1.4 million (47 passes) | 1.8 hours | Probably, it hardly improved in the last third |
| Quality | 9 million (74 passes) | 1.3 hours | Yes, the last third was nearly useless |

A sample is one photo that is shown to the network once, and a pass is as many samples as there are photos.

Only the quality model and version 3 of the detector had a rule for when to give up.

**Machines.** We rented single GPUs, mostly an RTX 3090 or 4090, by the second. Cheap offers were often broken: several machines never started, or their GPU didn't work. Before the last run of the detector, we made the training almost twice as fast (53 instead of 28 photos per second), so it cost about half as much.

## What we expected, and what happened

| | Expected | Result |
|---|---|---|
| Detector, version 2 | No numbers | 76% instead of 23% of the birds in flocks, but too many false positives in difficult photos |
| Detector, version 3 | 1 to 2 points more recall than in the first attempt, and one chance in four that both failed criteria pass | 2.4 points more. In the test, recall passed, but false positives failed by 0.3 per 100 photos, and four other criteria failed as well |
| Species | No numbers | 87% correct without and 93% with location |
| Species, version 2 | 1 point fewer correct names than version 1 | Up to 1.2 points more. But it named more birds of unknown species, so it failed one of five criteria until we raised its thresholds |
| Cutouts | No more failures than ISNet, perhaps more than BiRefNet_lite | Fewer than both |
| Cutouts, version 2 | Fewer lost legs | Fewer, but it narrowly failed two of four criteria, so beaker doesn't use it |
| Quality | "A fair chance" to pass the test | Passed |

For version 2 of the detector and version 1 of the species model, we didn't write down any expectation or criteria. That was a mistake, because without them, a model can't fail. All later models had criteria before the test.

## Which risks became real

- **Mistakes in the labels of the teacher.** The first labels for heads, eyes and beaks were bad, although their number looked right. We only noticed it when we looked at samples.
- **Rare kinds of photos.** The detector rarely reports a bird in ordinary photos without one. But version 2 did so in 23.5% and version 3 in 17.2% of the photos that had fooled another classifier.
- **Unknown species.** If the species model doesn't know a bird, it still names a wrong species in about 10% of the photos. Version 2 did this more often in its test, although it identified more of the other birds correctly.
- **Errors that our measure didn't show.** The cutout model passed its test, although a quarter of the birds with thin legs lose part of one. A leg is too small to count as a failure.
- **Numbers that are too large.** The long training of version 3 of the detector broke when the scores of its attention exceeded the range of 16-bit numbers. We noticed it more than an hour later, because the automatic check left out the validation photos that showed it.
- **Licenses.** Only during the first run of the quality model did we notice that many of the photos came from collections for non-commercial use. We replaced them for the final run.
- **Lost logs.** We didn't copy all logs from the rented machines or lost them later, so the curves of the species and cutout models have gaps.

## What we would do differently

1. Write down the goal, the criteria and what we expect before any training, even for a first version.
2. Check licenses, and who took the photos, before the first run and not during it.
3. Measure validation photos regularly, and decide in advance when to stop.
4. Copy the complete log during the training.
5. Change one thing at a time if the budget allows it. When we changed the network, the photos and the length together, we couldn't tell which of them had helped.
6. Look at samples early, and not only at numbers. This is how we found the bad labels and the missing legs.
