# Joints of birds

**Work in progress.** The birds are chosen, and those for dev and test are labeled. The 570 birds for training have no labels yet, and nothing has been trained.

To move the head, the tail, the legs and the wings of a cutout, beaker has to know where they begin and end. We want to read that from the detector, instead of running another model: a small head gets the final feature of a bird's query and the detector's feature maps inside its box, and returns the joints. The detector itself stays as it is, so none of its results change.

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

## Head

`detector_model/joints/head.py` has the first version: it samples four feature maps on a grid of 24 x 24 places over the box, and a few small convolutions return a map for each joint, whose maximum is its place, and whether it is visible. Nothing is trained or measured yet.
