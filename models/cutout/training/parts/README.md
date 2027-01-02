# A map of a bird's parts

**We didn't train this model, because it isn't needed.** The idea was a small addition to the cutout model that says for each pixel whether it belongs to the head, the body, the near wing, the far wing, the tail or the legs. Animations could then draw each wing as a layer of its own, so that it can beat without tearing the body. We drew such maps by hand first, and tested what a perfect model would add. For most flying birds, it adds nothing to what the [joints](../../../detector/training/joints/README.md) already make possible.

[animation.md](../../../../docs/development/animation.md) describes how beaker moves birds without it.

## What we compared

Both variants move the wings by the same angles, from 80 degrees below to 80 degrees above their position in the photo:

- **Joints alone:** the cutout is one mesh, and the joints of the wings decide how far each place moves.
- **Wings as layers:** the far wing, the body and the near wing are drawn one after the other, with a map that we drew by hand. What a wing uncovers is filled with the colors next to it.

![Two terns with their wings at six angles, each with the joints alone and with the wings as layers](parts.jpg)

The far wing of the first tern begins behind its bill. With the joints alone, it drags the bill along, and the layers prevent that. The wings of the second tern don't touch anything else, and both variants look the same. Most flying birds are like the second one.

An agent (Claude Sonnet) judged pictures with nine angles in steps of 20 degrees, without being told which variant it saw. [JUDGING.md](JUDGING.md) has its instructions. The range of a bird is the angle between the lowest and the highest position that it can reach without a frame that looks broken.

## Results

We first chose 12 flying birds whose wings overlap the body or each other, because the layers should help them most. They did: the range at the median was 100 degrees instead of 60.

But chosen birds don't show how often this matters. So we also drew the wings of 20 random flying birds from the training and dev birds of the joints. Before we had any result with layers for them, we wrote down when to go on: the layers had to add at least 30 degrees at the median, or lift at least a third of the birds with less than 60 degrees above that, and at least two birds. At most 2 of the 20 birds could lose 40 degrees or more. For the birds with less than 60 degrees, we added three from ten more random birds. A second agent judged both variants of all 23.

| | Joints alone | Wings as layers |
|---|---|---|
| Range at the median, 20 random birds | 100 degrees | 100 degrees |
| Birds with the same range in both | 16 of 20 | |
| Birds that gain at least 40 degrees with layers | | 1 of 20 |
| Birds that lose at least 40 degrees with layers | | 2 of 20 |
| Birds with less than 60 degrees that reach 60 with layers, from all 23 | | 1 of 6 |

Both reasons to go on failed. The two birds that lose range are partly the fault of our trial, which moves the narrow visible part of a wing in the wrong way. If we count them as equal, the result is the same.

We also tried four perched and standing birds, and saw no difference when they nod or move the tail.

## What helped instead

The test showed that the joints alone allow much larger wing beats than the animations used. Two limits, which prevent torn pictures, left a range of 27 degrees at the median of 30 random flying birds. Without them, 100 degrees look fine. This needs one correction: where the mesh folds over itself, transparent pixels must not erase what is below them. It also needs a rule for how far each bird can go, because that varies from 0 to 160 degrees.

One of the six birds with a small range had its long tail mistaken for a second wing. That is a problem of the joints, and it can be fixed without a map.

## Limitations

- The judges saw still frames and no motion. On the 23 birds with joints alone, which both of them judged, they agree within 20 degrees for 21. They are the same model, so they may share errors.
- Claude drew all maps by eye, and nobody else checked them.
- The random birds are those in which the joints find at least one wing. In 20 of 231 flying birds, they find none, and in 25 more only one of two visible wings. A map could help there, but better joints would as well.
- With 20 birds, we can't exclude that up to a quarter of all flying birds gain from layers. If animations of birds like the first tern become important, this is worth another look. `models/cutout/training/parts/draw.py` draws a cutout with rulers, and turns polygons into a map. The code of the trial is on the branch `eph/parts-trial`.
- We didn't test what mistakes in a map would cost, because even maps without mistakes didn't help enough.
