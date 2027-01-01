# Stages from people's own photos

**Work in progress.** The training isn't finished, and nobody has looked at the results on the test photos.

In a scene, birds from several photos move in front of a background. If the background is somebody's own photo, beaker has to know where its water, its ground and its sky are, so that ducks swim on the lake and not on the lawn. It also has to know which photos can be a background at all.

As with the [joints](joints.md), we read this from the detector's feature maps, instead of running another model. The detector stays as it is, so none of its results change. There are two small additions:

- **The map** tells for each of 40 x 40 cells of the photo whether it shows sky, water, ground on which birds can stand, or something else.
- **The score** tells how likely it is that the photo is a good stage.

A scene doesn't use the map itself, but what follows from it: the end of the sky, and a band of rows for the water and one for the ground, in which at least 95% of the width is that surface. A rough horizon gives the size of far and near birds. People will be able to correct all of this.

## Photos and labels

| Use | Photos | Labels |
|---|---|---|
| Training of the map | COCO train2017 | Pixel labels of COCO-Stuff |
| Training of the map | 813 photos of reeds and other high grass from iNaturalist (CC0 or CC BY) | Weak: whatever looks like ground is something else |
| Training of the score | 590 photos of birds, by 590 people on iNaturalist and Flickr | Judged by the author (Claude) on sheets of small pictures |
| Dev | 1,616 landscapes of COCO val2017 | Pixel labels of COCO-Stuff |
| Dev | 21 good stages from iNaturalist and Flickr | Outlines by the author |
| Dev | 36 of the 590 photos | Outlines by an agent (Claude Sonnet) |
| Test | 120 photos of birds, by 120 other people: 60 from iNaturalist and 60 from Flickr | Outlines by agents (Claude Sonnet) |

[COCO-Stuff](https://github.com/nightrome/cocostuff) has the annotations of 164,000 photos of [COCO](https://cocodataset.org) with 172 classes. Its README gives the license of the annotations as CC BY 4.0. The photos belong to their photographers, and their use must follow the terms of Flickr. We only train on them, as the detector does, and publish none of them. `detector_model/stages/surfaces.py` has the list of the classes that we count as sky, water and ground. The cells behind birds are unknown, and so are floors, because they are ground for a bird but not a stage.

COCO-Stuff has one class for grass, whether it is a lawn or a stand of reeds. A walker in the reeds looks wrong, so we added photos of 14 kinds of reeds and high grass from iNaturalist. What a first head takes for ground in them counts as something else, with a quarter of the weight. 600 of these photos are for training, and 213 show how much high grass is still taken for ground.

No photographer of the test is in any other group of the table, or in a list of photographers of our other training and test photos, as far as we know the names. Among the other groups, a few people appear twice: 23 in the photos of high grass and in those for the score, and up to 6 of the 21 dev stages are by people with a photo in one of these two. We don't know the names of the photographers of COCO, but left out everybody of whom we found a photo in COCO. On iNaturalist, the test only has accounts that are newer than iNaturalist 2017, from which the detector learned. The test photos were drawn at random from photos with the name of a bird, and the detector had to find a bird in them. Nobody looked at them before the criteria below were written down, and nobody compared their labels with a head before the head was chosen. `detector_model/results/stages-test.csv` lists them.

[LABELS.md](../../detector_model/stages/LABELS.md) has the instructions for the outlines. On the 36 dev photos, the agent and the author agree for 28 of the 30 photos that the author judged as good or as no stage. But the agent called all 6 photos good in which the author sees little room. After that, we made the definition of "limited" more precise. The dev photos weren't labeled again.

## Choice of the head

We trained two candidates on all 11,997 photos of COCO, one with the photos of high grass and one without them. Before they were finished, we decided to take the one with high grass, unless it offers bands in over 10 points fewer of the good stages and isn't better at wrong places.

| On dev | With high grass | Without |
|---|---|---|
| Cells of COCO val2017 that are right | 91.6% | 91.5% |
| Cells of held-out photos of high grass that count as ground | 1% | 3% |
| Birds in a wrong place: COCO val2017 | 2.0% | 1.8% |
| Birds in a wrong place: 21 stages (photos with over 10%) | 2.0% (1 of 19) | 3.0% (2 of 19) |
| Birds in a wrong place: 36 random photos, if offered (photos with over 10%) | 6.4% (3 of 14) | 4.6% (2 of 15) |
| Of the good stages among these, offered with a band | 74% (14 of 19) | 79% (15 of 19) |

So we chose the head with high grass. Apart from the high grass itself, the differences are too small to mean anything.

The file of the chosen head has the SHA-256 checksum `d05efc0c…`, and the weights of the score `02044ed8…`.

## Criteria for the test

We wrote these criteria down before the test photos were labeled. The test runs once, with a head that is chosen before. Whatever the result is, the head and the limits don't change afterwards.

What matters is what a person would see: a duck on the lawn. So we put 100 birds of plausible sizes on random places in each band, and count how many of them are in a wrong place according to the outlines. A swimmer or walker is in a wrong place if more than 15% of the width on which it swims or stands is another surface, or if something in front covers more than 10% of it. In a photo that is no stage according to the labels, all birds are in a wrong place.

beaker never offers photos in which a bird takes up half of a side or more, because there is no room. All numbers are for the other photos. A photo is offered if its score is at least 0.5.

| | Criterion | On dev |
|---|---|---|
| 1 | In the offered photos with a band, at most 10% of the birds are in a wrong place | 6 to 7% |
| 2 | In at most 25% of these photos, more than one bird in ten is in a wrong place | 18 to 20% |
| 3 | In at most 10% of these photos, more than half of the birds are in a wrong place. A wrong map with a high score is the worst case | 6 to 7% |
| 4 | Of the good stages with water or ground, at least 70% are offered with a band | 79 to 89% |
| 5 | On these good stages, the fraction of birds in a wrong place is at least 20 points lower than without the map, if the lower half of the photo counts as water or ground, depending on the habitat | 28 to 34 points |
| 6 | A good stage has a higher score than a photo that is none in at least 90% of all pairs | 99% |
| 7 | At most 10% of the offered photos are no stage | 3% |
| 8 | At least 80% of the good stages are offered | 96% |

The numbers on dev are from two preliminary heads, which were trained on 5,000 photos of COCO. The first five are for only 36 photos, of which 15 to 17 were offered with a band, so a single photo changes the second and the third number by 6 points. The last three are from a cross-validation on the 550 judged photos that were drawn at random, and measure the score against the author's own judgment. Other labelers will agree less with it.

One agent labels all 120 test photos, and decides about the criteria. A second agent labels 30 of them independently, 15 from each source, which were drawn at random before. This shows how far two careful labelings are apart. (Because of the limit for tokens, it only labeled the first 24.)

We also report these numbers, which have no criterion: how much better the map is than the rows in which the photo's own birds swim or stand, how often the score is low if the map is wrong, how far the end of the sky is off, and how much the horizon changes the size of a bird.

With about 35 offered photos, one or two criteria can be missed by bad luck. So for each criterion we report the 95% interval, and whether it is clearly met (the whole interval is on the right side of the limit), met within the uncertainty, missed within the uncertainty, or clearly missed. What the result means was also written down before the comparison:

- **Use the map** if at most 10% of the birds are in a wrong place, and at most one other criterion is missed, and that one only within the uncertainty.
- **Use it only as a suggestion that people confirm** if at most 10% of the birds are in a wrong place, but more than that is missed. Then the bands are shown, and people can drag their edges.
- **Don't use it** if more than 10% of the birds are in a wrong place. Then own photos as stages stay manual.

There is no second try on these photos.

`detector_model/stages/criteria.py` computes the numbers, checks the criteria and applies this rule.
