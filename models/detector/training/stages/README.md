# Stages from people's own photos

In a scene, birds from several photos move in front of a background. If the background is somebody's own photo, beaker has to know where its water, its ground and its sky are, so that ducks swim on the lake and not on the lawn. It also has to know which photos can be a background at all.

As with the [joints](../joints/README.md), we read this from the detector's feature maps, instead of running another model. The detector stays as it is, so none of its results change. There are two small additions:

- **The map** tells for each of 40 x 40 cells of the photo whether it shows sky, water, ground on which birds can stand, or something else.
- **The score** tells how likely it is that the photo is a good stage.

A scene doesn't use the map itself, but what follows from it: the end of the sky, and a band of rows for the water and one for the ground, in which at least 95% of the width is that surface. A rough horizon gives the size of far and near birds. People will be able to correct all of this.

**Where the head is unsure, there is no band.** Cells only count as water or ground if the head is at least 80% certain. So beaker sometimes finds no room for swimmers or walkers in a photo that has some, and then people can add a band themselves.

On the test photos, 5% of the birds would be in a wrong place, such as a duck on the sand, and four of the 34 photos that beaker would offer with a band have more than one such bird in ten. With so few photos, we can't exclude that it is more than 10% of the birds. The score doesn't warn about these four photos. The head needs 1.2% of the multiplications of one run of the detector, and 318 kB.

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

[COCO-Stuff](https://github.com/nightrome/cocostuff) has the annotations of 164,000 photos of [COCO](https://cocodataset.org) with 172 classes. Its README gives the license of the annotations as CC BY 4.0. The photos belong to their photographers, and their use must follow the terms of Flickr. We only train on them, as the detector does, and publish none of them. `models/detector/training/stages/surfaces.py` has the list of the classes that we count as sky, water and ground. The cells behind birds are unknown, and so are floors, because they are ground for a bird but not a stage.

COCO-Stuff has one class for grass, whether it is a lawn or a stand of reeds. A walker in the reeds looks wrong, so we added photos of 14 kinds of reeds and high grass from iNaturalist. What a first head takes for ground in them counts as something else, with a quarter of the weight. 600 of these photos are for training, and 213 show how much high grass is still taken for ground.

No photographer of the test is in any other group of the table, or in a list of photographers of our other training and test photos, as far as we know the names. Among the other groups, a few people appear twice: 23 in the photos of high grass and in those for the score, and up to 6 of the 21 dev stages are by people with a photo in one of these two. We don't know the names of the photographers of COCO, but left out everybody of whom we found a photo in COCO. On iNaturalist, the test only has accounts that are newer than iNaturalist 2017, from which the detector learned. The test photos were drawn at random from photos with the name of a bird, and the detector had to find a bird in them. Nobody looked at them before the criteria below were written down, and nobody compared their labels with a head before the head was chosen. `models/detector/training/results/stages-test.csv` lists them.

[LABELS.md](LABELS.md) has the instructions for the outlines. On the 36 dev photos, the agent and the author agree for 28 of the 30 photos that the author judged as good or as no stage. But the agent called all 6 photos good in which the author sees little room. After that, we made the definition of "limited" more precise. The dev photos weren't labeled again.

## Head

`models/detector/training/stages/head.py` gets the detector's feature maps of the whole photo. One map comes from the backbone, and three from the encoder. A linear layer reduces their 832 channels to 192 principal components of the COCO photos, on a grid of 40 x 40 cells, or 20 x 20 for the last map. Five residual blocks with 64 channels and depthwise convolutions with dilations of 1, 2, 4, 8 and 1 follow. Each block also gets the means of each row and of the whole photo, because a lake is often as wide as the photo. The head returns four numbers for each cell, whose softmax is the probability of sky, water, ground and something else.

The score is a linear model on the means of the 192 components over the whole photo. It was fitted separately from the head.

Together, they have 147,000 weights including the principal components, which are 608 kB with 32 bits and 318 kB with 16 bits. On 457 photos of dev, 23 of the 731,200 cells have another kind with 16 bits, the score changes by less than 0.001, and one photo has another band. So 16 bits are enough. The head needs 0.15 billion multiplications for a photo, and one run of the detector needs 12.6 billion. On one core of a server, the head takes 9 ms and the detector 450 ms.

`models/detector/training/stages/bands.py` computes the bands and the horizon from the map. A band has at least 6% of the height. If a part of the width has clearly larger bands than the whole, such as 80% of it without the tree on the left, the bands are for this part. The birds that are already in the photo don't interrupt a band, and added birds keep out of their way.

**Ground toward the camera.** Since January 2027, a band of ground continues toward the camera as long as at least 95% of each row is ground with a certainty of at least 50%. Without this, a meadow that gets rougher toward a pond was only a strip in the distance. We chose the rule on COCO val2017 and the 36 random photos of dev. It changes the ground in 182 of the 1,616 photos of val2017, and birds on the ground there are in a wrong place in 4.8% instead of 3.2% of the cases. In all photos with a band, it is 2.2% instead of 2.0%. Letting the band grow away from the camera as well would make that 3.4%, and the same rule for water 8.8% instead of 6.4% on dev. Afterwards, we looked at the 120 test photos once, without the score: with the rule, 5.0% instead of 4.5% of the birds are in a wrong place, and in 4 photos it is more than one bird in ten, as before. The results of the test below are for the rule without this change.

The horizon is only a guess: a little above the far edge of the surface, or between this edge and the end of the sky. It is often above the photo, because many photos of birds look down on them or are taken with a long lens. A bird whose feet are at the height `y` is drawn `(y - horizon) / (1 - horizon)` times as large as at the bottom of the photo.

## Training

Since the detector is frozen, we computed its feature maps only once, for two views of each training photo: the whole photo, half of them mirrored, and a random part of it with a random size and angle. The training took 28 minutes on three cores of a server without a GPU. Computing the feature maps takes about 3 hours on one core.

The loss is the cross-entropy with the fractions of the four kinds in each cell. We trained for 12 epochs with AdamW, a learning rate of 0.003 with cosine decay, dropout of 0.1 and batches of 32 views, and used an exponential moving average of the weights.

![Losses by epoch, accuracy by the number of training photos, and birds in a wrong place by how certain the head has to be](stages-training.svg)

The first plot shows two seeds. The loss on val2017 hardly improves in the last four epochs. The second seed gets 91.5% instead of 91.6% of the cells of val2017 right, and with both, 2.0% of the birds are in a wrong place.

The second plot is for heads without the photos of high grass, which were trained for 10 or 12 epochs. So with fewer photos, they also trained for fewer steps. More photos still help, but not much: with 12,000 instead of 5,000 photos, 0.5 points more of the cells are right, and 1.8% instead of 2.0% of the birds are in a wrong place.

The third plot shows how certain the head has to be before a cell counts as water or ground. Without this rule, 6% of the birds on val2017 are in a wrong place. At 80%, it is 2%, but the photos with a band fall from 81% to 71%. We chose 80% with two earlier heads, which were trained on 5,000 photos.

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

One agent labels all 120 test photos, and decides about the criteria. A second agent labels 30 of them independently, 15 from each source, which were drawn at random before. This shows how far two careful labelings are apart. (Because of a limit for the cost of the labels, it only labeled the first 24.)

We also report these numbers, which have no criterion: how much better the map is than the rows in which the photo's own birds swim or stand, how often the score is low if the map is wrong, how far the end of the sky is off, and how much the horizon changes the size of a bird.

With about 35 offered photos, one or two criteria can be missed by bad luck. So for each criterion we report the 95% interval, and whether it is clearly met (the whole interval is on the right side of the limit), met within the uncertainty, missed within the uncertainty, or clearly missed. What the result means was also written down before the comparison:

- **Use the map** if at most 10% of the birds are in a wrong place, and at most one other criterion is missed, and that one only within the uncertainty.
- **Use it only as a suggestion that people confirm** if at most 10% of the birds are in a wrong place, but more than that is missed. Then the bands are shown, and people can drag their edges.
- **Don't use it** if more than 10% of the birds are in a wrong place. Then own photos as stages stay manual.

There is no second try on these photos.

`models/detector/training/stages/criteria.py` computes the numbers, checks the criteria and applies this rule.

## Results of the test

The head meets all eight criteria, four of them clearly and four within the uncertainty. According to the rule above, beaker may **use the map**. Of the 120 test photos, 89 have no large bird. beaker would offer 49 of them as a stage, 34 with a band of water or ground.

| | Criterion | Limit | Dev | Test | 95% interval | |
|---|---|---|---|---|---|---|
| 1 | Birds in a wrong place | at most 10% | 6.4% | 5.3% | 0.5 to 12.5 | met within the uncertainty |
| 2 | Photos with more than 10% of the birds in a wrong place | at most 25% | 21% | 11.8% (4 of 34) | 2.5 to 23.5 | clearly met |
| 3 | Photos with more than half in a wrong place | at most 10% | 7% | 2.9% (1 of 34) | 0 to 9.7 | clearly met |
| 4 | Good stages that are offered with a band | at least 70% | 74% | 75% (33 of 44) | 61 to 87 | met within the uncertainty |
| 5 | Better than the lower half of the photo | at least 20 points | 30 | 27 points | 15 to 40 | met within the uncertainty |
| 6 | Pairs of a good stage and none in the right order | at least 90% | | 98.9% | 96.7 to 100 | clearly met |
| 7 | Offered photos that are no stage | at most 10% | | 0 of 49 | 0 to 7 | clearly met |
| 8 | Good stages that are offered | at least 80% | | 87% (47 of 54) | 78 to 96 | met within the uncertainty |

The column for dev is for the same head and the 36 dev photos. There are no numbers for the score, because it was fitted on these photos. The interval of the seventh criterion is an exact one, because drawing from 49 photos without an error always gives 0.

So the result is good enough to use the map, but with 34 photos we can't exclude that over 10% of the birds are in a wrong place.

We also looked at numbers without a criterion:

- **The score doesn't warn about a wrong map.** All four photos with more than 10% of the birds in a wrong place are good stages for the labeler, and have a score of at least 0.91. Only the certainty of the head can warn.
- **The certainty helped less than on COCO.** Without the rule of 80%, beaker would offer 41 instead of 34 photos with a band, and 7.7% instead of 5.3% of the birds would be in a wrong place. Of the eight photos with more than 10%, the rule takes the band away from two, corrects two and leaves four as they are. It also costs five photos whose band would have been right.
- Compared to the rows in which the photo's own birds swim or stand, 17 points fewer birds are in a wrong place (6 to 28).
- The end of the sky is within 5% of the height of the photo for 94% of the good stages. With the horizon by hand, the size of a bird at 70% of the height would change by less than 25% in 93% of the photos.

**The second labeling.** On the 24 photos that two agents labeled, both agree which ones are good stages, and 92% of the area has the same kind of surface (86 to 97). If one of them is judged by the other, 2% and 4% of the birds are in a wrong place (0.4 to 3 and 0.1 to 11). These 24 photos happen to include all four photos with a wrong band, and only 12 that are offered with one, so 14% of the birds are in a wrong place according to either labeler (1 to 33). The two agree about the errors, so these are errors of the head and not of the labels. The photos for the second labeling were drawn before anyone had labeled any. That all four are among them is a coincidence with a chance of about 1%, and it shows how much the result depends on single photos.

### The worst and some typical photos

![Six test photos with bands, a horizon and some birds](stages-test.jpg)

*Photos, from left to right. First row: [As gaviotas](https://www.flickr.com/photos/ddacal/5601613616/) by diegodacal ([CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/)), [photo 554580612](https://www.inaturalist.org/photos/554580612) by Jake B ([CC0](https://creativecommons.org/publicdomain/zero/1.0/)), [photo 243338130](https://www.inaturalist.org/photos/243338130) by Aurélien Coste ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Second row: [photo 428894215](https://www.inaturalist.org/photos/428894215) by Madison Hart ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), [Wood Ducks](https://www.flickr.com/photos/juliejordanscott/5257423759/) by juliejordanscott ([CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)), [photo 400471891](https://www.inaturalist.org/photos/400471891) by Mr. Satterly ([CC0](https://creativecommons.org/publicdomain/zero/1.0/)). We made the photos smaller, and added the bands, the horizon and the birds. Because of the first photo, the picture as a whole is under [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/), and not under the license of beaker's code.*

Birds are placed at random in the bands of water (blue) and ground (orange). The white ones are in a right place according to the labels, and the red ones in a wrong place. The dashed line is the horizon, if it is in the photo. The first row has the three photos with the most birds in a wrong place, and the second row three that were drawn at random from the 30 photos with at most 10%:

1. A wet beach, which the head takes for shallow water. All birds are in a wrong place.
2. High grass behind a lawn (44%).
3. A strip of high grass in front of a meadow (17%).
4. Gravel and grass.
5. The head finds both the water and the bank.
6. A blurred field behind a wire. The band is right according to the labels, but the added birds would seem to float in front of the blur.

In the fourth photo with more than 10% of the birds in a wrong place, some walkers on a gravel bank stand on the rocks at its edge (11%).

### Good stages without a band

Of the 44 good stages with water or ground, 11 are not offered with a band. Six of them have a score above 0.5, but the head isn't certain enough: dark soil with leaves, paving stones, stone steps, a concrete terrace, rocks, and a meadow in front of a mountain. Five have a score below 0.5: soil with flowers, a street in front of a hall, a railing, the floor of a forest, and a garden with a person. Only the meadow is a landscape.

## Limitations

- **High grass** is still taken for a lawn sometimes, although it was rare in the photos of reeds that we kept out of the training (1%). This is the most common error in the test.
- **Wet sand** with a reflection looks like water.
- **Blurred backgrounds**, as in the last picture above, count as ground if one can tell what they are. The band is right, but a sharp bird in front of the blur seems to float, so this is a bad stage. Nothing warns about it yet. beaker could compare the detail in the rows of the band with that of the photo's own birds, or apply its [blur score](../../../../evaluation/sharpness/blur-score/README.md) to these rows. We tried neither.
- **Photos without birds** are only in the training of the map. The score learned from photos with birds, so we don't know how well it works for landscapes without any.
- All labels for the test and for dev are by agents and by the author, who are AI models. They may share errors that the second labeling doesn't show.
- The judgment of what a good stage is comes from the author alone, who looked at 590 small pictures. The labelers of the test agreed with the resulting score, but we didn't ask any people.

## Credits

The map learned from the [COCO-Stuff](https://github.com/nightrome/cocostuff) annotations by Holger Caesar, Jasper Uijlings and Vittorio Ferrari, and the [COCO](https://cocodataset.org) annotations of the COCO Consortium, which are both under CC BY 4.0. We merged their classes into four and reduced them to 40 x 40 cells.

The pages of all test photos are in `models/detector/training/results/stages-test.csv`, and the result for each of them is in `stages-test-rows.csv`.
