# Pose and habitat: results

Version 2.1.0 of the bird detector has two more outputs: the pose of each bird and the habitat of the photo. For example, for a photo of a gull flying low over the sea it returns `flying` (0.94) and `open_water` (0.99). Both are computed from features that the detector already had, so its boxes, scores, parts and directions stay bit-identical, and it takes only 0.5% longer.

On the test photos, beaker reports a pose in 90% of cases, and 94% of those are right. For the habitat, it is 75% and 88%. Both pass the bars that [PLAN.md](PLAN.md) set beforehand, and `beaker detect` now reports them.

After the test, we renamed some classes, decided not to report the class `sky`, and corrected several statements in this report. [Changes after the test](#changes-after-the-test) lists them all.

**Beaker 0.8 has version 3 of the detector**, which learned the poses and habitats from version 2.1.0. Its results are in [PLAN-small.md](../PLAN-small.md#thresholds-for-poses-and-habitats). This page is about version 2.1.0.

Limitations:

- **It is less reliable on photos that don't come from iNaturalist.** Of the poses shown for 109 photos from Flickr and Wikimedia Commons, 84% were right, which is below the 85% at which the plan asks for a warning. For the everyday photos from Flickr alone (VOC 2012), it was 79%, or 37 of 47.
- **`on_structure` is the weakest pose.** When a bird sits on a wire, fence, post or feeder and a pose is shown, only 77% are right. Most of the others are called `in_vegetation`. If beaker reports `on_structure`, that is right in 86% of cases.
- **`town_or_garden` is the least reliable habitat.** It is right for 81% of the photos for which it is reported.
- **Birds that do something unusual for their species are harder.** For these, 88% of the poses shown are right, compared to 97% for birds in the usual place. This doesn't affect flying birds.
- **Many flying birds in flocks are missed.** In photos with several birds, 66% of the flying birds are called flying, mostly because the detector doesn't find the smallest ones. Of the flying birds that it does find, 43 of 52 are called flying. None of the birds called flying in that set was doing something else.
- **The test photos are small, and only the default settings were scored.** Their longer side has 500 pixels. The detector always scales photos to 576 × 576 pixels, so we don't expect a large difference, but the numbers don't cover `--small-birds` or a lower `--confidence`.

## Test results

The model was run once on each test set ([OPENED.md](OPENED.md)). The test half has 1,525 randomly chosen photos by 1,305 photographers, none of whom has a photo in the development half or among the pseudo-labeled photos. An answer is "shown" if the detector finds a bird and the probability reaches the threshold. Intervals are 95%, from resampling photographers.

| | Bar | Result | Photos | Passed |
|---|---|---|---|---|
| Pose: shown | 85% | **90.1%** [88.5, 91.6] | 1,525 | yes |
| Pose: right if shown | 92% | **93.7%** [92.4, 95.0] | 1,374 | yes |
| `flying`: precision | 95% | **96.2%** [92.9, 98.8] | 158 | yes, but the interval includes lower values |
| `flying`: recall | 85% | **93.8%** [89.7, 97.4] | 162 | yes |
| Habitat, as planned: shown | 70% | **91.5%** [90.0, 92.9] | 1,525 | yes |
| Habitat, as planned: right if shown | 85% | **87.6%** [85.9, 89.3] | 1,395 | yes |
| Habitat, as released (without `sky`): shown | 70% | **74.6%** [72.3, 76.8] | 1,525 | yes, but see below |
| Habitat, as released: right if shown | 85% | **87.9%** [86.0, 89.7] | 1,137 | yes, but see below |
| Existing outputs bit-identical | 200 of 200 | **200 of 200** | 200 | yes |
| Run time | less than +2% | **+0.5%** [+0.1, +1.1] | 200 | yes |

A habitat counts as right if it is in the same group as the labeler's first or second choice. The labeler gave a second choice from another group for 26% of the photos. If only the first choice counts, 79.8% [77.7, 81.9] of the habitats are right as planned, and 79.5% [77.1, 81.9] as released.

The two rows "as released" are for the rule that beaker uses. We changed it after the test for reasons that have nothing to do with the accuracy, and chose its threshold on the development photos, but we had already seen the other results. They are therefore not an independent confirmation.

### Compared with BioCLIP 2

The private project that made the labels has heads for them on top of BioCLIP 2, which is about ten times as large as the detector. These are the results on the same 1,525 photos. Here a photo in which the detector finds no bird (3%) counts as wrong. "Always the most common class" is scored in the same way as the heads: for the habitat, the second choice also counts.

| | Always the most common class | This detector | Heads on BioCLIP 2 | Difference in points |
|---|---|---|---|---|
| Pose: best answer right | 40.5% | 88.1% | 92.1% | -4.0 [-5.6, -2.4] |
| Habitat: best answer right | 30.2% | 82.9% | 90.1% | -7.2 [-9.3, -5.1] |

If the BioCLIP 2 heads show an answer for as many photos as beaker does, 96.3% of their poses and 94.1% of their habitats are right. The habitat head on BioCLIP 2 was trained with a slightly different rule for perched birds with only sky behind them. According to the evaluation in that project, this lowers its result on these labels by about one point, so the real difference is probably slightly larger.

### By class

"Named correctly" is the percentage of the photos with this label that got the right answer, among those with an answer. "Right if reported" is the percentage of the photos with this answer for which it is right, which is what matters if you filter by the class.

| Pose | Photos | Shown | Named correctly, if shown | Right if reported |
|---|---|---|---|---|
| `flying` | 162 | 95.7% | 98.1% [95.6, 100] | 96.2% [92.9, 98.8] |
| `in_vegetation` | 618 | 91.3% | 95.9% [94.2, 97.5] | 95.1% [93.2, 96.8] |
| `on_ground` | 420 | 88.8% | 95.2% [92.9, 97.2] | 93.2% [90.5, 95.5] |
| `in_water` | 171 | 91.8% | 92.4% [88.0, 96.2] | 92.9% [88.8, 96.7] |
| `on_structure` | 145 | 85.5% | 76.6% [68.7, 84.1] | 86.4% [79.4, 92.5] |

| Habitat | Photos | Shown | Named correctly, if shown | Right if reported |
|---|---|---|---|---|
| `open_water` | 183 | 97.3% | 95.5% [92.2, 98.3] | 91.0% [86.7, 94.7] |
| `forest` | 394 | 86.0% | 95.0% [92.5, 97.2] | 88.2% [84.9, 91.3] |
| `town_or_garden` | 185 | 87.0% | 88.2% [83.0, 92.9] | 81.3% [75.2, 87.1] |
| `shore` | 128 | 88.3% | 85.8% [79.0, 92.1] | 88.9% [82.5, 94.5] |
| `open_land` | 257 | 84.0% | 83.8% [78.6, 88.6] | 89.5% [85.0, 93.6] |
| `wetland` | 75 | 85.3% | 78.1% [67.6, 87.9] | 87.5% [76.9, 96.2] |
| `rock_or_snow` | 56 | 80.4% | 68.9% [55.0, 82.0] | 86.8% [75.0, 97.0] |

`in_hand` (9 photos), `sky` (205), `captive` (13) and `no_scene` (29) are learned but never shown. A habitat is shown for 12 of the photos labeled `sky`, and 3 of those match the second choice.

### By size of the bird, number of birds and kind of photo

Size is the length of the longer side of the box, relative to the photo.

| | Photos | Pose shown | Pose right if shown | Habitat right if shown |
|---|---|---|---|---|
| Bird above 40% | 642 | 88.3% | 94.0% [92.0, 95.9] | 88.1% [85.1, 90.9] |
| 20 to 40% | 484 | 93.0% | 94.7% [92.5, 96.7] | 86.5% [83.1, 89.8] |
| 10 to 20% | 274 | 92.0% | 92.5% [89.1, 95.6] | 89.3% [84.9, 93.4] |
| below 10% | 125 | 84.0% | 91.4% [85.6, 96.3] | 89.2% [82.7, 95.2] |
| One bird found | 1,210 | 93.0% | 94.4% [93.0, 95.7] | 87.8% [85.7, 89.9] |
| Several birds found | 269 | 92.6% | 90.8% [87.0, 94.2] | 88.2% [83.7, 92.4] |
| Photos chosen for rare habitats | 319 | 86.2% | 91.3% [87.9, 94.5] | 85.4% [80.7, 89.8] |
| Captive birds | 94 | 85.1% | 87.5% [79.7, 94.2] | 64.7% [51.9, 76.9] |

The last two rows are photos that are not part of the random sample.

### Usual and unusual poses

We compared the labels with the typical lifestyle of each species in AVONET, a table of bird traits, which is known for 1,331 of the 1,525 photos.

| | Photos | Shown | Right if shown |
|---|---|---|---|
| The pose is the usual one for the species | 808 | 92.5% | 97.1% [95.8, 98.2] |
| Another pose | 523 | 86.6% | 88.3% [85.2, 91.2] |
| ... flying | 79 | 96.2% | 97.4% [93.1, 100] |
| ... not flying | 444 | 84.9% | 86.5% [82.9, 89.8] |

Of the 53 wrong answers for unusual poses, 33 are the usual pose of the species. The model partly recognizes the kind of bird instead of what it is standing on.

### By confidence

| Confidence | Poses shown | Right | Habitats shown | Right |
|---|---|---|---|---|
| above 0.9 | 1,076 | 98.5% [97.7, 99.2] | 378 | 99.7% [99.2, 100] |
| 0.7 to 0.9 | 221 | 82.4% [77.1, 87.3] | 382 | 90.8% [87.9, 93.6] |
| 0.5 to 0.7 | 77 | 59.7% [49.2, 70.3] | 315 | 75.2% [70.4, 79.9] |
| below 0.5 | 0 | | 62 | 61.3% [48.9, 73.7] |

Poses with a confidence below 0.7 are therefore only right in 6 of 10 cases. Beaker still shows them, because the plan set the threshold for the average of all poses, but the JSON output includes the confidence so that you can leave them out.

The probabilities for poses are well calibrated above 0.7. The mean gap between probability and accuracy is 1.6 percentage points. Those for habitats are too low: the mean gap is 8.8 points.

## Other photos

These three sets were scored once, after the test half. They have no bars, because 150 photos give wide intervals.

| | Shown | Right if shown | ... or the labeler's second choice |
|---|---|---|---|
| Several birds: pose of 315 birds in 150 photos of flocks | 81.0% | 91.0% [86.2, 95.0] | 93.7% |
| CC0 photos from iNaturalist: pose, 144 photos | 92.4% | 91.0% [85.2, 95.8] | 94.7% |
| ... without photographers of the development half, 112 photos | 92.9% | 93.3% [88.3, 97.6] | 96.2% |
| VOC 2012 and Wikimedia Commons: pose, 109 photos | 91.7% | **84.0%** [76.5, 90.9] | 89.0% |
| ... VOC 2012 (Flickr), 53 photos | 88.7% | **78.7%** [66.7, 89.6] | 87.2% |
| ... Wikimedia Commons, 56 photos | 94.6% | 88.7% [79.2, 96.3] | 90.6% |

The habitat was scored as planned, with `sky`, and again with the rule that beaker uses. The second choice counts as right.

| Habitat | Shown, as planned | Right if shown | Shown, as released | Right if shown |
|---|---|---|---|---|
| CC0 photos, 150 photos | 88.7% | 93.2% [89.0, 96.9] | 66.7% | 93.0% [87.5, 97.5] |
| ... without photographers of the development half, 118 photos | 86.4% | 92.2% | 66.1% | 91.0% [84.3, 96.7] |
| VOC 2012 and Wikimedia Commons, 120 photos | 74.2% | 88.8% [81.9, 94.8] | 58.3% | 90.0% [82.6, 96.8] |

Of the 150 CC0 photos, 32 are by 11 photographers who also took photos in the development half. We didn't check this when we chose the photos. It doesn't seem to have made the task easier, since the results without them are about the same.

| `flying` | Precision | Recall |
|---|---|---|
| Several birds | 43 of 43 | 43 of 65 |
| CC0 | 26 of 27 | 26 of 28 |
| VOC 2012 and Commons | 7 of 7 | 7 of 9 |

Of the 22 flying birds that were missed in the first set, the detector didn't find 13. Twelve of those are shorter than 10% of the photo.

## Errors

We looked at a random 60 of the 86 wrong poses that were shown in the test half.

- About half are clear mistakes. The most common one is a bird on a wire, fence or post in front of plants, which is called `in_vegetation`. The reverse also happens: a bird on a bare branch in front of a wall or a plain background is called `on_structure`.
- Most of the others are borderline. Examples are waders on wet sand or in very shallow water, birds on stones in the water, and birds on a quay or on paving.
- In a few photos the detector is most confident about another bird than the one that was labeled.

On the photos from Flickr and Commons the mistakes are of the same kind, with more birds on walls, planks and posts. Five of the 16 match the labeler's second choice.

The heads also answer when the feet and the surface aren't visible, for example in a portrait of an eagle's head. In 8 of 17 such photos a pose was shown. They aren't part of the numbers above.

## How it works

- **Features.** The heads use the patch features after layers 9 and 12 of the detector's backbone (DINOv2-small, 36 × 36 patches). For the pose they are averaged over the bird's box and over an area below it, for the habitat over the whole photo.
- **Heads.** For the pose, one hidden layer with 32 units. For the habitat, logistic regression.
- **Cost.** The first layer of a head is applied before averaging, which gives the same result but leaves far fewer channels to average. The file grows by 240 kB to 31.6 MB.
- **Labels.** 2,046 iNaturalist photos labeled by a Claude model for a private project, along with their mirror images and random parts of them.
- **Pseudo-labels.** About 26,000 further iNaturalist photos, with a lower weight. Their poses come from a linear classifier on BioCLIP 2 features, trained on the same labels. Their habitats come from a vision-language model (Qwen3-VL-4B) that was fine-tuned in the same private project.

The detector itself wasn't trained any further.

### What made a difference

This is the accuracy of the best answer on the 1,475 development photos, in five-fold cross-validation by photographer. The heads are linear and trained without pseudo-labels unless the table says otherwise. The standard error is about 1 point, so differences below that mean little.

| Pose | Right |
|---|---|
| Query embeddings of the decoder | 68.9% |
| Box, projector features | 74.3% |
| Box, backbone layer 12 | 80.7% |
| Box, backbone layers 9 and 12 | 83.6% |
| Box and the area below, layers 9 and 12 | 86.0% |
| ... with pseudo-labels and a hidden layer of 32 (**chosen**) | **87.5%** |
| Best of all: layers 6, 9 and 12, four regions, hidden layer of 64 | 87.9% |
| For comparison: the linear classifier on BioCLIP 2 that made the pseudo-labels | 88.5% |

| Habitat | Right |
|---|---|
| Outside the birds, projector features | 73.8% |
| Outside the birds, backbone layers 9 and 12 | 78.1% |
| Whole photo, layers 9 and 12 | 77.8% |
| ... with pseudo-labels (**chosen**) | **81.4%** |
| Best of all: layers 6, 9 and 12 | 81.8% |

The decoder's queries are what the boxes are predicted from, but they contain little information about the pose. The backbone's features work much better, and layer 9 adds to layer 12.

More labels would still help. Without pseudo-labels and with all four regions, the pose was right in 79.5%, 83.2%, 84.7% and 85.8% of cases with an eighth, a quarter, half and all of the labels. For the habitat it was 72.5%, 74.8%, 76.7% and 77.8%.

## The labels

All labels come from Claude models, so "right" means agreement with a Claude model that saw the photo and a written guide.

- The photos of the test half were labeled only once, so we don't know how consistent their labels are. A second labeler saw 100 random photos of the development half, and agreed with the first one on 98 poses. For 96 photos, the second habitat matched one of the first labeler's choices. On another small set of photos, it was 91 to 93%.
- We labeled the three smaller sets from contact sheets before the heads had run on them.
- We labeled the CC0, VOC and Commons photos a second time in a different order, after the scores were known but without seeing any answer. The first choice of pose was the same in 98% of the 251 photos in which both named one, and 97% for VOC and Commons, so the lower score there isn't caused by inconsistent labels. The habitat matched either choice of the first pass in 94% of cases. The scores use the first pass.
- The birds in flocks were labeled only once.

## What to keep in mind about the development numbers

- The vision-language model that made the habitat pseudo-labels was trained on four fifths of the development labels, so the development accuracy for the habitat is somewhat too high. It never saw the test half.
- The weight of the pseudo-labels, the regularization used with them and the thresholds were chosen on the same out-of-fold predictions that the tables above show.

On the test half, the shown poses were right in 93.7% of cases, compared to 94.0% in development. For the habitat it was 87.6%, compared to 87.0%. With the rule that beaker uses, it was 87.9%, also compared to 87.0%.

## The program

The scores above come from a Python script that imitates beaker's preprocessing. To check the program itself, we ran `beaker detect --json` on all 2,082 photos of the test half (`program.py`). The pose of the main bird is the same for 2,074 photos, and the habitat for 2,073. In the other photos, the confidence of the pose, the habitat or the bird is close to its threshold. The images are decoded and scaled slightly differently, so the confidences usually differ by less than 0.01.

| `beaker detect`, 1,525 photos | Shown | Right if shown |
|---|---|---|
| Pose | 90.2% [88.7, 91.7] | 93.6% [92.3, 94.9] |
| Habitat | 74.4% [72.2, 76.7] | 88.0% [86.2, 89.9] |

We also ran it on the 150 CC0 photos, which are up to 2048 pixels large, with other options. With `--close-ups`, the main bird has the same pose in 149 photos. With `--small-birds --close-ups`, it is the same in 144 photos, and in the others, one of the two runs reports no pose. With `--small-birds`, beaker finds 425 birds instead of 322. We didn't check the poses of the additional birds.

## Changes after the test

We made these changes on 27 December 2026, after the test sets had been scored and another Claude model had reviewed this report. The network and its weights are still the same, and nothing was trained or chosen again except for the threshold.

- **`sky` is no longer reported as a habitat.** A photo in which nothing but the sky is visible around the bird doesn't show a habitat, and the class says little that the pose `flying` doesn't. If `sky` is the most likely class, beaker now reports no habitat. We then applied the rule from the plan to the development photos again. The lowest threshold at which 87% of the habitats are right went up from 0.412 to 0.464, since `sky` was one of the easiest classes.
- **Better names.** The old names of the poses were `flight`, `water`, `ground`, `vegetation`, `built` and `hand`. The habitat `built_up` includes gardens, parks and feeders and is now called `town_or_garden`, and `rock_snow` is now `rock_or_snow`. The files with the labels still use the old names.
- **Agreement of the labelers.** This report said that a second labeler had checked the development and test photos. In fact, no photo of the test half was labeled twice.
- **Photographers of the CC0 photos.** The report didn't mention that some of them are also in the development half.
- **The baseline for the habitat** only counted the first choice (25.8%), but the heads were scored with both.
- **VOC 2012 and Wikimedia Commons** were only reported together, which hid the lower result for VOC 2012.
- **More detail** on the precision of each class, on low confidences, on unusual poses and on the size of the test photos.

## Run time and identical outputs

`same.py` ran both files on the same 200 photos in ONNX Runtime 1.22 on a CPU (AMD Threadripper PRO 5995WX, a rented machine that other people used at the same time), three times per photo in alternating order. The outputs `boxes`, `logits` and `directions` had the same bytes for all photos. The median time went from 291.0 to 293.8 ms with four threads. With one thread, the difference was 0.3% on 60 photos.

We repeated the comparison of the outputs with 200 CC0 photos on another CPU (AMD EPYC Rome), and they were identical there too. That machine was too busy for a useful measurement of the run time.

The new file also contains the detection thresholds that beaker already used (0.5, 0.42, 0.36 and 0.25), so beaker no longer has to replace the ones from the file.

## Reproducing this

The photos keep their photographers' licenses and aren't part of this repository. The labels of the development and test photos belong to a private project. The ONNX file, the heads and the labels are in beaker's private storage under `detector/v2.1.0`.

| Script | Purpose |
|---|---|
| `fetch.py`, `tables.py` | get the photos and labels, and split them |
| [`archive/detector_v2/features.py`](../../../../archive/detector_v2/features.py), [`pose_teacher.py`](../../../../archive/detector_v2/pose_teacher.py) | compute the features of the detector and of BioCLIP 2 |
| `develop.py` | compare features, heads and training data on the development half |
| [`archive/detector_v2/train_heads.py`](../../../../archive/detector_v2/train_heads.py), [`add_heads.py`](../../../../archive/detector_v2/add_heads.py) | train the chosen heads and add them to the ONNX file |
| `answers.py`, `score.py`, `compare.py` | run the finished file on photos and score it |
| `same.py` | compare the outputs and the run time of two files |
| `program.py` | check that `beaker detect --json` reports the answers that were scored |
| `choose.py`, `sheets.py`, `agree.py` | choose the photos of the smaller sets, make contact sheets to label them, and compare the two passes of labels |
