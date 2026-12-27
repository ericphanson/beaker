# Pose and habitat: results

Version 2.1.0 of the bird detector has two more outputs: the pose of each bird and the habitat of the photo. For example, for a photo of a gull flying low over the sea it returns `flight` (0.94) and `open_water` (0.99). Both are computed from features that the detector already had, so its boxes, scores, parts and directions stay bit-identical, and it takes only 0.5% longer.

On the test photos the detector gives a pose in 90% of cases and is right in 94% of those. For the habitat it is 91% and 88%. Both pass the bars that [PLAN.md](PLAN.md) set beforehand.

Limitations:

- **It is less reliable on photos that don't come from iNaturalist.** Of the poses shown for 109 photos from Flickr and Wikimedia Commons, 84% were right, which is below the 85% at which the plan asks for a warning. If the labeler's second choice also counts, it is 89%.
- **`built` is the weakest pose.** When a bird sits on a wire, fence, post or feeder and a pose is shown, only 77% are right. Most of the others are called `vegetation`.
- **Many flying birds in flocks are missed.** In photos with several birds, 66% of the flying birds are called flying, mostly because the detector doesn't find the smallest ones. Of the flying birds that it does find, 43 of 52 are called flying. None of the birds called flying in that set was doing something else.
- **Beaker doesn't use the new outputs yet.** Version 0.7 can't load this file because it expects exactly three outputs. The scores below come from running the ONNX file in Python, with preprocessing that imitates beaker's.

## Test results

Each test set was scored once ([OPENED.md](OPENED.md)). The test half has 1,525 randomly chosen photos by 1,305 photographers, none of whom has a photo in the development half or among the pseudo-labeled photos. An answer is "shown" if the detector finds a bird and the probability reaches the threshold. Intervals are 95%, from resampling photographers.

| | Bar | Result | Photos | Passed |
|---|---|---|---|---|
| Pose: shown | 85% | **90.1%** [88.5, 91.6] | 1,525 | yes |
| Pose: right if shown | 92% | **93.7%** [92.4, 95.0] | 1,374 | yes |
| `flight`: precision | 95% | **96.2%** [92.9, 98.8] | 158 | yes, but the interval includes lower values |
| `flight`: recall | 85% | **93.8%** [89.7, 97.4] | 162 | yes |
| Habitat: shown | 70% | **91.5%** [90.0, 92.9] | 1,525 | yes |
| Habitat: right if shown | 85% | **87.6%** [85.9, 89.3] | 1,395 | yes |
| Existing outputs bit-identical | 200 of 200 | **200 of 200** | 200 | yes |
| Run time | less than +2% | **+0.5%** [+0.1, +1.1] | 200 | yes |

A habitat counts as right if it is in the same group as the labeler's first or second choice.

### Compared with BioCLIP 2

The sibling project bioclip2-mobile has heads for the same labels on top of BioCLIP 2, which is about ten times as large as the detector. These are the results on the same 1,525 photos. Here a photo in which the detector finds no bird (3%) counts as wrong.

| | Always the most common class | This detector | Heads on BioCLIP 2 | Difference in points |
|---|---|---|---|---|
| Pose: best answer right | 40.5% | 88.1% | 92.1% | -4.0 [-5.6, -2.4] |
| Habitat: best answer right | 25.8% | 82.9% | 90.1% | -7.2 [-9.3, -5.1] |

If the BioCLIP 2 heads show an answer for as many photos as the detector does, 96.3% of their poses and 92.2% of their habitats are right. The habitat head on BioCLIP 2 was trained with a slightly different rule for perched birds with only sky behind them. According to bioclip2-mobile's own evaluation, this lowers its result on these labels by about one point, so the real difference is probably slightly larger.

### By class

| Pose | Photos | Shown | Right if shown |
|---|---|---|---|
| `flight` | 162 | 95.7% | 98.1% [95.6, 100] |
| `vegetation` | 618 | 91.3% | 95.9% [94.2, 97.5] |
| `ground` | 420 | 88.8% | 95.2% [92.9, 97.2] |
| `water` | 171 | 91.8% | 92.4% [88.0, 96.2] |
| `built` | 145 | 85.5% | 76.6% [68.7, 84.1] |

| Habitat | Photos | Shown | Right if shown |
|---|---|---|---|
| `open_water` | 183 | 97.8% | 95.0% [91.5, 97.9] |
| `sky` | 205 | 99.0% | 94.6% [91.3, 97.5] |
| `forest` | 394 | 90.9% | 93.0% [90.2, 95.6] |
| `built_up` | 185 | 93.0% | 86.6% [81.2, 91.4] |
| `shore` | 128 | 92.2% | 84.7% [78.0, 91.1] |
| `open_land` | 257 | 91.8% | 80.9% [75.8, 85.8] |
| `wetland` | 75 | 89.3% | 77.6% [67.2, 87.3] |
| `rock_snow` | 56 | 87.5% | 65.3% [51.2, 78.4] |

`hand` (9 photos), `captive` (13) and `no_scene` (29) are learned but never shown.

### By size of the bird, number of birds and kind of photo

Size is the length of the longer side of the box, relative to the photo.

| | Photos | Pose shown | Pose right if shown | Habitat right if shown |
|---|---|---|---|---|
| Bird above 40% | 642 | 88.3% | 94.0% [92.0, 95.9] | 86.9% [84.1, 89.5] |
| 20 to 40% | 484 | 93.0% | 94.7% [92.5, 96.7] | 87.3% [84.2, 90.2] |
| 10 to 20% | 274 | 92.0% | 92.5% [89.1, 95.6] | 88.4% [84.4, 92.2] |
| below 10% | 125 | 84.0% | 91.4% [85.6, 96.3] | 91.0% [85.5, 96.0] |
| One bird found | 1,210 | 93.0% | 94.4% [93.0, 95.7] | 87.4% [85.5, 89.4] |
| Several birds found | 269 | 92.6% | 90.8% [87.0, 94.2] | 88.3% [84.3, 92.0] |
| Photos chosen for rare habitats | 319 | 86.2% | 91.3% [87.9, 94.5] | 84.2% [79.8, 88.4] |
| Captive birds | 94 | 85.1% | 87.5% [79.7, 94.2] | 63.2% [50.9, 75.0] |

The last two rows are photos that are not part of the random sample.

The probabilities for poses are well calibrated above 0.7, but answers between 0.5 and 0.7 are right in only 55% of cases. The mean gap between probability and accuracy is 1.6 percentage points. Those for habitats are too low: the mean gap is 8.8 points, and answers with a probability of 0.65 are right in 80% of cases.

## Other photos

These three sets were scored once, after the test half. They have no bars, because 150 photos give wide intervals.

| | Shown | Right if shown | ... or the labeler's second choice |
|---|---|---|---|
| Several birds: pose of 315 birds in 150 photos of flocks | 81.0% | 91.0% [86.2, 95.0] | 93.7% |
| CC0 photos from iNaturalist: pose, 144 photos | 92.4% | 91.0% [85.2, 95.8] | 94.7% |
| CC0 photos: habitat, 150 photos | 88.7% | | 93.2% [89.0, 96.9] |
| VOC 2012 and Wikimedia Commons: pose, 109 photos | 91.7% | **84.0%** [76.5, 90.9] | 89.0% |
| VOC 2012 and Wikimedia Commons: habitat, 120 photos | 74.2% | | 88.8% [81.9, 94.8] |

| `flight` | Precision | Recall |
|---|---|---|
| Several birds | 43 of 43 | 43 of 65 |
| CC0 | 26 of 27 | 26 of 28 |
| VOC 2012 and Commons | 7 of 7 | 7 of 9 |

Of the 22 flying birds that were missed in the first set, the detector didn't find 13. Twelve of those are shorter than 10% of the photo.

## Errors

We looked at a random 60 of the 86 wrong poses that were shown in the test half.

- About half are clear mistakes. The most common one is a bird on a wire, fence or post in front of plants, which is called `vegetation`. The reverse also happens: a bird on a bare branch in front of a wall or a plain background is called `built`.
- Most of the others are borderline. Examples are waders on wet sand or in very shallow water, birds on stones in the water, and birds on a quay or on paving.
- In a few photos the detector is most confident about another bird than the one that was labeled.

On the photos from Flickr and Commons the mistakes are of the same kind, with more birds on walls, planks and posts. Five of the 16 match the labeler's second choice.

The heads also answer when the feet and the surface aren't visible, for example in a portrait of an eagle's head. In 8 of 17 such photos a pose was shown. They aren't part of the numbers above.

## How it works

- **Features.** The heads use the patch features after layers 9 and 12 of the detector's backbone (DINOv2-small, 36 × 36 patches). For the pose they are averaged over the bird's box and over an area below it, for the habitat over the whole photo.
- **Heads.** For the pose, one hidden layer with 32 units. For the habitat, logistic regression.
- **Cost.** The first layer of a head is applied before averaging, which gives the same result but leaves far fewer channels to average. The file grows by 240 kB to 31.6 MB.
- **Labels.** 2,046 iNaturalist photos labeled by a Claude model for bioclip2-mobile, along with their mirror images and random parts of them.
- **Pseudo-labels.** About 26,000 further iNaturalist photos, with a lower weight. Their poses come from a linear classifier on BioCLIP 2 features, trained on the same labels. Their habitats come from bioclip2-mobile's fine-tuned vision-language model (Qwen3-VL-4B).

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

- For the development and test photos, a second labeler agreed on 98% of the poses and, for the habitat, with either choice of the first in 91 to 93% of cases (measured by bioclip2-mobile).
- We labeled the three smaller sets from contact sheets before the heads had run on them.
- We labeled the CC0, VOC and Commons photos a second time in a different order, after the scores were known but without seeing any answer. The first choice of pose was the same in 98% of the 251 photos in which both named one, and 97% for VOC and Commons, so the lower score there isn't caused by inconsistent labels. The habitat matched either choice of the first pass in 94% of cases. The scores use the first pass.
- The birds in flocks were labeled only once.

## What to keep in mind about the development numbers

- The vision-language model that made the habitat pseudo-labels was trained on four fifths of the development labels, so the development accuracy for the habitat is somewhat too high. It never saw the test half.
- The weight of the pseudo-labels, the regularization used with them and the thresholds were chosen on the same out-of-fold predictions that the tables above show.

On the test half, the shown poses were right in 93.7% of cases, compared to 94.0% in development. For the habitat it was 87.6%, compared to 87.0%.

## Run time and identical outputs

`same.py` ran both files on the same 200 photos in ONNX Runtime 1.22 on a CPU (AMD Threadripper PRO 5995WX, a rented machine that other people used at the same time), three times per photo in alternating order. The outputs `boxes`, `logits` and `directions` had the same bytes for all photos. The median time went from 291.0 to 293.8 ms with four threads. With one thread, the difference was 0.3% on 60 photos.

We repeated the comparison of the outputs with 200 CC0 photos on another CPU (AMD EPYC Rome), and they were identical there too. That machine was too busy for a useful measurement of the run time.

The new file also contains the detection thresholds that beaker already uses (0.5, 0.42, 0.36 and 0.25), so it doesn't need the replacement in `beaker/src/detector.rs`.

## Reproducing this

The photos keep their photographers' licenses and aren't part of this repository. The labels belong to a private project. The file, the heads and the labels are in beaker's storage under `detector/v2.1.0`.

| Script | Purpose |
|---|---|
| `fetch.py`, `tables.py` | get the photos and labels, and split them |
| [`detector/features.py`](../../detector/features.py), [`pose_teacher.py`](../../detector/pose_teacher.py) | compute the features of the detector and of BioCLIP 2 |
| `develop.py` | compare features, heads and training data on the development half |
| [`detector/train_heads.py`](../../detector/train_heads.py), [`add_heads.py`](../../detector/add_heads.py) | train the chosen heads and add them to the ONNX file |
| `answers.py`, `score.py`, `compare.py` | run the finished file on photos and score it |
| `same.py` | compare the outputs and the run time of two files |
| `choose.py`, `sheets.py`, `agree.py` | choose the photos of the smaller sets, make contact sheets to label them, and compare the two passes of labels |
