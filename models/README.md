# Models

This page explains how beaker's models were made, how well their training went, and how far you can trust their results. We trained all of them for beaker. The README of each model has the details, and [Training](training.md) explains the decisions behind them: why we chose a network, the photos and the length of the training, what we expected, and what went wrong.

| In this directory | Contents |
|---|---|
| [`detector/`](detector/README.md), [`species/`](species/README.md), [`cutout/`](cutout/README.md), [`quality/`](quality/README.md) | One directory for each model. `training/` has its code, logs, training curves and decisions, and `evaluation/` has the plans, labels and results of its tests |
| [`smaller-files/`](smaller-files/README.md) | How we reduced the size of all files without another training, with the [measurements](smaller-files/evaluation/README.md), and the [plan](smaller-files/PLAN-smaller-models.md) for version 2 of the species and quality models |
| [`training.md`](training.md) | What the trainings have in common, what we expected, and what happened |

| | [Detector](detector/README.md) | [Poses and habitats](#poses-and-habitats) | [Species](species/README.md) | [Cutouts](cutout/README.md) | [Quality](quality/README.md) | [Joints](#joints) | [Water and ground](#water-and-ground) |
|---|---|---|---|---|---|---|---|
| **Purpose** | Find birds, heads, eyes and beaks, and which way the birds are facing | Predict what each bird is doing or sitting on, and the habitat | Identify the species | Remove the background | Score the technical quality of a photo | Find the bill, neck, tail, legs and wings | Find the sky, the water and the ground in a photo that is the background of a scene |
| **Architecture** | D-FINE-S | Two small outputs of the detector | 8 blocks of DINOv2 ViT-S/14 and a location network | HGNetV2 b0 with a small decoder | HGNetV2 b0 | A small addition to the detector | A small addition to the detector |
| **Parameters** | 10 million, including poses and habitats | | 20 million | 2.3 million | 1.8 million | 0.2 million | 0.15 million |
| **Multiplications** ([`operations.py`](../tools/operations.py)) | 12.6 billion per photo | Included | 6.9 billion per bird | 2.0 billion per bird | 0.3 billion per photo | 0.15 billion per bird, and another run of the detector | 0.15 billion per photo, and another run of the detector |
| **Input (pixels)** | Photo, 640×640 | Same as the detector | Bird, 280×280, and location and date if known | Bird, 768×768, and its bounding box | Photo, 224×224 | Photo, 640×640, and bounding boxes of the birds | Photo, 640×640 |
| **File size** | 13.0 MB | Part of the detector's file | 21.1 MB | 2.8 MB | 2.1 MB | 0.8 MB | 0.3 MB |
| **Download for browsers** ([why it is smaller](smaller-files/README.md)) | 6.3 MB | | 10.3 MB | 1.4 MB | 1.1 MB | 0.8 MB | 0.3 MB |
| **Training data** | 410,000 photos, most of them labeled by larger models | The same photos, with the answers of the previous version | 1,439,000 photos with the answers of a larger model, and 29 million observations for the location | 30,000 birds | 121,000 photos, scored by a larger model | 900 birds labeled by a Claude model, and 1,000 by a larger model that learned from those | 12,000 photos in which people have labeled each pixel, 800 photos of high grass, and 590 photos judged by a Claude model |
| **Result on test photos** | Finds 90% of the birds, and 96% of those that span at least a tenth of the photo | 93% of the reported poses (92 to 95%) and 85% of the habitats (83 to 87%) are correct | 88.3% correct (87.7 to 88.8%), or 94.1% with location and date (93.7 to 94.5%) | 20.0% have a serious error (17.6 to 22.5%) | Same score as the larger model to within 0.6 points on average, but [not tested as a quality score for birds](#quality) | Finds 89% of the visible joints, and 94% of those are off by less than 10% of the bird's length | In 30 of the 34 photos in which it finds water or ground for birds, at most one bird in ten would be in a wrong place |
| **License** | Non-commercial | Non-commercial | Non-commercial | Non-commercial | Apache 2.0 | Non-commercial | Non-commercial |

The percentages in parentheses are 95% confidence intervals. "Non-commercial" means that you may only use the model for non-commercial research and education, because of the [licenses of the training photos](../README.md#license).

## Detector

All commands that work on birds start by detecting them, so their results depend on the detector. This is version 3. Its file has a third of the size of version 2, which beaker 0.7 used, and without a GPU it is almost three times as fast.

**Labels.** We started from the photos of version 2 and more photos of flocks, 125,600 in total, and added 285,000 others: photos without birds, everyday scenes, photos from camera traps, and photos of animals, statues and toys that resemble birds. Where people had drawn bounding boxes, we kept them. The other birds were labeled by version 2 together with D-FINE-X, a much larger model, because the average of both was better than each of them. Version 2 also labeled the heads, eyes, beaks, orientations, poses and habitats.

**Training.** The network is D-FINE-S, with weights from Objects365 and COCO at the start. A first training with 2.1 million samples wasn't enough: the detector missed 3 points more birds than version 2. The second one used 7.6 million samples and took about 12 hours on an RTX 5090. [How the small detector was trained, and why](detector/training/decisions-v3.md)

![Losses and recall of all trainings. In the first attempt, recall rises from 78% to 86% and stays below the 88.6% of version 2. In the second attempt, the losses fall slowly until 7.1 million samples, where all of them jump. The new end from 6.8 million samples continues the old curves. Recall on the second validation set exceeds that of version 2 after 2 million samples, recall in flocks does so from the start, and recall on the evaluation photos stays 1.2 points below.](detector/training/small-detector-training.svg)

The faint lines are the values in the log, and the strong lines are running medians. The losses jump after 7.1 million samples because the attention scores became too large for 16-bit numbers. We [repeated the end of the training](detector/training/decisions-v3.md#the-overflow) with 32-bit attention.

**Results.** We compared both versions once on test photos that we hadn't used while we developed version 3:

| | Version 2 | Version 3 | Difference (95% interval) |
|---|---|---|---|
| Birds found | 89.1% | 89.7% | +0.6 [−1.0, +2.5] |
| Birds found in photos of flocks | 82.5% | 85.2% | +2.7 [+1.5, +4.0] |
| Photos without birds in which it finds one, difficult photos | 23.5% | 17.2% | −6.3 [−11.1, −1.4] |
| The same, 2,000 photos of other animals | 1.65% | 1.45% | −0.20 [−0.80, +0.40] |
| False positives per 100 photos | 22.4 | 23.7 | +1.3 [−6.1, +10.5] |
| Eyes right | 92.4% | 94.5% | +2.1 [0.0, +4.2] |
| Beaks right | 90.0% | 86.5% | −3.5 [−6.0, −0.9] |
| Median error of the orientation, head and body | 2.9° and 2.3° | 2.8° and 2.8° | |
| Time per photo in WebAssembly, 2 threads | 1,022 ms | 358 ms | 2.9 times as fast |
| Time per photo with WebGPU, RTX 3090 | 28.9 ms | 30.2 ms | 4% slower |

Cutouts, collages and species are about as good as before.

**Failed criteria.** We had set 14 criteria before the training, and version 3 [failed five of them](detector/evaluation/PLAN-small.md): false positives, beaks, habitats, `beaker cull` and the speed with WebGPU. The differences are small, so beaker uses it anyway, because it is much faster on phones and on computers without a GPU.

**What didn't work.** Nine [short experiments](detector/training/README.md#what-limited-the-first-attempt) with other losses, other shares of the photos and a second network for uncertain birds improved the first attempt by less than a point.

**Weaknesses.**

- **Beaks:** it misses 14% of the visible beaks instead of 10%.
- **Mistakes with a high confidence:** in the validation and test photos with birds, 5% of the birds with a confidence of 0.7 or more are false positives, and 2% with version 2. So beaker marks fewer of its mistakes as doubtful.
- **Large birds right in front of a camera trap** are often blurred or cut off. It finds 56 of 77, and version 2 found 69. In photos from camera traps, it also finds fewer of the birds that span 5 to 10% of the photo: 133 instead of 149 of 172. Since it finds more of the smaller ones, the total is about the same.
- **Second boxes:** 2.2 of 100 large birds get another box, usually around a part of the bird, instead of 1.0.
- **Groups of other animals** can result in dozens of false positives. On a beach with seals, it reports 44 birds, and version 2 reported 16.
- **Small birds** are still often missed. Of those shorter than 5% of the photo's side, it finds 72% in photos of flocks and 49% in photos from camera traps. Version 2 found 59% and 42% on the same photos. We haven't measured version 3 on small birds in everyday scenes, of which version 2 found 36%.
- **Culling:** `beaker cull` agrees with the choices of photographers in 59.7% instead of 61.5% of the comparisons, which may be chance.

We haven't tested the detector on photos taken at night, with phones or with long lenses. [How version 2 was made](detector/training/decisions-v2.md)

## Poses and habitats

`beaker detect` also reports whether a bird is flying, in the water, on the ground, in vegetation or on a structure such as a wire or a roof, and which of seven habitats the photo shows. Both are outputs of the detector, so they need no other model.

**Labels.** All labels come from AI models. For version 2, a Claude model labeled 2,046 iNaturalist photos. Another 26,000 photos got their poses from a classifier based on BioCLIP 2, and their habitats from a vision-language model. Version 3 learned from the answers of version 2. The test photos were labeled by a Claude model as well, so "correct" means that beaker agrees with it.

**Results.** On 1,525 test photos, beaker reports a pose for 93% (version 2: 90%) and a habitat for 80% (74%). 93.4% of the poses are correct (93.6%), and 85.3% of the habitats (88.0%). So version 3 reports more habitats, but more of them are wrong. All 149 birds that it reported as flying really were.

In the actual test, version 3 still had the thresholds of version 2 and reported a habitat less often, for 70% of the photos. We then [chose new thresholds](detector/evaluation/PLAN-small.md#thresholds-for-poses-and-habitats) on other photos, and the numbers above are from a second look at the same test photos.

**What didn't work.** For version 2, we trained two small classifiers on features of the finished detector. The features from which it predicts the bounding boxes were not well suited for predicting the pose. In cross-validation, classifiers that used them got 69% of the poses right, compared with 86% for features from [an earlier stage of the network](detector/evaluation/pose/RESULTS.md#what-made-a-difference).

**Weaknesses.** We examined the mistakes only for version 2, from whose answers version 3 has learned. Birds on a wire, fence or post were often reported as "in vegetation", and open land as forest ([confusion matrices](../archive/detector_v2/README.md#pose-and-habitat)). If a bird did something unusual for its species, only 88% of the reported poses were correct. For photos from Flickr and Wikimedia Commons, it was 84%, and for poses with a confidence below 0.7, about 60%.

## Joints

`beaker detect --json --joints` prints where the joints of each bird are: the bill, the neck, the tail, the legs and the wings. In the GUI, "Bones" draws them on a photo. They come from a small addition to the detector with 181,000 weights, which reads what the detector has calculated inside. Its file has 0.8 MB and only works together with this version of the detector. The GUI downloads it together with the detector, and the command when you ask for the joints. The detector then runs again on the photo, once for every 8 birds, and once more for each bird that it only finds from near. In the command-line program and on the desktop, this happens on the CPU, whatever `--device` says.

On 159 test birds from iNaturalist, 94% of the joints that it finds are off by less than 10% of the bird's length, and the median is 1.8%. It doesn't find all of them: 73% of the visible feet and 42% of the visible ankles. Which of two legs or wings is the left one is a guess. The labels were made by a Claude model.

[How it was trained and tested](detector/training/joints/README.md)

## Water and ground

If one of your own photos is the background of a scene (`beaker animate --background PHOTO`), ducks should swim on its water and not on its lawn. So another small addition to the detector tells for each of 40 x 40 cells of the photo whether it shows sky, water, ground on which birds can stand, or something else. It has 147,000 weights and a file of 0.3 MB, and like the joints, it only works together with this version of the detector and is downloaded at the same times. From the cells, beaker reads where the sky ends, and a band of water and one of ground. Only cells of which the model is at least 80% sure count as water or ground.

On 120 test photos by people of whom we used nothing else, it would offer 49 as a background, 34 of them with a band for birds. If birds are put into these bands at random, 5% of them are in a wrong place (0.5 to 12.5%). This is not evenly distributed: in 30 of the 34 photos, it is at most one bird in ten, and in one, a wet beach that it takes for shallow water, it is all of them. It is careful rather than complete, and finds no band in a quarter of the photos that have room for birds. High grass is the most common mistake, because walkers would stand in the middle of it. The labels of the test were made by a Claude model.

[How it was trained and tested](detector/training/stages/README.md)

## Species

The species model distinguishes 7,306 species. If the location and date of the photo are known, a second network predicts how common each species is there at that time of year.

This is version 2 of the model. Its image network is smaller than that of version 1, which beaker 0.7 used, and learned to give the same answers. On a CPU, it needs less than half the time, and browsers download 10.3 MB instead of 26.6 MB.

**Labels.** The photos are from iNaturalist, whose users confirmed all identifications. We used 30 to 130 photos per species for version 1, and up to 300 for version 2. The photos for training, validation and testing were taken by different people.

**Training.** We trained the image network of version 1 for 90 minutes at 224 × 224 pixels, and then for 40 minutes at 336 × 336 pixels, on an RTX 4090. The network of version 2 starts with 8 of its 12 blocks. For each training photo, it learned to predict the probabilities of version 1, the label, and the last layer of features of version 1. This took 4 hours and 40 minutes on an RTX 5080. [How the small species model was trained, and why](species/training/decisions-v2.md)

![Accuracy and loss of version 2 during the training. On the validation photos, the small network gets 83.5% right after 0.8 million samples and 88.6% at the end. It passes the network of version 1, which has 88.4%, after 9 million samples. On the training photos, it rises to 91%, slightly more than version 1 with 90.7%. The loss for the label, the answers and the features of version 1 falls until the end.](species/training/species-small-training.svg)

The accuracy on the validation photos hardly rose at the end, so a longer training wouldn't have helped much. For version 1, [only a part of the logs was kept](species/training/README.md#training-curves).

**Results.** Version 2 identifies slightly more of the test photos correctly than version 1: 88.3% instead of 87.3% without location and date, and 94.1% instead of 93.6% with them. By default, beaker only reports a species if about 98% of such answers are correct. Otherwise, it reports the genus, the family, or no name at all. The dots in this plot are the settings for 90%, 95% and 98%. `--accuracy` offers the last two:

![Left: the more photos get a species name, the fewer of the names are correct. Without location, 98.5% of the names are correct if 66% of the photos get one, and 88% if all of them do. With location, 98.5% are correct if 84% of the photos get a name, and 94% if all do. Right: the share of photos of species that the model doesn't cover that get a wrong species name. It increases from about 10% at the default setting to 51% at the 90% setting without location, and to 99% with location.](species/evaluation/species-small-thresholds.svg)

At the default setting, 84% of the photos get a species name with location and date, and 66% without. The [confidence](species/training/README.md#confidence) is a good estimate of the accuracy, but only for species that the model covers.

**A failed criterion.** We had set five criteria for version 2 before the test, and it [failed one of them](species/evaluation/RESULTS.md): it gave a wrong species name to more birds of species that it doesn't cover, 12.2% instead of 9.4% without location and 16.1% instead of 11.1% with it. As planned for this case, we raised the thresholds. With the higher thresholds, it gives a wrong name to 9.5% and 11.7% of the same birds. We checked this with 3,121 new photos of such species: 8.6% instead of 9.7% without and 12.1% instead of 11.9% with location.

**What didn't work.** For version 1, another network, ConvNeXt-Tiny, was one percentage point less accurate. Doing the calculations in 8 bits was 1.7 times as fast, but changed the confidences [nine times as much](species/training/README.md#design-choices) as only storing the weights in 8 bits. For version 2, two faster networks, MobileNetV4 and TinyViT, were [too far behind in short pilots](species/training/decisions-v2.md#the-pilots).

**Weaknesses.** The model covers only about two thirds of all bird species. For the others, beaker reports a wrong species in about 10% of the photos, or 12% with location and date. For birds smaller than 60 pixels, the accuracy is 57%, or 77% with location and date. Your own photos may be more difficult than the test photos, which only show birds that people could identify.

## Cutouts

`beaker cutout` and `beaker collage` need the exact outline of each bird. Beaker 0.6 used ISNet, which is a download of 179 MB and takes about 2 seconds per bird in a browser with four threads. We replaced it with a small network that only has to know birds.

**Labels.** Two much larger models made the labels. SAM 2.1 finds the right bird, and BiRefNet provides the precise edges. If a person had already drawn an outline, we used it instead of the one from SAM.

**Training** took about 1 hour and 45 minutes on an RTX 3090.

![Training losses and validation results against the number of crops seen. All three losses fall quickly over the first 120,000 crops and then slowly until the end. On validation photos, the failure rate stays between 9.6 and 10%, hazy photos go down from 11.6 to 6.4%, and the error at the outline from 0.225 to 0.200.](cutout/training/cutout-training.svg)

The complete log was not kept, so the plot only has nine points for each loss. After the first 160,000 crops, the failure rate hardly changed, but training still improved the edges and removed haze from the background. There is no sign of overfitting.

**Results.** A cutout fails if more than 10% of the bird is missing, if a similar amount of background is left, or if one of several birds is missing.

![Failures on the test photos against download size and time per bird, with 95% intervals. This model fails on 20.0% of the photos with 2.6 MB and 0.07 s, MobileNetV4 on 20.2% with 1.9 MB and 0.03 s, EdgeTAM on 22.6% with 9.8 MB and 0.15 s, BiRefNet_lite on 25.1% with 46 MB and 2.9 s, and ISNet on 40.4% with 179 MB and 2.2 s.](cutout/evaluation/cutout-comparison.svg)

Our model fails less often than the larger ones. The times come from two different machines, so small differences between them don't mean much. We also trained a smaller model, MobileNetV4, which fails about as often, but its cutouts were less clean in a blind comparison.

**What didn't work.** We trained a [second version](cutout/training/README.md#version-2-fewer-lost-legs) to keep more of the legs. It lost a leg of 22.4% of the birds instead of 25.1%, but narrowly missed two of the criteria that we had set before the test, for failures and for leftover background. Beaker therefore still uses the first version.

**Weaknesses.** Beaker can't tell which cutouts have an error. In 158 of the 268 test photos that fail, the detector had missed a bird. With two or more birds in the photo, 37% of the cutouts fail. One in four birds with thin legs loses at least part of a leg. The model only knows birds, so `beaker cutout --any-subject` uses BiRefNet_lite instead.

## Quality

The model behind `beaker quality` is a copy of [PaQ-2-PiQ](https://github.com/baidut/paq2piq), whose authors trained it on a dataset with about 4 million ratings by people ([paper](https://arxiv.org/abs/1912.10088)). Beaker used the original until version 0.7. The copy has a sixth of its size and is about four times as fast in browsers.

**Training.** The model learned to give the same scores as PaQ-2-PiQ on 121,000 photos from Open Images and iNaturalist. We made half of the pictures worse on purpose, for example with blur or noise, because good photos have very similar scores. Training took 75 minutes on one GPU.

![Loss, rank correlation and mean difference during the training of the quality model](./quality/training/quality-training.svg)

**How well it went.** On 2,921 test photos, the rank correlation with PaQ-2-PiQ is 0.978 (0.975 to 0.980), and the scores differ by 0.6 points on average. That is less than the 1.1 points by which PaQ-2-PiQ's own score changes if a photo is mirrored. On 10,794 photos that people have rated, the copy agrees with them slightly better (rank correlation 0.768 instead of 0.763). [Results](quality/evaluation/RESULTS.md)

**Weaknesses.** The score isn't specific to birds, and we haven't tested how well it matches people's opinion of bird photos. We tried to use PaQ-2-PiQ to choose the best shot of a series, but it was [not clearly better](../evaluation/series/RESULTS.md#which-shot-is-kept) than measuring the sharpness of the head, so `beaker cull` doesn't use the score.

## How the models are tested

[The protocol in `evaluation/`](../evaluation/README.md#protocol) describes how we test the models and the hand-written rules around them. These are the main principles:

- **Separate photos.** We choose thresholds and rules on a validation set. The test photos are by other photographers, as far as we know their names.
- **The plan comes first.** We set the metrics and pass criteria before anybody looks at the test photos.
- **Each part of the test set is meant for a single test.** `OPENED.md` in each directory records every use, including failures and later uses.
- **Results have confidence intervals**, which we compute by resampling whole photographers or series instead of single photos.
- **Labels are made by people if possible.** Otherwise, two AI judges label the photos independently, and we report how often they agree. Both are instances of the same model, so they may make the same mistakes.

Some results on this page don't meet all of these standards:

- Version 1 of the species model was tested without a written plan or confidence intervals. The test of version 2 had both, but used the same photos.
- A single AI model labeled the poses and habitats in the test photos, and a single AI judge checked the outlines for the cutout model.
- For poses and habitats, 451 of the 1,525 test photos are by people who also took photos in the training set of version 3 of the detector. Without them, [the results are nearly the same](detector/evaluation/PLAN-small.md#second-check-of-the-test).

## What we would do differently

- **Keep all logs.** Only those of the detector (versions 2 and 3), the quality model and version 2 of the species model are complete. We recovered 27 of 178 lines for version 1 of the species model from terminal output, and nine for the cutout model. We have no logs of the teacher, the location network, or the classifiers for poses and habitats of version 2.
- **Evaluate on validation photos during training.** We only did this for the cutout and quality models, version 3 of the detector and version 2 of the species model, so we can't tell when the others stopped improving.
- **Always split photos by photographer**, as we did for the species model.
- **Set aside more test photos.** All three parts of the test set for cutouts have been used, so the next version needs new photos.

[`tools/plots.py`](../tools/plots.py) and the [`plots.py` of the detector](detector/training/plots.py) make all plots on this page from data in this repository.
