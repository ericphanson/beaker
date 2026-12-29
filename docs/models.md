# Models

This page explains how beaker's models were made, how well their training went, and how far you can trust their results. We trained all of them for beaker. The README of each model has the details, and [Training](training/README.md) explains the decisions behind them: why we chose a network, the photos and the length of the training, what we expected, and what went wrong.

| | [Detector](../detector/README.md) | [Poses and habitats](../detector/README.md#pose-and-habitat) | [Species](../identify/README.md) | [Cutouts](../cutout-model/README.md) | [Quality](../quality_model/small/README.md) |
|---|---|---|---|---|---|
| **Purpose** | Find birds, heads, eyes and beaks, and which way the birds are facing | Predict what each bird is doing or sitting on, and the habitat | Identify the species | Remove the background | Score the technical quality of a photo |
| **Architecture** | RF-DETR Medium | Two small classifiers on features of the detector | 8 blocks of DINOv2 ViT-S/14 and a location network | HGNetV2 b0 with a small decoder | HGNetV2 b0 |
| **Parameters** | 30 million | 57,000 | 20 million | 2.3 million | 12 million |
| **Input (pixels)** | Photo, 576×576 | Same as the detector | Bird, 280×280, and location and date if known | Bird, 768×768, and its bounding box | Photo, 224×224 |
| **File size** | 32 MB | 0.2 MB of the detector's file | 21 MB | 2.6 MB | 2.0 MB |
| **Training data** | 115,000 photos | 28,000 photos | 1,439,000 photos with the answers of a larger model, and 29 million observations for the location | 30,000 birds | 121,000 photos, scored by a larger model |
| **Result on test photos** | Finds 89% of the birds (80 to 95%), and 97% (96 to 98%) of those that span at least a tenth of the photo | 94% of the reported poses (92 to 95%) and 88% of the habitats (86 to 90%) are correct | 88.3% correct (87.7 to 88.8%), or 94.1% with location and date (93.7 to 94.5%) | 20.0% have a serious error (17.6 to 22.5%) | Same score as the larger model to within 0.6 points on average, but [not tested as a quality score for birds](#quality) |
| **License** | Non-commercial | Non-commercial | Non-commercial | Non-commercial | Apache 2.0 |

The percentages in parentheses are 95% confidence intervals. The table shows the species model that beaker uses in browsers and on Linux and Windows. [Macs use a larger one](#species). "Non-commercial" means that you may only use the model for non-commercial research and education, because of the [licenses of the training photos](../README.md#license). We are working on a smaller detector for a later release.

## Detector

All commands that work on birds start by detecting them, so their results depend on the detector. The detector of beaker 0.6 missed most of the birds in flocks, and reported birds in most photos of other animals. It was only trained on CUB-200-2011, which has mostly large birds.

**Labels.** We added photos from iNaturalist 2017, Open Images and COCO, in which people have drawn the bounding boxes, and 41,000 photos without birds. For additional photos of flocks, two existing detectors proposed the boxes, and a classifier confirmed that they show birds. Only CUB-200-2011 has labels for heads, eyes, beaks and orientations. We trained a second detector on them, the "teacher", which labeled the other photos.

**Training.** We trained the detector in three consecutive runs, the last of which took four hours on an RTX 4090.

![Four losses during the three training runs. In run 3, all of them fall quickly over the first 20,000 photos, and then slowly until the end. The direction loss is near zero in run 2, jumps to 0.15 at the start of run 3, and ends at 0.065.](models/detector-training.svg)

The faint lines are the values in the log, and the strong lines are running medians. The horizontal axis is more compressed for run 3. The direction loss jumps at the start of that run because the teacher's labels are first used there. Run 3 increased the average precision for birds in every kind of photo that we tested, and reduced the median error of their orientation from 8.1° to 2.2°. The loss was [still falling slightly at the end](../detector/README.md#training-curves), so a longer training might help a little.

**Results.** This plot shows the trade-off between missed birds and false positives on photos that weren't used for training:

![Precision against recall. For birds, precision stays above 90% up to a recall of 80% and then falls quickly. At beaker's threshold, recall is 85% and precision is 85%, or 95% in the photos with birds. For heads, eyes and beaks, precision is 93 to 97% at a recall of 90 to 95%.](models/detector-precision-recall.svg)

At beaker's threshold, 95% of the detections in photos with birds are correct. The recall is 85% here, but 89% on the whole test set, because the plot leaves out some photos with incomplete labels, and most of them show single large birds. Compared with the detector of beaker 0.6, the new one finds [76% instead of 23% of the birds in flocks](../detector/README.md#results), and reports a bird in 1.8% instead of 86% of the photos of other animals.

**What didn't work.** We tried to accept birds with a low confidence if their head was detected with a high one. This found 9 more birds in the validation photos, but added [more than twice as many false positives](../evaluation/detector/RESULTS.md#a-rule-we-rejected).

**Weaknesses.** The detector often misses small birds. Of those shorter than 5% of the photo's side, it finds 68% in photos of flocks and 36% in everyday scenes. It also reports a bird in about 20% of the photos in which something else resembles one. We haven't tested it on photos taken at night, with phones or with long lenses.

## Poses and habitats

`beaker detect` also reports whether a bird is flying, in the water, on the ground, in vegetation or on a structure such as a wire or a roof, and which of seven habitats the photo shows. Two small classifiers predict this from features that the detector computes anyway, which only takes 0.5% longer.

**Labels.** All labels come from AI models. A Claude model labeled 2,046 iNaturalist photos. Another 26,000 photos got their poses from a classifier based on BioCLIP 2, and their habitats from a vision-language model. The test photos were labeled by a Claude model as well, so "correct" means that beaker agrees with it.

**Training** takes a few minutes. There is no training curve, because we didn't log the loss.

**Results.** Beaker reports a pose for 90% of the 1,525 test photos, and a habitat for 75%. This plot shows which poses are confused:

![Confusion matrix of the poses for 1,525 test photos. 94% of the flying birds, 85% of those in water, 85% of those on the ground, 88% of those in vegetation and 66% of those on a structure get the right answer. The largest confusion is that 16% of the birds on a structure are called in vegetation.](models/pose-confusion.svg)

There is a [similar plot for the habitats](../detector/README.md#pose-and-habitat). The most common mistake there is that open land is reported as forest.

**What didn't work.** The features from which the detector predicts the bounding boxes are not well suited for predicting the pose. In cross-validation, classifiers that use them got 69% of the poses right, compared with 86% for features from [an earlier stage of the network](../evaluation/pose/RESULTS.md#what-made-a-difference).

**Weaknesses.** Birds on a wire, fence or post are often reported as "in vegetation". If a bird does something unusual for its species, only 88% of the reported poses are correct. For photos from Flickr and Wikimedia Commons, it is 84%, and for poses with a confidence below 0.7, about 60%.

## Species

The species model distinguishes 7,306 species. If the location and date of the photo are known, a second network predicts how common each species is there at that time of year.

There are two versions. Beaker 0.7 used version 1. Version 2 has a smaller image network that learned to give the same answers. It needs less than half the time, and browsers download 12.7 MB instead of 26.6 MB. Browsers, Linux and Windows use it. Macs keep version 1 until beaker's code for Core ML supports the new one.

**Labels.** The photos are from iNaturalist, whose users confirmed all identifications. We used 30 to 130 photos per species for version 1, and up to 300 for version 2. The photos for training, validation and testing were taken by different people.

**Training.** We trained the image network of version 1 for 90 minutes at 224 × 224 pixels, and then for 40 minutes at 336 × 336 pixels, on an RTX 4090. The network of version 2 starts with 8 of its 12 blocks. For each training photo, it learned to predict the probabilities of version 1, the label, and the last layer of features of version 1. This took 4 hours and 40 minutes on an RTX 5080. [How the small species model was trained, and why](training/small-species.md)

![Accuracy and loss of version 2 during the training. On the validation photos, the small network gets 83.5% right after 0.8 million samples and 88.6% at the end. It passes the network of version 1, which has 88.4%, after 9 million samples. On the training photos, it rises to 91%, slightly more than version 1 with 90.7%. The loss for the label, the answers and the features of version 1 falls until the end.](models/species-small-training.svg)

"Present network" means version 1. The accuracy on the validation photos hardly rose at the end, so a longer training wouldn't have helped much. For version 1, [only a part of the logs was kept](../identify/README.md#training-curves).

**Results.** Version 2 identifies slightly more of the test photos correctly than version 1: 88.3% instead of 87.3% without location and date, and 94.1% instead of 93.6% with them. By default, beaker only reports a species if about 98% of such answers are correct. Otherwise, it reports the genus, the family, or no name at all. The dots in this plot are the settings for 90%, 95% and 98%. `--accuracy` offers the last two:

![Left: the more photos get a species name, the fewer of the names are correct. Without location, 98.5% of the names are correct if 66% of the photos get one, and 88% if all of them do. With location, 98.5% are correct if 84% of the photos get a name, and 94% if all do. Right: the share of photos of species that the model doesn't cover that get a wrong species name. It increases from about 10% at the default setting to 51% at the 90% setting without location, and to 99% with location.](models/species-small-thresholds.svg)

At the default setting, 84% of the photos get a species name with location and date, and 66% without. The [confidence](../identify/README.md#confidence) is a good estimate of the accuracy, but only for species that the model covers.

**A failed criterion.** We had set five criteria for version 2 before the test, and it [failed one of them](../evaluation/species/RESULTS.md): it gave a wrong species name to more birds of species that it doesn't cover, 12.2% instead of 9.4% without location and 16.1% instead of 11.1% with it. As planned for this case, we raised the thresholds. With the higher thresholds, it gives a wrong name to 9.5% and 11.7% of the same birds. We checked this with 3,121 new photos of such species: 8.6% instead of 9.7% without and 12.1% instead of 11.9% with location.

**What didn't work.** For version 1, another network, ConvNeXt-Tiny, was one percentage point less accurate. Doing the calculations in 8 bits was 1.7 times as fast, but changed the confidences [nine times as much](../identify/README.md#design-choices) as only storing the weights in 8 bits. For version 2, two faster networks, MobileNetV4 and TinyViT, were [too far behind in short pilots](training/small-species.md#the-pilots).

**Weaknesses.** The model covers only about two thirds of all bird species. For the others, beaker reports a wrong species in about 10% of the photos, or 12% with location and date. For birds smaller than 60 pixels, the accuracy is 57%, or 77% with location and date. Your own photos may be more difficult than the test photos, which only show birds that people could identify.

## Cutouts

`beaker cutout` and `beaker collage` need the exact outline of each bird. Beaker 0.6 used ISNet, which is a download of 179 MB and takes about 2 seconds per bird in a browser with four threads. We replaced it with a small network that only has to know birds.

**Labels.** Two much larger models made the labels. SAM 2.1 finds the right bird, and BiRefNet provides the precise edges. If a person had already drawn an outline, we used it instead of the one from SAM.

**Training** took about 1 hour and 45 minutes on an RTX 3090.

![Training losses and validation results against the number of crops seen. All three losses fall quickly over the first 120,000 crops and then slowly until the end. On validation photos, the failure rate stays between 9.6 and 10%, hazy photos go down from 11.6 to 6.4%, and the error at the outline from 0.225 to 0.200.](models/cutout-training.svg)

The complete log was not kept, so the plot only has nine points for each loss. After the first 160,000 crops, the failure rate hardly changed, but training still improved the edges and removed haze from the background. There is no sign of overfitting.

**Results.** A cutout fails if more than 10% of the bird is missing, if a similar amount of background is left, or if one of several birds is missing.

![Failures on the test photos against download size and time per bird, with 95% intervals. This model fails on 20.0% of the photos with 2.6 MB and 0.07 s, MobileNetV4 on 20.2% with 1.9 MB and 0.03 s, EdgeTAM on 22.6% with 9.8 MB and 0.15 s, BiRefNet_lite on 25.1% with 46 MB and 2.9 s, and ISNet on 40.4% with 179 MB and 2.2 s.](models/cutout-comparison.svg)

Our model fails less often than the larger ones. The times come from two different machines, so small differences between them don't mean much. We also trained a smaller model, MobileNetV4, which fails about as often, but its cutouts were less clean in a blind comparison.

**What didn't work.** We trained a [second version](../cutout-model/README.md#version-2-fewer-lost-legs) to keep more of the legs. It lost a leg of 22.4% of the birds instead of 25.1%, but narrowly missed two of the criteria that we had set before the test, for failures and for leftover background. Beaker therefore still uses the first version.

**Weaknesses.** Beaker can't tell which cutouts have an error. In 158 of the 268 test photos that fail, the detector had missed a bird. With two or more birds in the photo, 37% of the cutouts fail. One in four birds with thin legs loses at least part of a leg. The model only knows birds, so `beaker cutout --any-subject` uses BiRefNet_lite instead.

## Quality

The model behind `beaker quality` is a copy of [PaQ-2-PiQ](https://github.com/baidut/paq2piq), whose authors trained it on a dataset with about 4 million ratings by people ([paper](https://arxiv.org/abs/1912.10088)). Beaker used the original until version 0.7. The copy has a sixth of its size and is about four times as fast in browsers.

**Training.** The model learned to give the same scores as PaQ-2-PiQ on 121,000 photos from Open Images and iNaturalist. We made half of the pictures worse on purpose, for example with blur or noise, because good photos have very similar scores. Training took 75 minutes on one GPU.

![Loss, rank correlation and mean difference during the training of the quality model](./models/quality-training.svg)

**How well it went.** On 2,921 test photos, the rank correlation with PaQ-2-PiQ is 0.978 (0.975 to 0.980), and the scores differ by 0.6 points on average. That is less than the 1.1 points by which PaQ-2-PiQ's own score changes if a photo is mirrored. On 10,794 photos that people have rated, the copy agrees with them slightly better (rank correlation 0.768 instead of 0.763). [Results](../evaluation/quality/RESULTS.md)

**Weaknesses.** The score isn't specific to birds, and we haven't tested how well it matches people's opinion of bird photos. We tried to use PaQ-2-PiQ to choose the best shot of a series, but it was [not clearly better](../evaluation/series/RESULTS.md#which-shot-is-kept) than measuring the sharpness of the head, so `beaker cull` doesn't use the score.

## How the models are tested

[`evaluation/`](../evaluation/README.md) describes how we test the models and the hand-written rules around them. These are the main principles:

- **Separate photos.** We choose thresholds and rules on a validation set. The test photos are by other photographers, as far as we know their names.
- **The plan comes first.** We set the metrics and pass criteria before anybody looks at the test photos.
- **Each part of the test set is meant for a single test.** `OPENED.md` in each directory records every use, including failures and later uses.
- **Results have confidence intervals**, which we compute by resampling whole photographers or series instead of single photos.
- **Labels are made by people if possible.** Otherwise, two AI judges label the photos independently, and we report how often they agree. Both are instances of the same model, so they may make the same mistakes.

Some results on this page don't meet all of these standards:

- Version 1 of the species model was tested without a written plan or confidence intervals. The test of version 2 had both, but used the same photos.
- A single AI model labeled the poses and habitats in the test photos, and a single AI judge checked the outlines for the cutout model.
- In the detector's own [test set](../detector/README.md#results), 89% of the iNaturalist 2017 photos are by people who also have photos in the training set. The results from [`evaluation/detector`](../evaluation/detector/RESULTS.md) are a better guide for new photos.

## What we would do differently

- **Keep all logs.** Only those of the detector, the quality model and version 2 of the species model are complete. We recovered 27 of 178 lines for version 1 of the species model from terminal output, and nine for the cutout model. We have no logs of the teacher, the location network, or the classifiers for poses and habitats.
- **Evaluate on validation photos during training.** We only did this for the cutout and quality models and version 2 of the species model, so we can't tell when the others stopped improving.
- **Always split photos by photographer**, as we did for the species model.
- **Set aside more test photos.** All three parts of the test set for cutouts have been used, so the next version needs new photos.

[`tools/plots.py`](../tools/plots.py) makes all plots on this page from data in this repository.
