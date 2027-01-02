# Pose and habitat: plan

27 December 2026, written before any score of a test photo was computed.

## Question

Can the detector tell what each bird is doing (flying, swimming, standing on the ground, perched) and what habitat the
photo shows, from features that it already computes, well enough to use? The collage would put flying birds at the top
and swimming birds at the bottom, and a photo library could be filtered by either.

The detector itself is not trained any further. Its boxes, scores, parts and directions must stay exactly the same, and
its run time may grow by less than 2%.

## Classes

**Pose**, one per bird: `flight`, `water`, `ground`, `vegetation`, `built` (wire, post, roof, feeder and so on) and
`hand`. These are the "perch" labels of a private sibling project. `hand` is learned but never shown, because
only about 40 of the labeled photos have it.

**Habitat**, one per photo, in eight groups: `open water`, `wetland`, `shore`, `forest`, `open land` (scrub, grassland,
farmland, desert), `rock or snow`, `built-up` (urban, gardens, feeders) and `sky`. Two further classes are learned but
count as "nothing shown": `captive` (zoo, in the hand) and `no scene` (blurred or plain background).

## Data

| | Photos | Used for |
|---|---|---|
| Development | the calibration half of that project's labels: 2,046 photos, of which 1,475 are a random sample ("part R") | choosing features, head and thresholds, by cross-validation |
| Test | the test half: 2,082 photos, 1,525 of them in part R | scored once |
| Several birds | 150 photos from a set of flocks of the same project, with two or more boxed birds, up to 3 birds from each | scored once, after the test half |
| CC0 | 150 random ones of the 260 CC0 photos from iNaturalist that beaker's collages are made of, at up to 2048 pixels | scored once, after the test half |
| Other sites | 60 photos of PASCAL VOC 2012 (Flickr) and 60 of Wikimedia Commons, from the development parts of [`models/cutout/evaluation/`](../../../cutout/evaluation/PLAN.md) and [`evaluation/sharpness/`](../../../../evaluation/sharpness/PLAN.md) | scored once, after the test half |

- The labels were made by a Claude model with a written guide, one label per photo. A second labeler agreed on the pose of
  98 of 100 random photos, and with one of the first labeler's habitats on 91 to 93%. Those are the ceilings.
- The two halves share no photographer. Cross-validation has five folds, also split by photographer.
- None of the 4,128 photos is in the detector's training or development data (compared by photo id). 2.7% are by a
  photographer whose name also appears in its iNaturalist 2017 photos; the flock photos in its training data were
  chosen to exclude the photographers of these sets. The detector was never taught a pose or a habitat.
- Photos from the flock set that are also among the labeled photos, or by a photographer of the development half, are
  left out.
- The labeled photos and the CC0 photos all come from iNaturalist, so the last set is the only one from elsewhere. The
  detector was not trained on any of its photos.
- The last three sets are labeled by Claude from contact sheets without species, place or any answer of a model, before
  the heads run on them. The labels are committed first.
- Pseudo-labels for further training photos may be added if the learning curve still rises. Photos by photographers of the
  test half are excluded from them, and in cross-validation also those by photographers of the fold being scored.

The label names one bird per photo, the one the labeler took to be the subject. It is compared with the bird that the
detector is most confident about. A photo in which the detector finds no bird counts as "not shown".

## What is compared

All on development data, out of fold, part R.

1. **Features for pose:** the query embedding of the matched bird, after the last decoder layer or after all four; the
   patch features of the backbone (layers 3, 6, 9 and 12) and of the projector, averaged inside the box and in a ring
   around it; both together.
2. **Features for habitat:** the same patch features averaged outside all birds, over the whole photo, and in three
   bands from top to bottom.
3. **Head:** multinomial logistic regression or an MLP with one hidden layer. The strength of the regularization is chosen
   inside each training fold.
4. **Training data:** the labels alone, with mirrored copies, and with pseudo-labels.

The choice falls on the highest accuracy. If a simpler head (fewer features, linear instead of MLP) is within 0.5 points of
it, the simpler one wins.

**Baselines:** always the most common class, and the other project's own heads on BioCLIP 2, a model about ten
times as large, on the same test photos.

**Thresholds.** An answer is shown if its probability reaches a threshold. There is one for pose, one for `flight` if it needs
its own, and one for habitat. Each is the lowest value at which the development answers are right often enough: 94%
for pose, 96% for `flight`, 87% for habitat, which leaves a margin of one or two points above the bars below.

## Bars

On part R of the test half. A bar is passed if the measured value reaches it. The result also says whether the whole
95% interval does, resampling photographers.

| | Bar |
|---|---|
| Pose | shown on at least 85% of the photos, and at least 92% of those right |
| `flight` | at least 95% of the birds called flying are, and at least 85% of the flying birds are called so |
| Habitat | shown on at least 70% of the photos, and at least 85% of those right (the group of the labeler's first or second choice) |
| Existing outputs | bit-identical on 200 photos in ONNX Runtime on the CPU |
| Run time | less than 2% longer, measured in pairs |

- If pose passes and habitat fails, only pose is exported. If pose fails, nothing is, whatever habitat does.
- If pose passes but `flight` does not, the head is exported but should not be used to place birds in the collage.
- The last three sets have no bar of their own, since 150 photos give intervals of about 5 points to either side. If fewer
  than 85% of the shown poses are right in one of them, the results name it as a limit at the top.
- Reported as well: accuracy per class, by size of the bird, for one bird and for several, for parts S (rare scenes) and
  C (captive birds), and the calibration of the probabilities.

There is only one test half. If the heads fail, the failure is reported and nothing is tried again on it.

## What was chosen on development data

Added on 27 December 2026, before any test label or test score was looked at. The numbers are out of fold, for the 1,475
development photos of part R.

| | Pose | Habitat |
|---|---|---|
| Features | backbone layers 9 and 12, averaged in the box and under it | backbone layers 9 and 12, averaged over the whole photo |
| Head | one hidden layer of 32 | linear |
| Training data | the labels, their mirror images, random parts of the photos, and 25,846 photos with pseudo-labels at weight 0.1 | the same, with 26,105 pseudo-labels at weight 0.3 |
| Threshold | 0.589, and 0.61 for `flight` | 0.412 |
| Shown | 88.6% | 88.4% |
| Right if shown | 94.0% | 87.0% |
| `flight` precision and recall | 96.2% and 91.4% | |

- The learning curve still rose with the last doubling of the labels: +1.1 points for either task. So pseudo-labels were
  added. They raise the accuracy by about 1 point for pose (85.8% to 86.9% with a linear head) and 3 for habitat (78.8%
  to 81.4%). The poses come from a linear head on BioCLIP 2's features that learns from the training folds only, the
  habitats from a vision-language model that was fine-tuned in the private project.
- That model was itself trained on four fifths of the development labels, so the development numbers for habitat are
  slightly optimistic. The test half is not affected.
- The best pose head of all reached 87.9% (layers 6, 9 and 12, all regions, 64 hidden units), the one chosen 87.5%. The
  best linear head had 87.2%, more than the 0.5 points allowed below the best. For habitat the best had 81.8% and the
  one chosen 81.4%.
- The heads are in [`archive/detector_v2/heads.json`](../../../../archive/detector_v2/heads.json).

## Corrections and changes after the test

Added on 27 December 2026, after all sets had been scored. [RESULTS.md](RESULTS.md#changes-after-the-test) explains them.

- "Data" says that a second labeler agreed on 98 of 100 poses and 91 to 93% of the habitats, and calls those numbers the
  ceilings. Those photos are not from the test half, which was labeled only once.
- 32 of the 150 CC0 photos are by photographers who are also in the development half. The results are also reported
  without them.
- The classes have new names in the model file and in beaker.
- `sky` is no longer shown as a habitat. The threshold rule above, applied to the same development photos, then gives
  0.464 instead of 0.412.
- The name of the private project was removed from this plan. No other sentence above was changed.
