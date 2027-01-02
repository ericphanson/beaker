# Detector evaluation

Beaker's detector is a neural network followed by a set of hand-written rules: confidence thresholds, duplicate removal,
tiling for small birds, close-ups, and a procedure that assigns heads, eyes and beaks to birds. This report evaluates
those rules. For the accuracy of the network itself, see [archive/detector_v2/README.md](../../../archive/detector_v2/README.md).

We simplified the rules of beaker 0.7 on a validation set, wrote down pass criteria for the new ones, and then compared
old and new once on a held-out test set. The questions and criteria are in [PLAN.md](PLAN.md), and
[OPENED.md](OPENED.md) records when the test set was used. The results are from 26 December 2026.

All results on this page are from version 2 of the detector. Beaker has used the smaller version 3 since version 0.8, with the
same rules but other confidence thresholds. [PLAN-small.md](PLAN-small.md) compares the two versions.

## Summary

"Before" is beaker 0.7 and "after" is the new set of rules. Changes are in percentage points, with 95% confidence
intervals in brackets. The validation set has 2,925 photos with 2,647 labeled birds, the test set 1,462 photos with
1,401 birds.

| | Validation, before | Validation, after | Validation, change | Test, before | Test, after | Test, change |
|---|---|---|---|---|---|---|
| F1, birds | 80.9 | 81.7 | +0.8 [0.2, 1.5] | 84.7 | 85.0 | +0.3 [−0.3, 1.2] |
| F1, birds, with `--small-birds` | 82.0 | 83.2 | +1.2 [0.6, 1.8] | 84.0 | 85.1 | +1.1 [0.2, 2.2] |
| F1, heads | 96.4 | 96.5 | not significant | 95.7 | 95.8 | +0.1 [0.0, 0.4] |
| F1, eyes, with `--small-birds` | 92.2 | 93.0 | +0.8 [0.3, 1.3] | 91.8 | 93.0 | +1.2 [0.5, 1.9] |
| F1, beaks | 90.2 | 93.6 | +3.4 [2.3, 4.5] | 90.1 | 92.8 | +2.6 [1.0, 4.3] |
| False positives (birds) per 100 photos | 25.5 | 22.1 | −3.3 [−5.3, −1.9] | 18.3 | 16.1 | −2.3 [−4.1, −0.9] |
| Missed birds (%) | 10.6 | 11.3 | +0.7 [0.4, 1.0] | 10.6 | 11.3 | +0.7 [0.3, 1.2] |
| Missed beaks (%) | 16.3 | 9.3 | −7.1 [−8.8, −5.4] | 17.2 | 10.3 | −6.9 [−9.4, −4.4] |
| Reported beaks that are wrong (%) | 2.1 | 3.4 | +1.3 [0.3, 2.3] | 1.1 | 3.9 | +2.8 [1.3, 4.6] |

- **The new rules are simpler, and overall at least as accurate.** Beaker finds more beaks, and with `--small-birds` it
  reports fewer duplicate eyes. In exchange, it misses slightly more birds, and more of the reported beaks are wrong.
- **False positives are the main weakness.** Part of the test set consists of photos without birds that another image
  classifier had wrongly labeled as containing one. Beaker reports a bird in about 20% of these photos. A higher
  threshold would avoid some of these errors, but it would also lose real birds. Instead, beaker now marks birds with a
  confidence below 0.7 as "doubtful".
- **`--small-birds` is a trade-off.** It finds more of the tiny birds, but also has more false positives. In camera-trap
  photos without birds, it reports a bird in 18% of the photos, compared to 4% without the option.
- **Of the 16 rules we tested, 7 passed, 1 failed and 8 are undecided**, meaning that the confidence interval includes
  the pass criterion. The bird threshold failed. We kept two further parts of the test set unused, so the undecided
  rules can be tested again.

## Data and labels

The photos come from public datasets. `files.parquet` lists them with checksums, and [PLAN.md](PLAN.md#photos) has the
licenses and more details on each source.

| Source | Validation | Test | Labels made by people | Notes |
|---|---|---|---|---|
| PASCAL VOC 2007 and 2012 | 567 | 281 | every bird; heads, eyes and beaks in some photos | 500 pixels, so tiling never applies |
| Open Images | 443 | 230 | the single bird in the photo | 1,024 pixels, so tiling never applies |
| Open Images without birds | 608 | 285 | no birds, although a classifier had reported one | harder than typical photos without birds |
| Birdsnap | 607 | 301 | one bird, with its eyes and beak | portraits of North American birds |
| Doñana camera traps | 315 | 164 | every bird | one national park, includes night photos |
| IBERBIRDS | 156 | 81 | birds, but not always all of them, so we don't count false positives | ten large species against the sky |
| Wikimedia Commons | 229 | 120 | the number of birds | several birds per photo |

The scripts call the validation set `dev`. The held-out test set consists of three parts, `test1` to `test3`, and this
report uses only `test1`. No photographer, outing or camera location appears in more than one split, as far as we can
tell: VOC 2012 does not name photographers, and Birdsnap only does so where a photo still has EXIF data.

### Metrics

- Detections and labels are matched one to one, with an IoU of at least 0.5. An unmatched detection is a *false
  positive*, and an unmatched label is a *missed* bird. We only count false positives in photos where every bird is
  labeled.
- A bird's *size* is the square root of the fraction of the photo that its box covers. In a square photo, a square box
  of size 5% is 5% as wide as the photo.
- A head, eye or beak is *contested* if at least half of it lies inside the boxes of two birds, so that it is not
  obvious which bird it belongs to.
- Confidence intervals come from a paired bootstrap with 2,000 resamples over groups. A group is a photographer, outing
  or camera location, or a single photo where none of these is known.
- *Doubtful* birds have a confidence below 0.7. We call the others *confident*.
- "Points" are percentage points.

### Labels by AI judges

The existing labels don't answer four questions: which bird a contested part belongs to, whether two overlapping boxes
show the same bird, whether the photos "without birds" really have none, and where the birds are in the Wikimedia Commons
photos. For each split, two AI judges answered them independently, without being told what beaker had reported, and a
third judge settled the disagreements. The judges had to choose from numbered boxes, which came from the raw output of the
network. For the Commons photos, the test therefore shows which birds beaker finds, but not how accurate the boxes are.

| | Validation | Test |
|---|---|---|
| Which bird a part belongs to: agreement, Cohen's kappa | 94%, 0.83 (160 items) | 99%, 0.91 (160 items) |
| Pairs of boxes | 95%, 0.93 (96 items) | 93%, 0.89 (96 items) |
| Photos with and without birds | 97%, 0.98 (168 items) | 98%, 0.98 (168 items) |
| All boxes in a photo | 95% (38 photos) | 89% (38 photos) |
| Control items correct, for each judge | 51 of 57 | 50 of 51 |
| Same answer when an item was repeated | 37 of 37 | 37 of 37 |
| Items for the third judge | 16 | 15 |

Agreement is computed on the full answer, but kappa only on its main category, so kappa can be higher than the raw
agreement. For example, the full answer for a photo includes the number of other birds, and kappa ignores it.

We consider these labels good enough for the four questions. However, all judges are instances of the same model, and
they noticed the repeated items. High agreement therefore only shows that the answers are reproducible. Only the control
items, whose answers are known from human labels, show that they are correct.

## Results

"Passed", "failed" and "undecided" refer to the criteria that we had set in the plan before we used the test set. The
tables give numerical criteria in parentheses after the test result, for example "(criterion: at most 5%)". A rule is
undecided if the 95% confidence interval of its result includes the criterion.

The first of the 16 rules is the new set as a whole, compared with the rules of 0.7. It **passed**: F1 for beaks is
better in every mode (default, `--small-birds` and `--close-ups`), and F1 for birds, heads and eyes is not significantly
worse in any of them. The sections below cover the other 15.

### Where the new rules are worse

- They miss 0.7% more of the birds. This is a total of 28 birds in both splits, 12 of them below size 5%.
- On the Doñana photos, F1 fell by 1.9 points on the validation set without `--small-birds` [99% interval: 0.5, 4.8].
  Under the plan, that counts as a failure for a subgroup. The test set does not confirm it: +0.1 [−1.6, 3.5].
- With the default options, the improvement in F1 for birds comes entirely from fewer false positives in photos without
  birds. Its size therefore depends on how many of these photos we chose to include. If we only look at photos with
  birds, F1 changes by 0.0 [−0.4, 0.6] on the validation set and by +0.2 [−0.5, 1.1] on the test set. With
  `--small-birds`, it changes by +0.4 [0.0, 1.0] and +1.0 [0.1, 2.2].
- They lose some birds that overlap a neighbor. The test set has 40 pairs of overlapping boxes that the judges identified
  as two different birds. With `--small-birds`, the old rules reported both birds in 39 of these pairs, and the new rules
  only do so in 34.
- With `--close-ups`, the results for contested heads contradict each other. On the validation set, the percentage of
  heads that are assigned to the correct bird went up by 8 points [2, 15] (10 heads improved and 2 got worse). On the test
  set, it went down by 6 points [1, 12] (none improved and 5 got worse).

### Confidence thresholds

| Rule | Compared with | Validation | Test | Outcome | Decision |
|---|---|---|---|---|---|
| Birds: 0.5 | 0.46 | F1 +0.8 [0.2, 1.5]. Beaker misses 4.2% [3.1, 5.2] of the 1,978 birds of size 10% or more, and has a false positive in 20.8% [17.5, 24.0] of the 597 photos without birds | F1 +0.4 [−0.2, 1.2] (criterion: not worse). Beaker misses 3.2% [2.2, 4.2] of 1,049 birds (criterion: at most 5%), and has a false positive in 20.6% [15.9, 25.5] of 281 photos (criterion: at most 5%) | **Failed** because of the false positives | Kept 0.5, since it is better on the validation set and not worse on the test set. Birds with a low confidence are marked as "doubtful", and the README lists this limitation |
| Birds below 0.7 are "doubtful" | | In photos with birds, 2.2% [1.4, 3.1] of the 1,490 confident birds and 35% [24, 46] of the 205 doubtful ones are false positives | 2.2% [0.9, 4.1] of the 802 confident birds (criterion: at most 5%) and 29% [16, 42] of the 110 doubtful ones (criterion: more than 20%) are false positives | Undecided. The first criterion is met, but the second is not certain | Kept |
| Heads: 0.42, eyes: 0.36 | 0.5 for both | 1.2% [0.6, 2.0] of 904 reported heads are wrong. Compared to 0.5, beaker finds a correct eye for 3.4 points [2.2, 4.8] more of the birds | 2.8% [1.1, 5.2] of 460 reported heads are wrong (criterion: at most 5%). Beaker finds a correct eye for 4.1 points [2.2, 6.2] more of the birds (criterion: more than at 0.5) | Undecided, because of the heads | Kept |
| Beaks: 0.25 | 0.42 | F1 +3.4 [2.3, 4.5]. 3.4% [1.9, 5.1] of 822 reported beaks are wrong | F1 +2.6 [1.0, 4.3] (criterion: better). 3.9% [2.0, 6.2] of 407 reported beaks are wrong (criterion: at most 5%) | Undecided. The criterion for F1 is met, but the other one is not certain | Kept |

The lower threshold for beaks costs the most precision on the VOC 2012 photos of the test set. There, 7.0% [2.3, 12.1]
of 128 reported beaks are wrong, compared to 2.0% at a threshold of 0.42, although F1 is still 6.3 points [2.1, 10.7]
higher.

**The best threshold for birds depends on how many photos without birds are in the data.** On the whole validation set,
F1 is highest at a threshold of 0.7: 84.0, compared to 81.7 at 0.5 (+2.4 [−1.4, 8.0]). In photos with birds, a threshold
above 0.5 doesn't improve F1, and beaker would miss more birds: 21 more at 0.54, and 138 more at 0.7.

**A lower threshold for heads may be better.** At 0.21, beaker finds 1.6 points more correct heads on the validation set
[0.8, 2.4], but the improvement in F1 is not significant (+0.4 [−0.2, 1.0]). This change was not among those we had
planned to test, so beaker keeps 0.42 until it has been tried on another part of the test set.

[archive/detector_v2/README.md](../../../archive/detector_v2/README.md#precision-and-recall) has a plot of precision and recall at all thresholds.

### Duplicate removal

Beaker uses non-maximum suppression (NMS): if two boxes of the same class overlap by more than a certain IoU, it keeps
the more confident one. This also merges the detections from different tiles.

| Rule | Compared with | Validation | Test | Outcome | Decision |
|---|---|---|---|---|---|
| Birds and heads: IoU 0.5 | 0.7 | With 0.7, beaker finds no additional birds and reports 2 of 1,463 birds twice | With 0.7, beaker finds 1 more of the 1,401 birds [0, 3] and reports none twice (criterion: 0.7 must not find more additional birds than it reports twice) | Undecided. The result misses the criterion by a single bird, but the interval includes it | Kept, since this removes the need for a second threshold |
| Eyes and beaks: IoU 0.1 | 0.5 | With `--small-birds` and 0.5, beaker reports a second eye for 1.9 points [1.0, 2.9] more of the 746 birds with only one visible eye | With 0.5, it does so for 2.1 points [0.8, 3.8] more of 376 birds | Passed | Kept |
| Boxes cut off by the edge of a tile are discarded | Keeping them | Keeping them lowers F1 for birds by 5.4 [3.9, 7.0] | Keeping them lowers F1 for birds by 7.9 [6.0, 9.9] | Passed | Adopted, since it is simpler and better |
| | Discarding them only if a complete box covers them | This lowers F1 for eyes by 0.7 [0.3, 1.2] | This lowers F1 for eyes by 1.2 [0.5, 1.9] | | |
| Birds of size 20% or more are only reported once | | Beaker reports 0.6% [0.3, 1.0] of 1,463 birds twice, or 1.0% [0.5, 1.5] with `--small-birds` | Beaker reports none of the 737 birds twice (criterion: at most 1%) | Passed | |

### Tiling

With `--small-birds`, beaker also runs the detector on overlapping square tiles, up to three along the longer side of
the photo.

| Rule | Compared with | Validation | Test | Outcome | Decision |
|---|---|---|---|---|---|
| 3 tiles | No tiles | Recall for the 305 birds below size 5% is 19 points [11, 27] higher. There are 12 [6, 20] more false positives per 100 tiled photos | Recall for 170 such birds is 11 points [6, 23] higher (criterion: at least 10). There are 16 [7, 30] more false positives per 100 tiled photos (criterion: at most 10), of which 3 [0, 7] are not marked as doubtful | Undecided | Kept as an option. The README describes the trade-off |
| | 2 tiles | Recall with 3 tiles is 9 points [3, 15] higher | Recall with 3 tiles is 2 points [−2, 7] higher | | |
| Tiles overlap by 20% | No overlap | F1 for birds +0.6 [0.0, 1.1] | F1 for birds +0.2 [−1.4, 1.5] (criterion: better) | Undecided | Kept. Without the overlap, 5 of 83 contested heads are lost. For photos with an aspect ratio of 3:2 or 4:3, it doesn't change the number of tiles |

**When the option helps.** `--small-birds` has no effect if the longer side of the photo is 1,035 pixels or less. We do
not know how much larger a photo has to be for the option to be useful, because nearly all of the birds that it adds (75
of 78 on the validation set, and all 26 on the test set) are in the Doñana photos, which are 2,400 pixels wide. For the
475 birds below size 5% in both splits, it increases the recall from 43% to 60%. For birds above size 10%, it makes hardly
any difference.

**False positives in large photos.** The photos without birds in the main test have at most 1,024 pixels, so they are
never tiled. After the test set had been used, we therefore measured the false positives of tiling on 240 more
camera-trap photos of 2,400 pixels, from the Doñana locations in the validation set (`empty.py`, `empty.csv`). Half of
them show another animal and half show nothing.

- By default, beaker reports a bird in 3.8% [2.0, 5.5] of these photos. With `--small-birds`, it does so in 18.3%
  [11.2, 28.7]. The number of false positives per 100 photos goes up from 4 to 27.
- With `--small-birds`, 3.3% [0.8, 6.7] of the photos have a false positive that is not marked as doubtful, compared to
  none without it.
- We looked at the 44 photos in which `--small-birds` reports a bird. One of them does show a bird that the original
  labels had missed. The others show logs, stones, boars and badgers.

This measurement was not part of the plan, so no outcome above is based on it. It is still a reason not to use
`--small-birds` for sorting this kind of photo.

### Close-ups

With `--close-ups`, beaker crops up to eight of the largest birds from the full-resolution photo and runs the detector
again on each crop, to find the head, eyes and beak more reliably. It skips birds that are already so large in the photo
that a crop would enlarge them by less than a factor of 1.3.

| Rule | Compared with | Validation | Test | Outcome | Decision |
|---|---|---|---|---|---|
| Close-ups with a margin of 1/8 | No close-ups | For the 446 birds with a visible eye that get a close-up, the percentage with a correctly detected eye is 5.4 points [3.1, 8.0] higher. Of the 559 birds with a labeled head that get a close-up, 6 lose the correct head and 9 gain one | For 237 birds with a visible eye, the percentage is 5.5 points [2.1, 9.4] higher (criterion: at least 5). 4 birds lose the correct head and 4 gain one (criterion: not fewer correct heads) | Undecided | Kept as an option, since it is significantly better than none |
| If the detector finds no head in the close-up, the bird keeps the parts from the original photo | The parts are dropped | 5 more of 947 birds keep their correct head | 2 more of 473 birds keep their correct head | Passed | New rule. On the validation set, it reduces the number of correct heads lost to close-ups from 11 to 6 |
| If the same head is found in two close-ups, only the bird with the higher confidence keeps it | Both keep it | 14 fewer duplicate heads, in 13 photos, and no correct head lost | 6 fewer duplicate heads, and 1 correct head lost | Passed | Kept |

Close-ups even help in photos with only 500 pixels, so there is no minimum photo size for them. On VOC 2012, the percentage
of birds with a correctly detected eye is 4.6 points [1.7, 7.8] higher on the validation set, and 4.8 points [0.8, 9.5]
higher on the test set.

After a close-up, beaker uses the higher of the two confidences for the bird. As a result, fewer correct birds are marked
as doubtful, but also fewer false positives. In photos with birds, 3.3% [2.2, 4.5] of the confident birds are false
positives on the validation set, and 3.0% [1.5, 5.0] on the test set.

### Assigning parts to birds

For every pair of a head and a bird, beaker computes a score based on how much of the head is inside the bird's box, and
whether the head is at the end that the bird is facing. It then assigns heads to birds, starting with the highest score.
Eyes and beaks are assigned to the bird whose head they are in.

| Rule | Compared with | Validation | Test | Outcome | Decision |
|---|---|---|---|---|---|
| Heads are assigned to the bird with the highest score | The nearest bird | Of 96 contested heads, beaker detects 59% [49, 69] and assigns them correctly, compared to 45% with the nearest bird. Of the 65 heads that it detects, it assigns 12% [5, 21] to the wrong bird | Of 83 contested heads, beaker detects 70% [60, 79] and assigns them correctly, compared to 39% with the nearest bird (criterion: better). Of the 61 heads that it detects, it assigns 4.9% [0, 11] to the wrong bird (criterion: at most 5%) | Undecided | Kept, since it is 31 points [19, 44] better than the nearest bird. On the validation set alone, it would fail the second criterion |
| | Ignoring the orientation of the bird | 6 points [1, 12] fewer heads are correct | 4 points [−3, 11] fewer heads are correct, or 13 [4, 23] with close-ups | | The orientation is still used |
| | The assignment with the best total score | No difference | 2 of 83 more heads are correct [0, 6 points] | | Dropped, which removes 45 lines of code |
| Eyes and beaks are assigned through the head | The nearest head | No difference | No difference | Passed | Kept |

### A rule we rejected

In a photo of a large toucan, beaker once reported no birds, although it had detected the head with a confidence of 0.73.
This gave us the idea to accept birds with a lower confidence if they have a head that doesn't belong to another bird. On
the validation set, this rule finds 9 more birds, but it adds more than twice as many false positives, and there are
additional false positives in 1 of 60 photos without birds. We dropped the rule without testing it on the test set.

### Ablation of the constants

On the validation set, we halved and doubled each constant or switched it off.

| Change | Effect |
|---|---|
| Threshold for birds of 0.23 or 0.92 | F1 −14 or −36 |
| Duplicate removal at an IoU of 0.25 (default: 0.5) | 13 birds lost |
| No duplicate removal for birds and heads | With tiles, F1 −9.7 [−13.1, −6.4]; hardly any effect without them |
| 6 tiles (default: 3) | F1 −0.8 [−1.4, −0.2] |
| Tiles overlap by 40% (default: 20%) | F1 −5.7 [−8.1, −3.5] |
| Close-ups only if they enlarge the bird by a factor of 2.6 (default: 1.3) | Correct eyes −1.6 points [−2.5, −0.8] |
| Close-ups without a margin | 8 correct heads lost, 1 gained |
| Close-ups with a margin of 1/4 (default: 1/8) | As good on the validation set. On the test set, 7 correct eyes lost and 1 gained |
| No penalty for assigning eyes and beaks to a bird whose head was not detected | 4 of 70 contested ones lost |

These changes had no measurable effect:

- how close to the edge of a tile a box counts as cut off (0.5% to 2% of the tile);
- the IoU for merging eyes and beaks (0.05 to 0.2);
- the weight of the direction the bird faces (0.5 to 2);
- allowing close-ups that enlarge the bird by a factor of less than 1.3, which only takes longer;
- 4 or 16 close-ups (default: 8).

## Limitations

- **Night photos, phones and long lenses are not tested.** The test set has 95 photos without color, half of them from
  the Doñana camera traps. F1 for birds is 87 on these, but the interval goes from 74 to 95. Only two photos are known
  to be from phones. The 75 photos known to be taken with lenses of 300 mm or more are from Birdsnap and show single,
  large birds.
- **Nearly all of the tiny birds come from one park.** Most birds below size 5% are in the Doñana camera-trap photos, so
  `--small-birds` is not tested on flocks, or on large photos taken by people.
- **Few birds overlap each other.** Only 23 birds in the test set overlap another one with an IoU above 0.3. The higher
  NMS threshold of 0.7 would have saved one of them.
- **The photos without birds are unusually hard**, because we selected photos in which another classifier had wrongly
  detected a bird. In ordinary photos without birds, false positives are much rarer: they occur in 0.5% of everyday
  scenes and in 1.8% of photos of other animals ([detector](../../../archive/detector_v2/README.md#results)).
- **Beaker often misses the second eye.** Both splits together have 81 birds with two visible eyes, and for a quarter of
  them it only finds one eye or none.
- About half of the duplicate and partial boxes that we counted on the validation set are really imprecise labels, or a
  second bird that is not labeled.
- **Possible overlap with the training data.** We compared the photos with the detector's training set by appearance,
  and by photographer where known, but not with Objects365, which was used to pretrain the network. After the test set
  had been used, we found that 14 validation and 4 test photos, all from Wikimedia Commons, are by photographers whose
  other photos are in the training data. If we leave these photos out, no outcome changes. We removed such photos from
  the unused parts of the test set.
- **One rule changed after the test set had been used.** A bird from a close-up used to replace the original box if the
  two overlapped at all. In 9 of the 2,925 validation photos, their IoU was below 0.3. We looked at these 9 photos, and in
  about 6 of them, the new box was worse than the original: it only contained a tail or a wing, or a neighboring bird. The
  two boxes must now have an IoU above 0.5. This hardly
  affects the metrics: F1 changes by +0.1 [−0.1, 0.2] on the validation set and by +0.2 [0.0, 0.5] on the test set. We
  had seen these numbers before we chose the rule, so it still needs to be tested on an unused part. The tables above
  were made without it.

### Next steps

Combining this part of the test set with the next one would make the intervals about 30% narrower. That may be enough to
settle the threshold for heads and the "doubtful" label, and it would allow a first test of the lower threshold for
heads and of the new rule for close-ups. The results for beaks, tiles, close-ups and the assignment of heads are so
close to their criteria that even all three parts may not settle them. For tiles, they would also only tell us about
Doñana.

It would be more useful to label every bird in a set of photos by beaker's author, including photos taken at night, with
phones and with long lenses, and photos of flocks and overlapping birds.

## Reproducing the results

The photos are not in this repository. `fetch.py` downloads them to a directory `DIR` and verifies their checksums.

```sh
uv run models/detector/evaluation/fetch.py --out DIR

# Build a version of beaker whose rules can be changed through the environment
git archive 12114b3 | tar x -C SRC && patch -d SRC -p1 < models/detector/evaluation/variants.patch

# Run all variants, then compare them with the labels
uv run models/detector/evaluation/score.py run --data DIR --part dev --program BUILT --answers DIR/answers all
uv run models/detector/evaluation/score.py show --data DIR --part dev all --subgroups each --csv FILE

# Agreement between the judges
uv run models/detector/evaluation/sheets.py collect --data DIR --part dev FIRST.csv SECOND.csv THIRD.csv

# Precision and recall at all thresholds, from the output of the network that the variant "looks" stores
uv run models/detector/evaluation/curves.py --data DIR

# False positives in large photos without birds
uv run models/detector/evaluation/empty.py --data DIR --program BEAKER
```

For a part of the test set, `score.py show` needs `--open` and adds a line to `OPENED.md`.

`results-dev.parquet` and `results-test1.parquet` contain every metric with its interval. They include all subgroups for
the new rules as a whole. For individual rules, they only include subgroups with at least 100 items and a difference
that is significant at 99%.

## Appendix: details for the record

**Code that was removed.** Four rules had no measurable effect, or a simpler one did at least as well: a separate NMS
threshold for detections from a single pass, the rule that boxes cut off by a tile give way to complete ones, the
optimal assignment of parts to birds, and a minimum fraction of a part that has to be inside its bird. `detector.rs`
became about a tenth shorter.

**Reused network outputs.** To save time, the variants share the stored outputs of the network. To check that this is
valid, we ran the actual program on 200 validation photos in each of the three modes. It always reported the same number
of birds. One photo had a different part in two of the modes, and one had a different box in one mode. On 260 other
photos, without tiles or close-ups, the only difference was one bird with a confidence of 0.50.

**The third judge.** The third judge had also evaluated the rules on the validation set. For that set, it had seen the
other two answers when it decided. For the test set it had not, but it had read the first two judges' written comments
on individual sheets, without the key or any results. A later reviewer, again the same model, checked 30 random answers
for the validation set and found none clearly wrong and 3 debatable.

**A correction after the test set was used.** The judges found birds in 15 photos that were supposed to have none. The
plan says to exclude such photos, but `score.py` had counted those birds as false positives. The numbers here include the
fix. It raised F1 for birds by up to 0.2 points for all rules, and lowered the number of false positives by up to 0.4 per
100 photos. No outcome changed.
