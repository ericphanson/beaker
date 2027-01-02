# Cutout evaluation

`beaker cutout` detects the birds in a photo, runs a segmentation model on a crop around each one, and applies a set of
hand-written rules to the resulting masks. This report evaluates those rules and the choice of model on photos with
outlines drawn or checked by people.

We changed the rules on a validation set, wrote down pass criteria, and then used a held-out test set. The questions and
criteria are in [PLAN.md](./PLAN.md), [OPENED.md](./OPENED.md) records each use of the test set, and
[reports/](./reports/) has the full tables. The results are from 26 December 2026, those for the
[small cutout model](#the-small-cutout-model) from 28 December, and those for [separate pieces](#small-separate-pieces) from 29 December.

## Summary

The main metric is the failure rate: the percentage of photos whose cutout would have to be redone by hand. A cutout
fails if at least one of these is true:

- More than 10% of the birds' area is missing.
- It includes parts of the background, and their area is more than 10% of the birds' area.
- One of the birds is mostly missing. We ignore birds that are less than a third as long as the largest one.

| Failure rate | Validation, 2,450 photos | Test, 1,347 photos |
|---|---|---|
| Before this evaluation (commit 94b289a) | 14.4% (12.9 to 16.1) | 24.9% (22.4 to 27.5) |
| **After** (commit a359466) | 13.3% (11.8 to 15.0) | **21.8% (19.4 to 24.3)** |
| Improvement, in percentage points | 1.1 (0.3 to 1.9) | 3.1 (2.0 to 4.3) |

The numbers in parentheses are 95% confidence intervals.

- **About one in five cutouts still fails**, and beaker cannot tell which ones. We tried to add a warning, but it did
  not meet our criteria.
- **The rules are simpler, and fewer cutouts fail.** Beaker now removes everything outside the detected box, and we
  dropped two rules that had no measurable effect.
- **Slightly more photos are missing a bird than before.** The overall improvement comes from leaving less of the
  background next to the birds.
- **Small birds and groups are the hardest.** Half of the cutouts fail if the largest bird is shorter than a tenth of
  the photo's longer side, and more than a third if there are several birds. Most missing birds were already missed by
  the detector.
- **BiRefNet_lite is much better than ISNet.** With ISNet, the failure rate on the test set is 16.1 points higher.
  [MODELS.md](./MODELS.md) compares about 30 other models on the validation set, and finds much smaller and faster ones.
- **Our own small model is better than BiRefNet_lite.** With a download of 2.6 MB, its failure rate is 5 points lower on new test
  photos ([details](#the-small-cutout-model)). Beaker has used it since 28 December 2026. The numbers in the other sections are
  from before that, with BiRefNet_lite.
- **Beaker now removes small separate pieces.** On new test photos, this halved the number of birds with loose pieces of background, and
  hardly any bird lost a visible part ([details](#small-separate-pieces)).
- **The color correction at soft edges failed its original criterion**, which was for very narrow edges. It is still
  better than both alternatives there.

## Data and labels

Both sets combine several public datasets. `files.parquet` lists the photos with checksums, and
[PLAN.md](./PLAN.md#photos) describes each source. The counts below exclude photos whose labels were rejected.

| Source | Validation | Test | Notes |
|---|---|---|---|
| Open Images V7 | 1,446 | 327 | one outlined bird per photo |
| COCONut, on COCO's unlabeled photos | 556 | 578 | several, small and overlapping birds |
| PASCAL VOC 2012 | 201 | 198 | ordinary photos of 500 pixels |
| COD10K | 145 | 145 | hidden birds, chosen to be hard |
| OVIS | 84 | 80 | video frames with birds in front of each other |
| EntitySeg and BIG | 18 | 19 | mostly landscapes with tiny birds, up to 6,000 pixels |
| **Photos with birds** | **2,450** | **1,347** | |
| Photos without birds, from COCO and Open Images | 1,253 | 1,120 | mostly people, rooms and streets |

The scripts call the validation set `dev`. The held-out test set consists of three parts, and this report uses only the
first, `sealed-1`, except for the [small cutout model](#the-small-cutout-model), whose two versions were tested on the
second and the third part, and for [separate pieces](#small-separate-pieces), which were tested on photos from other sources. Photos by the same photographer, or from the same video or series, are always in the same
set, if we know that they belong together. We found [one exception](#appendix-details-for-the-record) later.

The two sets do not have the same mix of sources, which explains most of the difference in their failure rates. The
validation set has many more photos from Open Images, which are easy. Within each source the failure rates are similar,
except for Open Images itself, with 3.4% on the validation set and 7.0% on the test set.

**Statistics.** Confidence intervals come from a bootstrap that resamples photographers and series instead of single
photos, and comparisons are paired by photo. Differences are in percentage points of photos.

**Checking the labels.** Two AI judges looked at the outlines independently, without seeing beaker's output. We left out
a photo if either of them rejected it: 209 of 999 on the validation set and 159 of 987 on the test set.

| | Validation | Test |
|---|---|---|
| Judges agree on whether to reject a photo | 968 of 999 (kappa 0.89) | 966 of 987 (kappa 0.91) |
| Same answer when a photo was shown twice | 98 to 100% | 98 to 100% |

We also mixed in control photos with known answers, and the judges got nearly all of them right. They wrongly rejected
one or two of the 16 good outlines. On the test set, they also accepted one of the 6 photos in which one bird had no
outline, and one of the 8 photos without any outline.

After the test, one AI judge looked at a random sample of 60 of the 289 test photos on which an earlier version of beaker
had failed. In 3 of them (5%; 1 to 14), the label was wrong. In the other 57, it was the cutout.

## Results

### Failure rate by kind of photo

Test set, commit a359466:

| | Photos | Failure rate |
|---|---|---|
| All | 1,347 | 21.8% (19.4 to 24.3) |
| Largest bird shorter than 10% of the photo's longer side | 190 | 50.0% (42.2 to 57.5) |
| 10 to 30% | 382 | 24.6% (19.6 to 29.5) |
| 30 to 60% | 416 | 15.1% (11.4 to 19.1) |
| 60% or more | 359 | 11.4% (8.4 to 14.9) |
| Two or more birds | 345 | 36.5% (30.5 to 42.6) |
| Something in front of the bird | 163 | 35.6% (25.5 to 45.8) |

**Missing birds.** A bird is mostly missing in 174 of the test photos, and in 127 of these the detector had not found
it. Compared with the version before this evaluation:

| | Validation | Test |
|---|---|---|
| Photos in which a bird is mostly missing | up from 169 to 200, +1.3 points (0.8 to 1.8) | up from 164 to 174, +0.7 points (0.3 to 1.2) |
| Photos in which more than 10% of the birds' area is missing | +1.1 points (0.7 to 1.6) | +0.6 points (0.1 to 1.0) |

**False positives.** In 18 of the 1,120 test photos without birds (1.6%; 0.9 to 2.4), beaker produces a cutout.

**Trimming.** `--trim` sometimes leaves too much space around the birds. The percentage of cutouts that are more than 20%
longer than they should be fell from 1.6% to 0.7% on the validation set.

### What changed

| | Before | After |
|---|---|---|
| Other objects that the model includes in the mask | removed if they are not connected to the bird and mostly outside its box | everything outside the box is removed |
| Opacity | contrast stretched, so that 5% became 0 and 95% became 100% | used as the model returns it |
| If no pixel reaches an opacity of 50% | the bird is left out, and if this applies to the whole photo, there is no cutout | only the check for the whole photo remains, and the `peak` field was removed |
| `bounds` and `--trim` use pixels with an opacity of at least | 10% | 50% |

### Ablation of the rules

Each row compares one of beaker's rules with an alternative. Unless the row says otherwise, the numbers show how much
higher the failure rate is with the alternative, in percentage points. A positive number means that beaker's rule is
better. "Passed" and "failed" refer to the criteria that we had set in the plan before we used the test set. In most rows,
a rule passes if the difference is significant and at least as large as the plan requires.

We measured these comparisons on an earlier version called `after`, and did not repeat them for commit a359466. Only the
first row is about that commit. The results for colors, rejected alternatives and constants below also come from `after`,
or from the version before this evaluation. Both use the old rules of the detector. The [differences between the
versions](#evaluated-versions) are small.

| Rule | Alternative | Validation | Test | Outcome |
|---|---|---|---|---|
| Commit a359466 as a whole | version before this evaluation | 1.1 (0.3 to 1.9) | 3.1 (2.0 to 4.3) | still better |
| `after` as a whole | version before this evaluation | 1.5 (0.8 to 2.2) | 3.4 (2.4 to 4.5) | passed |
| Remove everything outside the box | keep everything that the model finds | 1.9 (1.2 to 2.7) | 4.0 (3.0 to 5.2) | passed |
| | only remove separate pieces, as before | 1.6 (0.9 to 2.3) | 3.3 (2.3 to 4.4) | passed |
| Crop the photo with a margin of 25% around each bird | no margin | 1.9 (1.0 to 2.8) | 3.1 (1.7 to 4.6) | passed |
| | run the model on the whole photo (`--any-subject`) | 8.6 (7.1 to 10.2) | 15.7 (13.4 to 18.3) | passed |
| Run the model once per bird (only photos with two or more birds) | run it once for all birds | 17.1 (11.6 to 22.9) | 21.2 (15.9 to 26.9) | passed |
| Use the maximum opacity where crops overlap (only photos in which another bird is nearby) | use the mean | 12.3 (7.3 to 17.6) | 15.2 (9.9 to 20.5) | passed |
| Use the opacity as the model returns it | stretch the contrast, which is meant to remove haze. The numbers are the change in the percentage of photos with a hazy background | -0.1 (-0.3 to 0.0) | -0.2 (-0.5 to 0.0) | passed, since stretching the contrast had to reduce this by at least 5 points to be worth it |
| Compute `bounds` from pixels with an opacity of at least 50% | at least 10%. The numbers show how much higher the percentage of trimming errors is | 0.4 (0.2 to 0.7) | 0.2 (-0.2 to 0.6) | passed. With 50%, 1 of 1,058 cutouts is trimmed too tightly |
| Keep a bird even if none of its pixels reaches an opacity of 50% | leave it out. The numbers show how many of the false detections this removes | 0 of 52 | 0 of 22 | undecided, since the plan requires at least 30 false detections |
| BiRefNet_lite | ISNet | 12.5 (10.9 to 14.0) | 16.1 (13.7 to 18.5) | passed |

The 50% check for single birds did not cause any failures either. Since it made no difference, we removed it.

**Color correction.** At a soft edge, the colors of a photo are a mix of bird and background, so beaker estimates the
color of the bird alone. We tested this on birds with precise outlines, by creating artificial edges whose true colors
are known. The numbers show how much lower the color error is with beaker's estimate:

| Edge width | Alternative | Validation | Test | Outcome |
|---|---|---|---|---|
| 1 pixel | the photo's own colors | 14% (12 to 17) | 13% (10 to 16) | **failed** (criterion: at least 25%) |
| | the color of the nearest opaque pixel | 18% (14 to 22) | 20% (16 to 24) | better |
| 4, 8 and 16 pixels | the photo's own colors | 50, 46 and 38% | 48, 44 and 36% | passed (criterion: at least 25%) |
| | the color of the nearest opaque pixel | 25, 29 and 30% | 29, 33 and 34% | passed |

Our original criterion only covered edges that are 1 pixel wide, which we created by shrinking photos to a quarter of
their size, and the color estimate failed it. We kept the estimate anyway, because it is still better than both
alternatives. We added the tests with wider edges after this failure, and chose their criterion when we already knew the
results on the validation set. The test set confirms these results, but they are weaker evidence than the others.

### Alternatives we rejected

We dropped two ideas based on the validation set and did not test them further:

- **BiRefNet_lite with an input of 1,024 pixels.** The failure rate is 0.6 points higher (-0.2 to 1.3), and it takes 1.5
  to 1.7 times as long.
- **A warning if a detected box is mostly transparent.** Our criteria were that it finds at least half of the missing
  birds, and that beaker shows it for at most 1% of the good photos. With a limit of 10% opacity, it only finds 38% of the
  missing birds. With 15%, it finds 55%, but beaker also shows it for 1.5% of the good photos.

### Quantizing the model to 8 bits

After the ablations, we switched to a version of the model with 8-bit weights, which halves the download. On the
validation set, its failure rate is 0.1 points lower (-0.3 to 0.0; [table](./reports/dev-8-bit.md)). For comparison,
running the same model twice gives a difference of 0.0 (0.0 to 0.1), since GPU results vary slightly from run to run.
We did not use a new part of the test set for this, since no rule changed. The results for commit a359466 include it.

### Ablation of the constants

On the validation set, we halved and doubled each constant:

- **Margin around the bird.** Margins of 12% (0.2 points more failures; -0.4 to 0.7) and 50% (0.0; -0.6 to 0.7) work as
  well as 25%. Only having no margin is worse.
- **Extra space around the box.** Keeping things that are slightly outside the box makes the results worse. A border of
  5% of the box's longer side adds 0.7 points of failures (0.3 to 1.1), and 15% adds 1.7 (1.0 to 2.4).
- **Color estimate.** It averages over blocks of 8 pixels, 5 blocks in each direction. Blocks of 4 or 16 pixels, or 2 or
  10 blocks, change the error by at most 4%. A second estimate uses pixels up to 4 pixels away. With 2 pixels, the error
  is 9% lower on edges of 1 pixel, unchanged on 4, and 7% and 5% higher on 8 and 16. Since most edges are 2 to 3 pixels
  wide, 2 may be the better value. This should be tested on the next part of the test set.
- **Contrast stretching and the 50% check.** No value of either changed the outcome for more than 1 photo.

<a id="which-program-this-is"></a>

### Evaluated versions

An earlier edition of this report gave the results of a version called `after`. It used the detector's old rules and
unquantized weights, and did not yet have the repair for birds that are [cut off by the photo's edge](#limitations). We
then measured commit a359466, which has all three changes, on both sets. No rule was chosen or changed based on that.

| Failure rate | Validation, 2,450 photos | Test, 1,347 photos |
|---|---|---|
| Before this evaluation (94b289a) | 14.4% (12.9 to 16.1) | 24.9% (22.4 to 27.5) |
| `after`, as first published | 12.9% (11.4 to 14.5) | 21.5% (19.1 to 24.0) |
| Just before the detector's new rules (eeea560) | 12.8% (11.3 to 14.3) | 21.5% (19.2 to 24.0) |
| **With the detector's new rules (a359466)** | 13.3% (11.8 to 15.0) | 21.8% (19.4 to 24.3) |
| a359466 compared with `after`, in points | +0.4 (0.0 to 0.8) | +0.3 (-0.1 to 0.8) |
| a359466 compared with eeea560, in points | +0.6 (0.2 to 0.9) | +0.2 (-0.1 to 0.6) |

**The published results still hold.** Before measuring, we had decided that they would hold if the whole confidence
interval of the difference was within 1 point.

**The detector's [new rules](../../detector/evaluation/RESULTS.md) make cutouts slightly worse.** The effect is only significant on
the validation set. In the two sets together, 21 more photos fail and 4 no longer do.

- In 20 of the 21 photos, a bird or part of one is now missing because the detector's threshold went up from 0.46 to
  0.5. In 15 of them, that bird is small, hidden or behind others. In the other 5 it is easy to see: the head of an
  ostrich, a finch, a frogmouth, a dead bird on the ground, and a black and white bird in a bare tree. In the last
  photo, the boxes of two hawks overlap by more than half, and beaker now treats them as one bird.
- In the 4 photos that no longer fail, the old rules had also cut out something else, such as a lamp or a stone, with a
  confidence below 0.5.
- On the validation set, the failure rate went up by 1.8 points in photos with two or more birds (0.3 to 3.9) and by
  1.3 points on COCONut (0.2 to 2.5). These are 99% intervals. For a cutout rule, the plan would count this as a failure
  in a subgroup. The test set does not confirm it, with 0.3 (-0.9 to 1.7) and 0.3 (-0.5 to 1.2).
- In return, beaker produces fewer cutouts for photos without birds. The number went down from 22 to 18 of 1,120 photos on
  the test set, and from 50 to 42 of 1,253 on the validation set.

The number of photos in which a bird is mostly missing was 182 with `after` on the validation set and 166 on the test
set. It is now 200 and 174.

The full tables are in [sealed-1-merged.md](./reports/sealed-1-merged.md) for the test set and
[dev-merged.md](./reports/dev-merged.md) for the validation set. They call the version before this evaluation `base`,
commit eeea560 `unmerged` and commit a359466 `merged`. In all tables, failed cutouts are called `spoiled`.

## The small cutout model

BiRefNet_lite is too large and too slow for phones, and for browsers without WebGPU. We trained two small networks on birds
([models/cutout/training/](../training/README.md)) and compared them with BiRefNet_lite, ISNet, and EdgeTAM, the best small model in
[MODELS.md](./MODELS.md). For this we opened the second part of the test set, `sealed-2`, which nobody had used before. The questions
and criteria were written down first ([PLAN-small-model.md](./PLAN-small-model.md)).

**Beaker now uses the new model with an input of 768 pixels everywhere:** in browsers, on phones and in the command. Its
failure rate is 5 points lower than that of BiRefNet_lite and half that of ISNet. Its edges are about as good as those of
BiRefNet_lite, it is a download of 2.6 MB instead of 46 MB, and it takes 0.07 s per bird in WebAssembly with four threads.
`cutout --any-subject` still uses BiRefNet_lite, because the new model only knows birds and needs a bounding box.

Test set, 1,340 photos with birds:

| | New, 768 pixels | New, 512 pixels | EdgeTAM | BiRefNet_lite | ISNet |
|---|---|---|---|---|---|
| **Failure rate** | **20.0% (17.6 to 22.5)** | 20.2% (17.8 to 22.8) | 22.6% (20.1 to 25.3) | 25.1% (22.4 to 27.9) | 40.4% (37.5 to 43.6) |
| Only the 1,182 photos in which the detector found all birds | 9.3% (7.6 to 11.0) | 9.6% (7.8 to 11.3) | 12.3% (10.3 to 14.3) | 15.1% (12.8 to 17.3) | 32.5% (29.6 to 35.4) |
| Two or more birds, 358 photos | 37.4% | 38.5% | 38.5% | 48.9% | 75.4% |
| With a limit of 5% instead of 10% | 25.3% | 27.9% | 30.4% | 32.0% | 48.4% |
| With a limit of 20% | 16.4% | 17.1% | 17.8% | 21.0% | 33.7% |
| Hazy background | 1.1% (0.6 to 1.7) | 1.4% (0.8 to 2.1) | 4.2% (3.1 to 5.4) | 0.6% (0.1 to 1.3) | 14.5% (12.5 to 16.7) |
| Download | 2.6 MB | 1.9 MB | 9.8 MB | 46 MB | 179 MB |
| Time per bird in WebAssembly, 4 threads / 1 thread | 0.07 / 0.18 s | 0.03 / 0.07 s | 0.15 / 0.34 s | 2.9 / 9.4 s | 2.2 / 8.3 s |
| WebAssembly memory | 87 MB | 50 MB | 0.15 GB | 1.6 GB | 0.8 GB |

Times and memory were not measured on the test set. Those for the new models are without preparing the photo or writing the result, and
come from a different machine than the others ([models/cutout/training/](../training/README.md)).

The 768-pixel model compared with each of the others, photo by photo. Negative numbers and ratios below 1 are in its favor:

| Compared with | Failure rate, in points | Hazy background, in points | Error at soft edges, ratio |
|---|---|---|---|
| New, 512 pixels | -0.2 (-1.1 to 0.7) | -0.2 (-0.8 to 0.4) | 0.92 (0.87 to 0.96) |
| EdgeTAM | -2.6 (-3.9 to -1.3) | -3.1 (-4.1 to -2.1) | 0.77 (0.72 to 0.82) |
| BiRefNet_lite | -5.1 (-6.8 to -3.3) | 0.5 (-0.2 to 1.2) | 0.95 (0.87 to 1.04) |
| ISNet | -20.4 (-22.7 to -18.2) | -13.4 (-15.5 to -11.4) | 0.64 (0.57 to 0.72) |

Both new models meet all criteria. Compared with ISNet, their failure rates are lower in all 17 subgroups with 100 photos or more, and
all the 99% intervals exclude 0.

**Looking at the cutouts.** We placed 80 random birds next to each other on light, dark and red backgrounds at the size of a collage, with
the five models in random order and without names, and an AI judge ranked them before any result was known:

| | New, 768 pixels | New, 512 pixels | EdgeTAM | BiRefNet_lite | ISNet |
|---|---|---|---|---|---|
| Mean rank, 1 to 5 | 2.4 | 2.8 | 3.9 | 2.3 | 3.6 |
| No visible defect | 63 | 56 | 23 | 64 | 28 |
| A leg, a beak, a tail or another part is missing | 8 | 9 | 25 | 11 | 17 |
| Background is left | 6 | 12 | 12 | 5 | 14 |
| Partly transparent, or haze around the bird | 0 | 1 | 0 | 0 | 33 |
| Pale rim or jagged edge | 4 | 2 | 30 | 0 | 0 |
| The 768-pixel model is better / as good / worse | | 31 / 37 / 12 | 58 / 14 / 8 | 19 / 39 / 22 | 49 / 20 / 11 |

The two new models fail equally often, but the cutouts of the larger one are cleaner: toes and beaks are complete more often, and less
of the perch is left. The difference to the 512-pixel model is 24 points of the photos (9 to 39), which is why we chose the
larger one, as the plan requires. The judge couldn't tell the new models apart, but may have recognized EdgeTAM by its jagged edges and
ISNet by its haze.

**What still fails.** We looked at 60 random failures of the 512-pixel model. In 41 of them the detector missed a bird, or took a
reflection or a garden gnome for one. In 9 the label is wrong or incomplete, and in 10 the cutout model made the mistake, mostly in
flocks of birds that overlap. Of the 268 failures of the 768-pixel model, 158 are photos in which the detector missed a bird. Some of these
birds are large and easy to see, such as a barn owl in its hole. The detector's confidence for it is 0.46, and the threshold is 0.5.

**Limits of this test:**

- One AI judge checked the labels, and not two as for `sealed-1`. On `sealed-1`, the failure rate is about 1 point higher with only one of
  the judges. We left out 152 of the 758 photos, and the judge answered
  48 of 49 control questions correctly.
- A script made the cutouts with the steps of the program, because beaker could not pass the bounding box to a model then.
  The program itself was only run on the validation set, once it could. There, 11.1% of its cutouts fail (9.7 to 12.6%), as
  many as with the script.
- The photos without birds were not used. Whether beaker finds a bird in them depends on the detector and not on the cutout model.
- We haven't timed the model on a phone yet.

The complete tables are in [reports/sealed-2.md](./reports/sealed-2.md), and the ranking of the 80 cutouts is in
[labels/sealed-2-look.csv](./labels/sealed-2-look.csv).

### Legs, beaks and tails

A leg is less than 10% of a bird's area, so the failure rate doesn't show whether a cutout has lost one. In the photo at the top of the main
README, the 768-pixel model removes most of one leg of a walking magpie, which ISNet and BiRefNet_lite keep. We wanted to know whether this
happens often, and measured the thin parts of all birds in the validation photos with [thin.py](./thin.py).

A thin part is narrower than 4% of the bird's length and stands out from the body. It is lost if less than half of its pixels are in the
cutout. Only parts of at least 8% of the bird's length are counted as lost or added. The table covers birds of 150 pixels or more that
the detector found. We looked at 100 outlines, and those of Open Images and COCONut include legs, beaks and toes.

| | New, 768 pixels | New, 512 pixels | Detector's features | BiRefNet_lite | ISNet |
|---|---|---|---|---|---|
| Thin pixels kept, mean of 1,561 birds | 79.0% | 74.7% | 80.0% | 79.4% | 73.3% |
| Birds that lost a thin part, of 1,005 | **25.3%** | 31.3% | 25.3% | 25.9% | 34.9% |
| Birds that lost one in the lowest third, mostly legs, of 815 | **25.6%** | 32.0% | 24.8% | 27.0% | 35.3% |
| Birds with a thin piece of background, of 2,157 | 5.2% | 5.6% | 3.1% | 4.2% | 8.0% |

**The new model loses legs less often than ISNet**, by 9.7 points (6.7 to 12.6), and about as often as BiRefNet_lite. ISNet also misses
whole birds more often, but this doesn't explain the difference: where both models have found the bird, the new model loses a leg of 22.4%
of the birds and ISNet of 30.7%. In 93 of these birds only ISNet loses a leg, and in 34 only the new model does. The magpie is one of the
rarer cases.

All models still lose many legs and toes. In the cutouts that we looked at, these often grip a branch or are as dark as the ground.

### A second version that loses fewer legs

We trained the 768-pixel model further to keep more legs ([models/cutout/training/](../training/README.md#version-2-fewer-lost-legs)) and
compared both versions on the last part of the test set, sealed-3, with criteria that were set before
([PLAN-legs.md](./PLAN-legs.md)). **The second version loses fewer legs, but missed two of the four criteria by a small margin, so beaker
keeps the first one.**

Test set, 1,338 photos with birds:

| | Version 1 | Version 2 | BiRefNet_lite | ISNet |
|---|---|---|---|---|
| Birds that lost a leg, of 335 | 25.1% | **22.4%** | 32.5% | 34.6% |
| Birds that lost any thin part, of 435 | 25.3% | 23.2% | 31.5% | 33.1% |
| Thin pixels kept, mean of 701 birds | 79.2% | 81.7% | 75.5% | 70.6% |
| Birds with a thin piece of background, of 1,037 | 4.1% | 4.9% | 4.8% | 7.3% |
| **Failure rate** | **17.4% (15.2 to 19.8)** | 17.9% (15.6 to 20.2) | 23.4% (20.9 to 26.0) | 38.6% (35.7 to 41.4) |
| Only the 1,202 photos in which the detector found all birds | 8.1% (6.4 to 9.9) | 8.6% (6.9 to 10.3) | 14.8% (12.7 to 17.0) | 31.8% (28.9 to 34.5) |
| Hazy background | 0.8% | 0.7% | 0.4% | 11.5% |

| Criterion | Version 2 minus version 1, in points | |
|---|---|---|
| Lost legs: the whole interval is below 0 | -2.7 (-5.0 to -0.6) | passed |
| Failure rate: the upper end is at most 1 | 0.4 (-0.1 to 1.12) | **failed** |
| Hazy photos: the upper end is at most 1.5 | -0.1 (-0.6 to 0.4) | passed |
| Thin pieces of background: the upper end is at most 2 | 0.9 (-0.4 to 2.05) | **failed** |

- **Legs:** the gain is about half of that on the validation photos (5.2 points), which we had also used to choose the second version.
- **Failures:** only the second version fails in 12 photos, and only the first in 6. The second one more often leaves a lot of background.
  The difference isn't significant, but the test can't rule out that it is larger than what we had decided to accept.
- **The first version compared with the older models:** on these photos, too, it fails less often than BiRefNet_lite, by 6.0 points
  (4.4 to 7.6), and than ISNet, by 21.2 points (18.9 to 23.6). It also loses fewer legs, by 7.5 points (3.1 to 11.9) and 9.6 points
  (4.4 to 15.0).

**Looking at the cutouts.** An AI judge ranked the cutouts of 60 photos before the opening, 30 of them with thin legs, without knowing
which model had made them:

| | Version 1 | Version 2 | BiRefNet_lite | ISNet |
|---|---|---|---|---|
| Mean rank, 1 to 4 | 2.3 | 2.1 | 2.3 | 3.3 |
| No visible defect | 39 | 45 | 41 | 19 |
| A leg, a beak, a tail or another part is missing | 8 | 2 | 9 | 15 |
| Background is left | 13 | 13 | 11 | 15 |
| Version 2 is better / as good / worse | 14 / 41 / 5 | | 18 / 28 / 14 | 40 / 16 / 4 |

The second version looked better than the first in more photos than it looked worse, by 15 points (2 to 28). This couldn't make up for a
failed criterion: the ranking could only have ruled out a version that looks worse.

The complete tables are in [reports/sealed-3.md](./reports/sealed-3.md), and the ranking is in
[labels/sealed-3-look.csv](./labels/sealed-3-look.csv). All three parts of the test set have now been used. For later questions, there is a
fourth part with photos from other sources ([PLAN-pieces.md](./PLAN-pieces.md#the-test-photos-sealed-4)).

## Small separate pieces

Beaker 0.7.0 kept all separate pieces inside the bounding box, while collages removed those with less than 3% of the bird's area and increased
the contrast of the mask. Now both use the same rule, which removes pieces with less than 0.5% of the area of the largest one. **It passed all
criteria on new test photos** ([PLAN-pieces.md](./PLAN-pieces.md)).

The test photos (`sealed-4`) come from [two sources](./PLAN-pieces.md#the-test-photos-sealed-4) that we had not used before. We left out 105 of
1,137 photos, most of which show statues, toys or other animals instead of birds. The table covers the 2,121 birds in 1,019 photos that are at
least 32 pixels long and that the detector found:

| | Remove nothing | Below 0.5% (new) | Old rule for collages |
|---|---|---|---|
| Have a loose piece of background, at least 0.1% of the bird | 7.8% | **3.8%** | 3.7% |
| Have a loose piece of background, at least 1% of the bird | 2.3% | 2.3% | 1.7% |
| Lost a part of at least 0.1% | – | 4.6% | 24.9% |
| Lost a part of at least 0.3% | – | 1.0% | 6.6% |
| Lost a part of at least 1%, such as a foot or the end of the tail | – | **0.1%** | 1.3% |
| Lost a thin part, of 450 birds | 30.9% | 33.1% | 35.1% |
| Hazy, of 1,027 photos | 1.1% | 0.9% | 0.1% |
| Failure rate, of 1,032 photos | 10.6% | 10.7% | 10.9% |

| Criterion | Difference in points | |
|---|---|---|
| Loose background: the whole interval is below -1 | -4.0 (-5.0 to -3.2) | passed |
| Lost at least 1%: the upper end is at most 0.75 | 0.1 (0.0 to 0.3) | passed |
| Lost at least 0.3%: the upper end is at most 2.5 | 1.0 (0.6 to 1.5) | passed |
| Lost a thin part: the upper end is at most 5 | 2.2 (1.0 to 3.7) | passed |
| Failure rate: the upper end is at most 0.5 | 0.1 (0.0 to 0.3) | passed |
| Lost at least 1%, compared with the old rule: the whole interval is below 0 | -1.1 (-1.7 to -0.7) | passed |
| Loose background, compared with the old rule: the upper end is at most 2 | 0.1 (-0.6 to 0.8) | passed |
| The cutouts look better more often than worse | 55 (38 to 72) | passed |
| The failure rate is not higher in any subgroup of at least 100 photos | at most 0.3 (0.0 to 1.1) | passed |

The results on the validation photos were similar: loose background fell from 9.0% to 4.6% of the birds, and 1.5% lost a part of at least 0.3%.

- **What gets lost:** three birds lost at least 1%. All of them are mostly hidden behind another bird. Of the 21 birds that lost at least
  0.3%, the most visible losses are a foot of a goldfinch and what the model had found of a crane's leg behind a fence.
- **Failures:** only one cutout fails because of the rule. It shows a black grouse behind branches, which was just below the limit before.
- **Looking at the cutouts:** an AI judge compared 60 random birds for which the two versions differ, without knowing which was which. The new
  version looked better for 38 birds and worse for 5, and 17 looked the same. Since the new version has fewer pieces, one can often guess which
  one it is, so this comparison isn't completely blind.
- **Collages:** the new rule keeps more of the birds than the old one, but this is hard to see. Of 30 birds, 26 looked the same, 2 better and
  2 worse. The haze that the old rule removed is back in about 1% of the photos. The number of birds that collages leave out because something
  in front of them has torn the cutout hardly changes (29 instead of 28 of 791).
- **Single birds and groups:** loose background fell by 8.2 points (6.4 to 10.2) in photos with one bird, but only by 1.7 points (1.0 to 2.5)
  in those with several.
- **The limit:** with half of it, loose background would only fall by 2.5 points. With twice as much, it would fall by 5.1 points, but 3.2%
  of the birds would lose a part of at least 0.3%.
- **What the rule can't do:** larger pieces of background remain, because pieces between 0.5% and 3% are more often a part of the bird than
  background, and we found no reliable way to tell them apart.

The complete tables are in [reports/sealed-4.md](./reports/sealed-4.md), and the comparison of the 60 birds is in
[labels/sealed-4-look.csv](./labels/sealed-4-look.csv).

## Limitations

- **Things that touch the bird** inside its box are not removed, such as a branch, a cage or a face.
- **Parts of the bird outside the box**, such as toes or a tail, are cut off in a straight line. This rule increased the
  percentage of photos in which more than 10% of the birds' area is missing by 0.3 points (0.1 to 0.6). We measured this
  with `after`, before the detector's new rules.
- **Birds that are cut off by the photo's edge** used to lack a strip along that edge, because detected boxes often end
  a few pixels before it. Beaker now extends these boxes to the edge. The number of affected photos went down from 96 to
  10 of 431 on the validation set, and from 30 to 2 of 197 on the test set, without any new failures. We added this after
  the test set had been used, so the evidence is weaker
  ([details](./OPENED.md#a-repair-after-sealed-1)). It is included in commit a359466, but not in `after`.
- **The photos without birds show people, rooms and streets**, not empty branches, so the false positive rate may be
  higher for typical bird photos.
- **The AI judges may share errors**, since they are the same kind of model. They did not check the outlines from VOC
  and Open Images.
- **The color correction was only tested on artificial edges.** If a bird is much larger than the model's input of
  768 pixels, edges are 8 to 11 pixels wide. There are only 7 such photos in each set.
- **Not tested:**
  - photos taken at night or with phones, because we found none with outlines;
  - how the box rule affects `collage` as a whole. It assumes that a bird ending in a straight line was cut off by the photo.
    A rule that finds birds cut off by their box
    [found too few of them](../../../evaluation/collage/RESULTS.md#birds-that-go-on-beyond-their-box);
  - the 5% margin that `--trim` leaves around the bird, and the 10% opacity from which `collage` crops its birds.

## Reproducing the results

The photos are not in this repository. `fetch.py` downloads them to a directory `DATA` and verifies them.

```sh
cd models/cutout/evaluation
uv run --with-requirements fetch.py python -I fetch.py DATA

# Cut out all validation photos with a build of beaker, compare them with the outlines, and summarize
uv run --with-requirements score.py python -I score.py --data DATA run NAME dev --beaker BEAKER
uv run --with-requirements score.py python -I score.py --data DATA measure NAME dev
uv run --with-requirements score.py python -I score.py --data DATA report dev NAME

# Legs, beaks and tails, from the saved masks of evaluate.py in models/cutout/training/ (DATA/runs/NAME/dev/masks)
uv run thin.py measure --data DATA --boxes BOXES.jsonl NAME
uv run thin.py report --data DATA NAME OTHER

# Agreement between the judges. This rewrites checks/dev.csv, the list of rejected photos
uv run --with-requirements sheets.py python -I sheets.py --data DATA grade dev labels/dev-A.csv labels/dev-B.csv
```

`variants.txt` lists the variants, which need a build of commit 94b289a with `variants.patch`. We ran them on a rented
GPU with `gpu.sh`. For a part of the test set, `score.py report` needs `--open "QUESTION"` and adds a line to
`OPENED.md`.

## Appendix: details for the record

**Uses of the test set.** For the ablations, `sealed-1` was used once, after the program and the criteria had been
fixed. `OPENED.md` lists two more uses. One counted the false detections again, after a judge had found birds in 6 of
the photos without birds. The other measured commit a359466.

**The 50% check for single birds.** With `after`, 2 of the 52 false detections on the validation set result in an empty
cutout. This has nothing to do with the check: no pixel in these photos reaches 50% opacity, so every variant leaves
them empty.

**Food.** Open Images labels some roast and raw poultry as birds, and we did not have its outlines checked. Beaker
detects none of them, so 4 photos in the validation set and 5 in the test set count as failures although they should not
be in the data ([fowl.txt](./fowl.txt)). Without them, 288 of 1,342 test photos fail (21.5%). For birds that take up at
least 60% of the photo, the failure rate goes down from 11.4% to 10.2% (36 of 354). Leaving these photos out would only
change the comparison with running the model on the whole photo, in favor of beaker's approach. All other variants miss
these photos as well.

**One video is in both sets.** The OVIS clips 18ad3117 (validation) and 5d518b42 (test) show the same herd of zebras
with a small bird above it, with 4 frames each. All variants fail on the 4 test frames. Without them, 289 of
1,343 photos fail (21.5%). [OPENED.md](./OPENED.md) lists what to leave out of the remaining parts.
