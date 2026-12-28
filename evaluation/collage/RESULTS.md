# Which birds a collage leaves out: results

`beaker collage` and the Collages page of the GUI leave out birds that are cut off, torn into pieces, blurred, too small, or without a
head. The limits were set by eye. Two AI judges looked at 618 birds and decided for each whether they would keep it in a collage. We
wrote down pass criteria, chose new limits on a validation set, and used the test set once. The questions and criteria are in
[PLAN.md](PLAN.md), [OPENED.md](OPENED.md) records the use of the test set, and [results/](results/) has the full tables. The results
are from 28 December 2026.

## Summary

- **The rules are much better than none.** For every 100 birds in ordinary photos, somebody has to put back or take out 12. Without the
  rules, it would be 28.
- **In ordinary photos, they rarely leave out a good bird**: 7% of those that the judges want. But they keep 31% of the birds that the
  judges don't want. Most of these are blurry, or behind branches that don't tear them apart.
- **In the other photos, it is the other way round**: they leave out 25% of the good birds and keep only 7% of the bad ones. These
  photos come from general datasets such as COCO, and most are smaller: the longer side has 759 pixels in the median, compared to 2,048.
- **Every rule is right more often than not.** The most reliable ones are those for torn birds and for birds without a head.
- **The new limits did not pass, so beaker keeps the old ones.** They needed fewer corrections on both sets, but in ordinary photos the
  test was too small to rule out chance.

## Test

There were 171 birds in ordinary photos, one per photographer, and 136 in other photos. Intervals are 95%, and all rates are weighted,
so that they apply to all photos of the pool.

| Ordinary photos | Birds left out | Wanted birds lost | Unwanted birds let in | Corrections per 100 birds |
|---|---|---|---|---|
| **Today's rules** | 30% | 6.8% (3.9 to 10.0) | 31% (19 to 41) | **11.9 (7.6 to 16.6)** |
| New limits | 27% | 3.7% (1.0 to 7.2) | 27% (16 to 38) | 9.5 (5.5 to 13.8) |
| No rules | 0% | 0% | 100% | 27.7 (23.0 to 32.6) |

| Other photos | Birds left out | Wanted birds lost | Unwanted birds let in | Corrections per 100 birds |
|---|---|---|---|---|
| **Today's rules** | 56% | 25% (14 to 35) | 7% (3 to 12) | **14.0 (8.2 to 20.2)** |
| New limits | 49% | 12% (3 to 21) | 12% (5 to 21) | 10.2 (5.2 to 15.9) |
| No rules | 0% | 0% | 100% | 40.3 (33.8 to 46.8) |

These numbers are for the layout `ring`. In `packed`, the default, birds that are cut off can stand at the edge of the picture. There,
today's rules need 11.1 corrections (7.0 to 15.6) in ordinary photos.

| # | Question | Result | |
|---|---|---|---|
| 1 | Are the rules better than none? | 15.7 fewer corrections (12.1 to 19.3) | passed |
| 2 | Do they lose at most 10% of the wanted birds, and the upper end of the interval is at most 15%? | 6.8% (3.9 to 10.0) | passed |
| 3 | Are more than half of the birds that each rule leaves out unwanted? | yes, see below | passed |
| 4 | Are the new limits better than today's? | 2.5 fewer corrections (5.5 fewer to 0.4 more) | **not passed** |

Questions 1 to 3 are about today's rules, because question 4 did not pass.

### Rule by rule

Today's rules on the test birds of all photos. Many birds have several flaws, so the last column shows what each rule adds to the others.

| Rule | Birds | Unwanted | Wanted | Corrections without the rule |
|---|---|---|---|---|
| Torn | 32 | 83% (66 to 97) | 0% | +4.8 (+3.4 to +6.2) |
| No head | 36 | 88% (76 to 98) | 7% (0 to 17) | +3.6 (+2.0 to +5.3) |
| Blurred | 40 | 71% (54 to 87) | 7% (2 to 15) | 0.0 (-0.5 to +0.4) |
| Too small | 73 | 65% (54 to 76) | 20% (10 to 30) | -0.5 (-2.8 to +1.8) |
| Cut off | 82 | 65% (54 to 75) | 17% (8 to 26) | +1.3 (-0.7 to +3.2) |

The rest of the birds are disputed. In ordinary photos alone, the last three rules are right only about half the time (47% to 53%), and
switching off any one of them makes no measurable difference.

Of the birds that the judges don't want, beaker leaves out these:

| Reason given by a judge | Birds | Left out |
|---|---|---|
| Too small | 40 | 97% (89 to 100) |
| Hidden | 43 | 77% (66 to 89) |
| Blurred | 25 | 52% (34 to 76) |
| Cut off | 8 | 8 of 8 |
| No bird, such as a statue or a dead bird | 11 | 10 of 11 |
| Bad cutout | 6 | 5 of 6 |

Beaker has no rule for bad cutouts, statues and dead birds. Those that it left out had another flaw as well.

## The new limits

On the validation set, beaker's mistakes had clear causes:

- It left out small birds that were sharp. The judges wanted most of them.
- It took the waterline of swimming birds for a straight cut.
- It left out birds of which only the end of the tail was missing.
- It kept blurry birds, and those that were in several pieces behind twigs.

So we changed the limits as [described in the plan](PLAN.md#chosen-on-dev). On the validation set, this reduced the corrections in
ordinary photos from 15.3 to 12.4, and on the test set from 11.9 to 9.5. For all photos together, the difference on the test set is
-3.0 (-5.9 to -0.2). But ordinary photos decide, and there the interval includes 0. According to the plan, today's limits stay in this
case.

The new limits are the best candidate for another test. If the difference is as large as it seems, it would take about 500 birds in
ordinary photos to confirm it. The pool has 1,754 photos in the test part whose birds nobody has judged. Commit 8d613e3 has the code.

## Agreement of the judges

| | Same answer | Kappa |
|---|---|---|
| Keep, unsure or leave out | 91% | 0.86 |
| Leave out or not | 95% | 0.89 |

Of the 618 birds, 270 are wanted, 230 unwanted and 118 disputed. The judges mostly disagree on whether a bird is good enough or a
borderline case. They never gave opposite answers, that is, keep and leave out. The most common reason for doubt is that something hides
a part of the bird, for example a branch that separates the tail from the rest.

**These numbers overstate how well two people would agree.** Both judges are copies of the same model with the same instructions. They
worked separately, in opposite order, and their logs show that neither opened the other's answers. But they share the same taste. Both
also gave the same answer to all 40 birds that came up twice. That says little, because they noticed the repetitions.

## Limitations

- We don't know whether people would decide like the judges. Somebody who photographs birds for fun may well want a small or blurry
  photo of a rare bird.
- The ordinary photos come from iNaturalist, where photos have at most 2,048 pixels on the longer side and many are blurry. The rules
  compare a bird with the others in the collage, so they may work differently for photos from a good camera.
- The usual size and sharpness are medians of the collage, so the same bird can be left out of one collage and not of another. We tested
  collages of 24 birds only.
- With 307 test birds, differences of less than about 3 corrections per 100 birds can't be detected.
- We tested each bird by itself. The command keeps birds together that overlap in the photo.
