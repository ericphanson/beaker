# Which birds a collage leaves out: results

`beaker collage` and the Collages page of the GUI leave out birds that are cut off, torn into pieces, blurred, too small, or without a
head. The limits were set by eye. Two AI judges looked at 618 birds and decided for each whether they would keep it in a collage. We
wrote down pass criteria, chose new limits on a validation set, and used the test set once. The questions and criteria are in
[PLAN.md](PLAN.md), [OPENED.md](OPENED.md) records the use of the test set, and [results/](results/) has the full tables. The results
are from 28 December 2026.

A second test, [choosing one bird of each species](#choosing-one-bird-of-each-species), asked which of several birds a collage should
show, and whether stricter rules for birds with missing parts are better. They did not pass, so the limits are still the same.

Three smaller tests are about [eyes in prints](#eyes-in-prints), and one about
[birds that show neither eye nor bill](#birds-that-show-neither-eye-nor-bill).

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

# Choosing one bird of each species

If there are several photos of a species, a collage can show one in which no part of the bird is missing. Today, beaker takes the best
bird by the standard of `beaker cull`, and leaves the species out if that bird is cut off or partly hidden. We tested a new choice, which
tries up to four birds, together with stricter rules for missing parts. The photos were new: 829 from iNaturalist by 215 people, with one
species each. The [plan](PLAN.md#choosing-one-bird-of-each-species) describes the choices, the rules and the criteria.

## Summary of the second test

- **The new rules did not pass, so beaker keeps today's.** With them, 6.1% of the species were shown with a missing part, instead of
  8.9%. But the interval of the difference, from 6.6 points fewer to 0.5 more, includes 0, so this may be chance.
- **Beaker still shows birds with missing parts**: 19 of the 169 birds in the collages of the test. Most of those that the rules miss are
  hidden behind a roof, a tree or leaves, or sit in a nest, and their cutout is in one piece.
- **Trying several birds keeps more species.** Before, the collage left out 11% of the species that had a whole bird among those that the
  judges saw. With the new choice, it was 2 to 4%. But the plan required fewer missing parts as well, so beaker does not choose this way
  because of this test.
- **Our evaluation program had two mistakes**, which we found after scoring. We report the numbers before and after correcting them.
  Question 1 does not pass in either case.
- The judges were two copies of the same AI model, not people.

## The second test

Beaker found birds in the photos of 213 people. The judges saw 265 of these birds: 58 have a missing part, 177 are whole, and 30 are
disputed. For 172 species, at least one of the birds is whole. All numbers are percentages of species with 95% intervals, and
differences are in points.

| As scored, according to the plan | Shown with a missing part | Lost, of those with a whole bird | Species shown |
|---|---|---|---|
| Before (commit f6ba460) | 8.9 (5.2 to 13.1) | 10.5 (6.1 to 15.3) | 169 |
| **After: new choice, new rules** | **6.1 (3.3 to 9.4)** | **4.1 (1.2 to 7.3)** | 183 |
| New choice, today's rules | 8.9 (5.6 to 13.1) | 4.1 (1.2 to 7.2) | 183 |
| Before, with fewer than six species | 18.8 (13.6 to 24.4) | 0 | 213 |

After the correction, the collages also show two birds that no judge has seen. The first number counts them as whole, and the second one
as birds with a missing part.

| Corrected | Shown with a missing part | Lost, of those with a whole bird | Species shown |
|---|---|---|---|
| Before (commit f6ba460) | 8.9 (5.2 to 13.1) | 10.9 (6.5 to 15.7) or 10.5 (6.1 to 15.3) | 169 |
| **After: new choice, new rules** | **6.1 (3.3 to 9.4) or 7.0 (3.8 to 10.8)** | **1.7 (0.0 to 4.0)** | 187 |
| New choice, today's rules | 10.3 (6.6 to 14.6) or 10.8 (7.0 to 15.0) | 2.3 (0.6 to 4.7) | 190 |

| # | Question | As scored | Corrected | |
|---|---|---|---|---|
| 1 | Does the new choice show fewer birds with missing parts than before? | 2.8 fewer (6.6 fewer to 0.5 more) | 2.8 fewer (6.6 fewer to 0.5 more) or 1.9 fewer (5.2 fewer to 1.4 more) | **not passed** |
| 2 | Are at most 5% of the species lost, and is the upper end of the interval at most 10%? | 4.1 (1.2 to 7.3) | 1.7 (0.0 to 4.0) | passed |
| 3 | Do the new rules make fewer errors than today's in the new choice? | 2.8 fewer (6.6 fewer to 0.9 more) | 4.7 fewer (8.0 to 1.9 fewer) or 4.2 fewer (7.5 to 1.4 fewer) | **not passed** |

By the [protocol](../README.md#terms), question 1 is undecided, because the interval is too wide to tell. That does not count as a pass,
and in this case, nothing changes according to the plan. After the correction, question 3 would have passed. We don't count that, because
we found the mistakes after the opening, and it would not change the outcome without question 1.

What else the numbers say, without a criterion:

- **Today's rules are not enough for the new choice.** Together, they show 1.4 points more birds with a missing part than before
  (0.0 to 3.3), or 1.9 more (0.5 to 3.8), because the collage shows species that it used to leave out. If beaker tries several
  birds in the future, it needs other rules. The new ones did better in the corrected results, but that would have to be confirmed on new
  photos.
- **Small collages had the most birds with missing parts**, about twice as many as others, because f6ba460 left out no bird if there were
  fewer than six. Commit 2e2101e changed that before this test. Now, birds with a missing part are left out of small collages, too. In
  the test, all collages showed at least seven species, so the row "Before" also describes beaker after that commit.
- The difference is smaller than in the [simulation](PLAN.md#the-new-rules), which had 14.0% before and 8.1% after. To confirm a
  difference of 2 to 3 points with a probability of 80%, it would take the photos of about 700 to 1,300 people.

### Where the new rules and the judges differ

Of the 58 birds with a missing part, the new rules rejected 42, and today's 32. Of the 177 whole birds, the new rules rejected one, and
today's 8. The rules themselves selected these birds, so the rates don't apply to other photos. We looked at all 17 birds on which the
new rules and both judges disagree. We knew the answers when we did.

| Cause | Birds |
|---|---|
| Something hides a part of the bird, but the cutout is in one piece: a roof (2 photos of a parrot without its tail), leaves or twigs (3), a nest (2), a log, a tree trunk, a hand | 10 |
| The bird is just within a limit: 4.8% of the cutout is apart, gaps cover 1.9% of the body, or the bird touches the edge of the photo over 15.0% of its length | 3 |
| The cutout model did not find the head in front of a ground of the same color, or the photo is so blurry that nobody can recognize the bird | 2 |
| The gap is too wide to be recognized as one. The edge of a roof separates the bird from what may be its tail or a shadow | 1 |
| A whole duck was rejected, because the space between its leg and its belly was taken for a gap | 1 |

Most of these birds leave nothing in the outline of the cutout that the rules could find, so it would probably take a model that
recognizes what is in front of a bird. We did not change any limit because of these birds.

### Two mistakes in the evaluation program

Both were in `choose.rs`, not in beaker or its rules. We noticed the first one because four species were lost although the rules had
accepted a whole bird.

- If a species had no bird without a missing part, each species after it in the same collage got the flaw of the next one, such as
  "too small" or "blurred", and the last one was reported without a bird. This removed 6 species with the new rules, and 7 with today's.
  The choice "before" was not affected.
- Birds that are cut off according to today's rules, but not the new ones, were not checked for size, blur and a missing head. This
  affected one species.

We ran the corrected program on the same photos and detections. It tried the same birds in the same order, and measured the same values.

### Agreement of the judges in the second test

| | Same answer | Kappa |
|---|---|---|
| Yes, a little or no | 94% | 0.89 |
| Yes or not | 97% | 0.92 |

They gave opposite answers for one of the 265 birds, a cutout of two ducks that looks like one with two heads. **As in the first test,
these numbers overstate how well two people would agree**, because both judges are copies of one model with the same instructions. They
worked separately and in opposite order, and their logs show that they opened only the instructions and the sheets. Both gave the same
answer to all 16 birds that came up twice, but they say that they recognized several of them. Neither judge looked at the picture with
the examples. They only read the descriptions.

### Limitations of the second test

- With 213 species, differences of less than about 4 points can't be detected.
- We don't know which missing parts would bother people. The judges were told that feet in the grass or a hidden end of the tail matter
  little.
- People upload their better photos to iNaturalist, with at most 2,048 pixels on the longer side. In a folder straight from a camera, more
  birds may be hidden, but there are also more photos to choose from.
- The collages had twelve species, apart from the last one with nine, and none used the layout `packed`, in which cut off birds can stand
  at the edge.
- The judges saw at most four birds of a species, and only those that were chosen or tried. A whole bird among the others isn't counted.

# Eyes in prints

"Engraving" and "One line" draw each eye again, because it would get lost between the lines. The old eyes had a fixed size, about twice
that of the real pupil, and a white ring. We tried to draw them as they are in the photo, and asked two AI judges to compare both
versions. The questions and criteria are in [PLAN.md](PLAN.md#eyes-in-prints).

| Version and print | Pairs | New version truer | New version nicer | Passed |
|---|---|---|---|---|
| first, One line | 75 | 57% (46 to 68) | 43% (33 to 53) | no |
| first, Engraving | 75 | 57% (46 to 67) | 45% (35 to 55) | no |
| second, One line | 67 | 66% (54 to 77) | 39% (29 to 50) | no |
| second, Engraving | 67 | 76% (66 to 85) | 56% (46 to 66) | yes |
| third, One line | 34 | 56% (40 to 72) | 22% (9 to 37) | no |

The numbers are the share of the votes for the new version, where "equal" counts half. Intervals are 95%.

- **"Engraving" has the new eyes.** The pupil is measured in the photo and drawn in its size. There is none where the photo doesn't
  show one, which means that nothing lighter surrounds it, and the detector's confidence is below 0.75.
- **"One line" has them, too, although it did not pass.** Among its winding lines, a small eye is hard to find, and the judges miss it.
  They prefer a large eye even in birds whose photo shows none. The author of beaker, who had found the old prints not faithful to the
  photos, saw seven random pairs of the third test beside the photos, and chose the new version.
- **The first version left out too many eyes.** It drew one only if its surroundings were much lighter. A black eye in a dark head has
  little contrast, but people see it, and so does the detector.
- In groups of six birds, the new engravings were truer in 75% of 35 pairs, but nicer only in 43% (29 to 59).

Both judges are copies of one model with the same instructions. They gave the same answer to the first question for 88 to 93% of the
pairs, and to the second for 82 to 97%. Whether people share their taste is unknown. The pairs show only the head, larger than it is in
a collage.

# Birds in the background

`beaker collage` leaves out birds whose bounding box is much smaller than the largest one in the photo. The limit was a quarter of its
area, set by eye. We compared it with others on birds that have 10 to 40% of the largest area, as described in
[PLAN.md](PLAN.md#birds-in-the-background). One AI judge looked at 80 birds in 80 validation photos on 29 December 2026: 50 belong in a
cutout of the main birds, 16 are in the background, and 14 boxes show no bird, or one that has another box. The table is without these 14.

| A bird is kept if its box has at least | Agrees with the judge | Difference to 1/4 | Birds missing | Too many |
|---|---|---|---|---|
| 1/4 of the largest area (before) | 64% | | 20 | 4 |
| **1/5 of it (now)** | 68% | +5 [−5, +14] | 14 | 7 |
| 1/6 of it | 71% | +8 [−5, +20] | 8 | 11 |
| 1/8 of it | 74% | +11 [−5, +26] | 2 | 15 |
| 1/2 of the longest shorter side | 53% | −11 [−23, +2] | 27 | 4 |
| 0.45 of it | 65% | +2 [−8, +12] | 19 | 4 |
| 0.4 of it | 68% | +5 [−9, +18] | 10 | 11 |
| 1/3 of it | 73% | +9 [−6, +24] | 4 | 14 |

- **No rule is clearly better than the old one**, because all intervals include 0. For this case, we had decided on 1/5 before we saw the
  birds: it is worse to lose a bird than to get one too many, which can be removed. Without the answers that have a question mark, 1/5 and
  1/4 agree with the judge equally often (69% of 49).
- **Lower limits might be better still.** The size says little about whether a bird belongs to the others, and three quarters of these
  birds do. Keeping all of them would be right for 76%. To decide this, we would need several hundred birds.
- **The shorter side is no better than the area**, although a long tail or spread wings change it less. We also tried the height of the
  box, which wasn't in the plan. A third of the largest height agrees most often (76%), but its interval includes 0, too.
- **Effect:** in all 845 validation photos with at least two birds, the largest bird aside, a collage now uses 74% of the birds instead
  of 69%. In `example-2-birds.jpg`, the second parakeet is back. Its box has 24% of the area of the first one, whose box includes its long
  tail since version 3 of the detector. With version 2, it was 37%.

The judge is a copy of the model that wrote the rules, and saw the boxes, so it could guess the size. It judged each photo once. The
answers are in [`background.csv`](background.csv), and [`background.py`](background.py) computes the table.

# Birds that show neither eye nor bill

Birds in a collage can look at the pointer. Birds on which the detector found neither an eye nor a bill never did, because we assumed that
the direction of such a head is a guess. We compared it with the tip of the bill, which an AI model had marked, as described in
[PLAN.md](PLAN.md#birds-that-show-neither-eye-nor-bill). There are four pictures of each bird, and in three of them it is shrunk to imitate
a bird that is far away. We chose the rule with 262 birds and confirmed it once with 162 others on 31 December 2026.

| Direction of a bird without eye and bill | Birds that get one | Within 45° | More than 90° off | Would look more than 90° past a point |
|---|---|---|---|---|
| None (before) | 0% | | | 50% |
| **The head's direction (now)** | 100% | 75% [69%, 81%] | 17% [12%, 22%] | 17% [12%, 22%] |
| Only if it's within 60° of the body's | 42% [35%, 49%] | 86% [79%, 93%] | 8% [3%, 14%] | 32% [28%, 36%] |
| Only if it's within 90° of the body's | 74% [68%, 80%] | 84% [78%, 90%] | 10% [6%, 14%] | 20% [16%, 24%] |
| Only if it's within 120° of the body's | 87% [82%, 91%] | 80% [74%, 86%] | 13% [9%, 18%] | 18% [14%, 22%] |

These are the numbers of the second part. In the last column, a bird without a direction counts as half a bird that looks past the point.

- **The direction is usually right, so a collage now uses it.** Both criteria are met: at least 70% within 45°, and at most 20% more than
  90° off. But both intervals include these limits, so a larger test could still miss them narrowly. Doing nothing is worse in any case.
- **With an eye or a bill, it is much more reliable**: 99% are within 45°, with a median error of 4° instead of 15°.
- **The rule hit small birds most.** Of the birds with a head, 20% showed neither eye nor bill in the full photos. When the photos were shrunk to
  15%, it was 81%.
- **In the full photos, the old assumption was partly right.** If a large head shows neither eye nor bill, it is often turned away, and 57%
  of 30 directions are within 45°. In the smaller sizes, it's 76 to 79%.
- **Layouts still treat these birds as birds without a visible face.** In a group photo, for example, they stand at the back.

The labels have errors, too. For 11 to 28% of the birds, depending on the batch, the marked tip is more than 6% of the picture away from
the end of the detected bill. The
shrunk photos aren't real photos of distant birds, which are also blurred by the air and by the camera. We didn't test the rule for birds
that look at us, which still have no direction. The measurements are in [`looks.csv`](looks.csv), and [`looks.py`](looks.py) computes the
table.

# Hidden birds in flocks

When the GUI takes several birds from one photo, some of them are behind others, so that only the head and the neck can be seen. Their
cutouts are in one piece, so the rules for missing parts don't notice it. But the head then covers a large part of the bird's box. On
2 January 2027 we chose a limit for `head box area / bird box area`, and checked it once with other photos. All birds have a confidence of
at least 0.7 and don't touch the edge of the photo.

| Photos | Birds | Above 0.25 |
|---|---|---|
| To choose the limit: 195 public-domain photos with one whole bird | 195 | 0 (the largest is 0.23) |
| To choose the limit: 5 photos of flocks | 57 | 6, which all show little more than the head |
| To check it: 122 other photos with 2 to 154 birds | 662 | 22. We looked at 17, at most two of each photo: 13 are mostly hidden, 4 are whole |

- **The GUI doesn't take birds above 0.25 as second birds of a photo.** The first bird of a photo isn't affected, and everybody can add the
  others under "Choose birds".
- **It is a rule for the worst cases only.** Birds whose legs or tails are hidden are still taken.
- The four whole birds swim or fly, or are chicks with large heads.

One AI model chose the limit and looked at the birds, so the check isn't independent. To list the birds above the limit in your own photos:

```bash
beaker detect --json photos/ | jq -r 'def area: (.x2 - .x1) * (.y2 - .y1);
  .photo as $photo | .birds[]? | select(.head and (.head.bbox | area) > 0.25 * (.bbox | area)) | "\($photo) \(.number)"'
```

# Birds that go on beyond their box

The cutout of a bird ends at the detector's box ([why](../../models/cutout/evaluation/RESULTS.md#ablation-of-the-rules)). If the box is too
small, a part of the bird is missing, for example half of the head, and the cutout has a straight edge there. On 2 January 2027 we looked for
a way to find such birds. The cutout model also sees what is outside the box, so beaker can tell whether the bird goes on there: it has to
cross a side of the box over at least 10% of the box's longer side, and to reach at least 4% further.

We compared this with the outlines of the 2,637 validation photos for cutouts. We chose the limits on one half of the photos and then used
the other half once. By the outlines, a bird is cut off if it crosses a side over at least 5% and reaches at least 5% further.

| Photos | Birds | Counted as cut off | Rightly, by the outlines | Whole birds lost | Cut-off birds that remain |
|---|---|---|---|---|---|
| To choose the limits | 1,890 | 22 | 13 | 9 (0.5%) | 214 of 227 |
| To check them | 1,627 | 19 | 10 | 9 (0.6%) | 118 of 128 |

We also looked at 333 public-domain photos with 1,547 birds. Of the 821 with a head, 22 are newly counted as cut off. 17 of them lack a part of
the head, a wing or the tail, or have a piece of another bird attached to them, and 5 are whole or nearly so.

- **In collages and scenes, such a bird now counts as cut off,** like one at the edge of the photo. Beaker takes another bird if there is one,
  and everybody can still add it by hand. Birds that are cut out together because they overlap aren't checked.
- **Most birds that are cut off by their box remain.** The cutout model usually stops at the box, too, so nothing in the cutout shows that a part
  is missing.
- **The cutout itself stays as it is.** Keeping the parts outside the box would complete some birds, but in flocks it is often the next bird. On
  the first half of the photos, it rescued no cutout and spoiled one.
- **It is not enough that the cutout touches the box.** With a limit of 20% of the longer side, this finds 7 cut-off birds and loses 6 whole ones
  on the first half.

One AI model chose the limits and looked at the birds, and the two cormorants that led to this rule are among the 22.

## Blurred birds beside sharp ones

We also tried to leave out the blurred birds of a photo that has sharp ones, with the sharpness that beaker already measures (`detail`). In 92
public-domain photos with at least two good birds, 25 birds have less than a third of the detail of the best bird in their photo. Four of
them are in the photo that gave us the idea. Of the other 21, 8 are really blurred, and 13 aren't more blurred than the best one: they are
silhouettes, or have their heads tucked into their backs. `blur` has the same problem. So beaker doesn't use such a rule.
