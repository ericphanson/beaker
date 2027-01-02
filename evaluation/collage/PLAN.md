# Which birds a collage leaves out: plan

`beaker collage` and the Collages page of the GUI leave out birds that are cut off, torn into pieces, blurred, too small, or without a
head (`Flaw` in `beaker-collage/src/lib.rs`). The limits were set by eye on about 160 birds. **Does beaker leave out the birds that
people would not want in a collage, and keep the others?**

Written before anybody judged a bird. To check the layout, one sheet with 18 birds of both parts was opened, and the examples for the
judges were chosen from 17 other birds of dev. The [protocol](../README.md) applies.

| Rule | A bird is left out if | Constant |
|---|---|---|
| Too small | its size to the eye is below 0.4 of the usual one, which is the median, or less if the canvas has no room for that | `SMALLEST` |
| Blurred | the largest size at which it still looks sharp is below 0.4 of the usual one | `SMALLEST`, `EDGE` |
| Torn | the largest piece of the cutout has less than 80% of its area | `WHOLE` |
| No head | the detector found no head, but found one for most of the others | |
| Cut off | it touches the edge of the photo over more than 5% of its length, or the cutout ends in a straight line of more than 35% elsewhere | `CUT_AT_EDGE`, `CUT_ELSEWHERE` |

| File | Content |
|---|---|
| `material.py`, `facts.patch` | choose the photos, run beaker, draw the birds |
| `pool.parquet`, `birds.csv` | all photos; the drawn birds with their weights, beaker's numbers and verdicts, and checksums |
| `sheets.py`, `key.csv`, [INSTRUCTIONS.md](INSTRUCTIONS.md) | make the sheets for the judges, and list which number is which bird |

## Birds

`beaker detect` found birds in 6,946 photos, the pool. We took one bird from each, at random, and cut it out alone with the small
cutout model.

| Photos | Dev | Test | What they are |
|---|---|---|---|
| iNaturalist | 1,927 | 1,925 | a random sample of what people upload, one photo per person: our **ordinary photos** |
| Others | 1,837 | 1,257 | COCO, Open Images, PASCAL VOC, COD10K, EntitySeg and OVIS, from [`models/cutout/evaluation/`](../../models/cutout/evaluation/PLAN.md#photos): dev from its validation set, test from `sealed-1`, which has been opened |

No model was trained on the photos from iNaturalist, and nobody looked at them to set the limits. They come from people whose photos the
species classifier has never seen, and were taken before 2026. No photographer or series is in both parts, as far as that is known.

Beaker finds a flaw in 32% of the ordinary birds of dev, and in 31% of those of test. If the judges saw a random sample, most flaws
would be too rare. So they see these birds:

| Drawn at random from | Dev | Test |
|---|---|---|
| all ordinary birds | 120 | 120 |
| the birds with a flaw, until there are 16 for each of the five flaws from ordinary photos, and 16 from others | 122 | 119 |
| the birds without a flaw, but close to a limit | 29 | 28 |
| other photos: no flaw, but the people who outlined the bird say that it is cut off or hidden, or the cutout differs from their outline by over 20% | 20 | 20 |
| other photos: the rest | 20 | 20 |
| **Total** | **311** | **307** |

Each flaw occurs at least 32 times in each part, because many birds have several. Every bird has a weight: the number of birds in the pool
that it stands for.

## Labels

Two AI judges look at the sheets independently, and answer for each bird: keep, unsure, or leave out, with the main reason. They see the
cutout at the size it would have in a collage, beside its photo. They don't know beaker's verdict or its rules, how the birds were
drawn, or which part a bird is in. 40 birds come up twice, at least five sheets apart, which shows how often a judge gives the same
answer again.

- **Wanted**: one judge says keep, and the other keep or unsure.
- **Unwanted**: one judge says leave out, and the other leave out or unsure.
- **Disputed**: everything else. These birds don't count as errors either way. We report how many there are.

We report how often the judges agree, as the upper limit for what beaker can achieve.

## Measures

All rates are weighted, so that they apply to the photos of the pool and not to our selection.

- **Lost**: the fraction of the wanted birds that beaker leaves out.
- **Let in**: the fraction of the unwanted birds that beaker keeps.
- **Corrections**, the main number: how many of 100 birds a person has to put back or take out. Both take one touch.

We report them for ordinary photos (iNaturalist), which decide, and for the other photos. The 95% intervals resample the photos within
each group of the drawing 10,000 times. Since there is one photo per photographer, this also resamples photographers. For each rule, we
also report which fraction of the birds that it leaves out is unwanted, and for each reason of the judges, which fraction of those birds
beaker leaves out.

If beaker loses 15% of the wanted birds and lets in 30% of the unwanted ones, we expect intervals of about ±4 points for lost, ±11 for
let in, and ±6 for corrections.

The verdict on a bird comes from `beaker collage --json`, with 24 birds on 3000 x 2000 pixels: 6 birds that are tested, and 18 ordinary
ones. The layout is `ring`, in which cut off birds have no place. We also report `packed`, the default, where a few of them stand at the
edge of the picture. To compare other limits, `judged` in `material.py` repeats the rules from beaker's numbers. They agree with
the program on 609 of the 618 birds. The others are close to a limit, since the usual size varies between collages.

## Choosing on dev

Compared are today's rules; no rules at all, which is the simplest alternative; and each rule alone switched off, and with half and
twice its limit. `SMALLEST` is split into one limit for size and one for blur. From these, we choose one set of rules:

- A rule is dropped if there are no more corrections without it.
- A limit is changed only if that reduces the corrections, and if the limits next to it do so as well.
- If a flaw that matters to the judges has no rule, such as a bad cutout, that is reported but not solved here.

## Chosen on dev

Added after comparing the labels of dev with beaker, and before opening the test.

| Rule | Today | Chosen | Why |
|---|---|---|---|
| Too small | 0.4 of the usual size | 0.25 | the judges want most small birds if they are sharp |
| Blurred | 0.4 of the usual size | 0.5 | leaves out more of the blurry birds, and hardly any that the judges want |
| Torn | 80% in one piece | 85% | leaves out more of the hidden birds, and none that the judges want |
| No head | | unchanged | more corrections without it |
| Cut off, at the edge of the photo | 5% of the length | 15% | the judges don't mind if only the end of the tail is missing |
| Cut off, elsewhere | 35% of the length | dropped | mostly finds swimming birds, whose lower side is straight |

[results/dev.md](results/dev.md) has the numbers. In ordinary photos, there would be 12.4 corrections per 100 birds instead of 15.3. The
interval of the difference, -6.7 to +0.7, includes 0, so a test of this size may not confirm it.

At first, we compared all birds with the median of the 120 ordinary ones, and expected 10.5 corrections. The program compares them
with the median of a collage of 24 birds, which varies. `score.py` now does the same, and agrees with the program on 617 of 618 birds.
We kept the limits.

We also changed the form of one rule. The limit for blur is now higher than the one for size, so in a collection of very sharp photos,
small birds would have been left out as blurred, however sharp they are. Therefore, the limit now refers to the bird's own size if
that is less than the size at which most birds look sharp. On dev, this changes no verdict.

Two details that the plan left open:

- If a bird came up twice, the answer with the lower number counts.
- For question 3, disputed birds count among the birds that a rule leaves out, which makes it harder to pass.

## The test

The judges see dev and test birds mixed, so that they apply the same standard to both. The answers about the test birds are stored
apart, and nobody compares them with beaker before the chosen rules and the script that scores them are committed. The test is then
opened once, for three sets of rules: today's, the chosen one, and none. `OPENED.md` records it.

| # | Question | Passes if |
|---|---|---|
| 1 | Are the rules better than none? | fewer corrections in ordinary photos, and the interval of the paired difference excludes 0 |
| 2 | Do they leave out too many good birds? | at most 10% of the wanted birds in ordinary photos are lost, and the upper end of the interval is at most 15% |
| 3 | Is every rule worth having? | more than half of the birds that a rule leaves out are unwanted, in all photos together |
| 4 | Is the chosen set better than today's? | fewer corrections, and the interval of the paired difference excludes 0 |

Questions 1 to 3 are about the set that beaker will use: the chosen one if it passes question 4, and otherwise today's. If 4 fails, today's
limits stay, unless the chosen set only drops rules and has at most 1 correction more. If 1 or 2 fails, collages leave nothing out by
themselves, and the GUI marks the birds in question instead. A rule that fails 3 is dropped, or is undecided if its interval includes
one half. An undecided rule stays, and the documentation says so.

## Limitations

- The judges are AI models, so this measures whether beaker agrees with them, not with beaker's users.
- Photos on iNaturalist have at most 2,048 pixels on the longer side, and COCO's have 640. Birds with too few pixels are less common in
  photos straight from a camera.
- The detector's training photos may include other photos by the same people. That is certain for the other photos of dev.
- Each bird is cut out alone, as in the GUI. The command keeps birds together that overlap in the photo, which isn't tested.
- Birds that do not stand out from the background at all have no cutout, so nobody can judge them. None of the 6,946 was such a bird.

# Choosing one bird of each species

Written after the test above, and before anybody saw the new photos or beaker ran on them.

For a collage with one bird of each species, the GUI has several photos to choose from. Until now, it took the best one by the same
standard as `beaker cull`, even if a part of the bird was cut off or hidden in it. **If beaker looks for a bird without missing parts
instead, how often does the collage still show a bird with a missing part, and how many species does it lose?**

This differs from the question above, where each bird was the only one of its kind. If there are other photos of the species, rejecting
a bird costs little. So the rules can be stricter.

| File | Content |
|---|---|
| `choose.rs` | the program that makes the choices, an example of the crate `beaker` |
| `choice.py` | compares the rules on the validation birds, finds the photos, makes the sheets, scores the answers |
| `traces.csv`, [results/dev-choice.md](results/dev-choice.md) | what the rules look at in the 618 validation birds, and the comparison |
| `species.csv` | the new photos: 215 people, with one species each |
| [CHOICE_INSTRUCTIONS.md](CHOICE_INSTRUCTIONS.md) | the instructions for the judges |

## The choices

**Before** is what the GUI did in commit f6ba460:

1. For each species, take the bird with the highest `merit`: first those that are certainly birds (confidence of at least 0.7), then
   those with a visible head, then the one with the most edge widths across the head, or across the body if there is no head. (The
   owner's stars come first, but nobody has rated these photos.)
2. Cut it out, and make the collage. Birds with a flaw by today's rules are left out, but the best of them stay until there are six
   birds, or half of all if that is more.

**After** is the candidate:

1. Sort the birds of the species. Those whose head was found and whose box does not touch the edge of the photo come first. A box
   touches the edge if less than 0.5% of the photo's longer side is between them. Within both groups, `merit` decides as before.
2. Cut out the first bird. If it has a missing part by the new rules, try the next one, but at most four. The rules look at a copy of
   the cutout with at most 220 pixels on the longer side, as the GUI does. A bird without a clear outline counts as a failed try.
3. If all of them fail, the species is left out. It is also left out if the chosen bird has no head, but more than half of the others
   do. Of blurred and small birds, the best stay until there are six birds, as before.

**With today's rules** is the same as after, but step 2 uses the rules of `Bird::missing_part`. It shows whether the new rules are
needed, or whether trying several birds is enough.

Every collage has 12 species, in the order of `species.csv`. We don't use the layout `packed`, in which cut off birds can stand at the
edge of the picture, so today's rules count all of them as flawed. Birds in the same photo count as different birds of the species.

## The new rules

They are in `beaker-collage/src/missing.rs`, and beaker does not use them yet.

| Rule | A part is missing if | Today |
|---|---|---|
| Torn | the largest piece has less than 95% of the area of the cutout, or gaps cover more than 2% of the area of the body | the largest piece has less than 80% |
| Cut off | the bird touches the edge of the photo over more than 15% of its length | over more than 5%, or the cutout ends in a straight line of more than 35% elsewhere |

Gaps are what a branch or grass leaves in a cutout that still holds together. To find them, the program removes thin parts such as legs
from the outline, grows it by 5% of the root of its area, and shrinks it again. What this closes is a gap, unless the bird was there.

We chose the rules on all 618 birds of the test above, which are validation birds from now on. Both judges named a missing part (hidden,
cut off or bad cutout) for 168 of them. 257 are whole: wanted, and neither judge named such a reason.

| Rules, with the one for birds without a head | Birds with a missing part rejected | Whole birds rejected |
|---|---|---|
| Today's | 69% (62 to 76) | 16% (12 to 21) |
| Limits that did not pass in the test above | 63% (56 to 70) | 2% (0 to 4) |
| **New rules** | **78% (71 to 84)** | **4% (2 to 6)** |

- Compared to today's rules, the new ones reject 8.9 points more of the birds with a missing part (2.3 to 15.6), and 12.5 points fewer
  of the whole birds (7.9 to 17.1).
- Each part of the rules adds something. Without the largest piece, 23 points fewer birds with a missing part are rejected; without the
  edge of the photo, 17 points; without the gaps, 5 points. All three intervals exclude 0.
- Stricter limits reject too many whole birds: 13% if gaps may cover 1%, and 8% if the bird may touch the edge over 7.5% of its length.
- We drop today's rule about straight lines elsewhere. It applies to 90 birds, and both judges saw a missing part in only 9 of them.
  Most of the whole birds that it rejects are swimming, so that their lower side is straight.
- These did not help: the area of holes, soft edges of the cutout, the difference between the cutout and the box of the detector, a
  straight or ragged lower side, and how much of its convex hull the bird fills.
- Hidden birds whose cutout is in one piece still pass, such as those that look out from behind leaves or sit deep in a nest. So do
  birds of which the cutout model missed a part without leaving a gap.

We also drew 12,000 made-up species of 3 to 6 ordinary birds from the validation set:

| | Shown with a missing part | Species lost, of those with a whole bird |
|---|---|---|
| Before, 12 species | 14.0% | 16.4% |
| Before, fewer than six species | 25.2% | 0% |
| After, with today's rules | 16.2% | 0.3% |
| **After** | **8.1%** | **0.1%** |

Real photos of one species will do worse than this, because they often show the same bird behind the same branch.

## Photos

829 photos from iNaturalist by 215 people, 3 to 6 of one species from each of them. We drew random observations of birds, and took the
person's photos of that species, with the observations in a random order, up to a number between 3 and 6 that was also drawn. For 92
people, all photos are from one observation. There are 155 different species, each from at most three people, but below we count the
photos of each person as a species of their own. The conditions:

- The photos are CC0, CC BY or CC BY-NC. The observations have been confirmed by others, and nobody has marked them as dead birds,
  feathers, nests or tracks.
- Beaker's species classifier has never seen a photo by these people, neither in training nor in validation or tests. Their accounts are
  from 2018 or later, so they are not in the data from iNaturalist on which the detector was trained.
- No photo is in another evaluation, or has been looked at by anybody who works on beaker, as far as that is recorded.
- The observations are from 2018 to 2025, because other test sets, which are still closed, have photos from 2026.

If beaker finds no bird in any photo of a species, the species isn't in the collection, and does not count.

## Judges

Two AI judges independently see every bird that one of the three choices picked, and for each species without a bird after the change,
those that were tried. The birds are shuffled, and nothing shows how a bird was chosen. 16 birds come up twice. The question is whether
a part of the bird is visibly missing in the cutout, so that it would bother them in a collage: yes, a little, or no.

- **Missing part**: one judge says yes, and the other yes or a little.
- **Whole**: one judge says no, and the other no or a little.
- **Disputed**: everything else. These birds count neither as whole nor as birds with a missing part.

## Measures and criteria

- **Shown with a missing part**, the main number: the fraction of the species for which the collage shows a bird with a missing part.
- **Lost**: the fraction of the species with at least one whole bird among those that the judges saw, for which the collage shows none
  because of a missing part. Species that are left out as blurred or too small don't count.

The 95% intervals resample species, and with them people, 10,000 times. The seed of all random numbers in `choice.py` is 2612281.

| # | Question | Passes if |
|---|---|---|
| 1 | Does the new choice show fewer birds with missing parts than before? | the fraction is lower, and the interval of the paired difference excludes 0 |
| 2 | Does it keep the species? | at most 5% are lost, and the upper end of the interval is at most 10% |
| 3 | Are the new rules better than today's in the new choice? | the errors, which are species shown with a missing part or lost, are fewer, and the interval of the paired difference excludes 0 |

If 1 and 2 pass, beaker chooses this way. If 3 passes as well, the new rules replace today's when beaker chooses between several birds.
If it doesn't, the new choice uses today's rules, provided that they pass 1 and 2. If 1 or 2 fails, nothing changes, and we report that.

With 215 species and the numbers of the simulation, the difference in question 1 would be about 6 points, with an interval of ±4. We also
report, without criteria, the first question for collages with fewer than six species, where nothing was left out before.

## Limitations of this test

- The limitations above apply here, too: the judges are AI models, and photos on iNaturalist have at most 2,048 pixels on the longer
  side.
- People upload their better photos. In folders straight from a camera, more birds are hidden or cut off, but there are also more photos
  to choose from.
- The judges only see up to four birds of a species. A species whose only whole bird would have been the fifth is not counted as lost.
- Beaker did not identify the birds. If a photo also shows other species, one of them can be chosen here.

# Eyes in prints

"One line" and "Engraving" drew each detected eye again, because it would get lost between the lines: a pupil with a fixed size and a
white ring. A person who used beaker found that weird and not faithful to the photos. The new version measures the pupil in the photo,
draws it in its real size, and draws nothing if nothing lighter surrounds it. The rules were chosen on the 82 birds of dev with a
detected eye. Written before anybody looked at the birds of test.

[`eyes.rs`](eyes.rs) prints the ordinary birds of test that a collage does not leave out: every second one alone, the others in groups of
six. [`eyes.py`](eyes.py) puts the head in the photo beside both versions, in random order. Two AI judges answer independently, without
knowing which version is which or what has changed ([instructions](EYES_INSTRUCTIONS.md)):

- **Truer**: in which drawing is the eye more like in the photo?
- **Nicer**: which drawing would you rather have?

Both can be answered with "equal", which counts half for each version. Intervals resample the birds.

| # | Question | Passes if |
|---|---|---|
| 1 | Are the eyes more faithful? | for each print, the new version's share of "truer" is above 50%, and so is its interval |
| 2 | Are the prints still nice to look at? | for each print, the new version's share of "nicer" is at least 50% |

If a print passes both, it keeps the new version. If it fails one, it gets the old one back. These birds have been used
[twice](OPENED.md), but for questions that have nothing to do with prints, and nobody has seen prints of them.

## The second version

The first version did not pass ([results](RESULTS.md#eyes-in-prints)). It drew no eye in half of the birds, although the judges could see
one in many of them. The second version also draws an eye if the detector's confidence is at least 0.75, however little contrast it has.
That number, the size of such an eye, and the limits for small heads were chosen on the birds of dev and of the first test.

The questions and criteria are the same, and so are the instructions for two new judges. The birds are new: the largest one in the first
photo of each of the first 130 people in [`species.csv`](species.csv), if a collage doesn't leave it out. Two AI judges saw some of these
birds for [another question](#choosing-one-bird-of-each-species), but nobody has seen prints of them. Written before that.

## The third version of "One line"

In the second test, the engravings passed. "One line" passed the first question, but not the second: the judges liked the new version
less. Where the photo shows no eye, they found the drawing without one truer, but an eye livelier. That stays as it is, because a print
should not add what the photo doesn't show. Where the new version did draw an eye, they liked both versions equally (49%), and
some small spirals looked like hooks. In the third version, a small spiral gets two turns if the eye has room for them.

It is compared with the old version again, on the largest bird in the first photo of each of the other 85 people in
[`species.csv`](species.csv), with the same questions, criteria and instructions. There is no fourth version: if the judges like it less
again, we report that, and the person who asked for faithful prints decides. Written before anybody looked at these prints.

# Birds in the background

`beaker collage` leaves birds in the background where they are: those whose bounding box has less than a quarter of the area of the
largest one in the photo. This limit was set by eye and never tested. With version 3 of the detector, it drops the second parakeet of
`example-2-birds.jpg`, because the box of the first one now includes its long tail. **Which birds belong in a cutout of the main
birds?** Written on 29 December 2026, before anybody looked at the birds below.

- **Photos:** `dev` of [`models/detector/evaluation`](../../models/detector/evaluation/PLAN.md) and the photos of `dev` above that don't come from iNaturalist. All of them
  are validation photos. There is no test set, because this only decides between a few simple limits.
- **Birds:** found by version 3 of the detector with its default thresholds, in photos with at least two birds, with 10 to 40% of the area
  of the largest box. We draw 80 photos at random, and one such bird from each.
- **Judgment:** one AI judge (Claude) sees the photo with a red box around this bird and a yellow one around the largest bird, in random
  order and without the numbers: `with` if the bird belongs in a cutout of the main birds, because it looks like one of the subjects of
  the photo; `background` if it is farther away, out of focus, or there by chance; `none` if the box shows no bird, or a bird that has
  another box. The judge can add a question mark in doubt.
- **Rules:** a bird is kept if its box has at least 1/4 (today), 1/5, 1/6 or 1/8 of the largest area, or if the shorter side of its box is
  at least 1/2, 0.45, 0.4 or 1/3 of the longest shorter side in the photo. A long tail or spread wings change the shorter side less.
- **Measure:** how often a rule agrees with the judge, without `none`. Intervals are 95%, from drawing the birds again.
- **Choice:** the rule that agrees most often. Within 2 points of it, an area is simpler than a side, and a rule closer to today's
  is better. If the interval of its difference to today's rule includes 0, we choose 1/5, because it is worse to lose a bird than to get
  one too many, which can be removed.

# Birds that show neither eye nor bill

The birds of a collage can look at a point, for example at the pointer. For that, the collage needs the direction in which the head points
in the photo, which the detector predicts for every head. Since version 0.7, the collage ignores this direction if the detector found
neither an eye nor a bill, because the head is then "turned away or tucked in, and its angle is a guess". That was never tested. The page of
a photo shows the direction anyway, and the author of beaker noticed that it's right for small and partly hidden birds, which don't move in
a collage. **How often is the direction right for these birds, and should a collage use it?** Written on 31 December 2026, after a look at
the first 110 birds, all of them in the part for choosing.

- **Birds:** the 90 birds of dev and the 570 of train that were labeled for finding the joints of birds, one per photo from iNaturalist,
  without those marked as bad. An AI model (Sonnet) marked the tip of the bill on each if it can be seen or guessed. The test birds of the
  joints aren't used.
- **Sizes:** each photo as it is, and shrunk to 1/2, 1/4 and 15% in the middle of a blurred background of the original size, to imitate
  birds that are far away. The detector of version 0.8 runs on all four with a threshold of 0.25 for birds.
- **The right direction** goes from the eye, or from the middle of the head if no eye was found in the full photo, to the marked tip of the
  bill. Birds whose bill is closer than 0.3 head sizes to that point look at us or away from us, and have no direction. They are counted
  apart.
- **Two parts:** we choose with dev and with the training birds up to number 299, and confirm with the others, without the birds of
  photographers who are in the first part, too.
- **Rules** for a head without eye and bill: no direction (today), the direction of the head, or the direction of the head only if it is
  within 60, 90 or 120° of the direction from the tail to the head.
- **Choice:** the rule with which the fewest of these birds look more than 90° past a point in a random direction. A bird without a
  direction doesn't turn, so it counts as half a bird that does. Within 2 points, we take the direction of the head, because it's the
  simplest and agrees with the page of the photo.
- **This choice was changed** on 31 December after we had seen most of the first part, and before the second part was scored. The first
  version took a limit if it removed at least half of the birds that point more than 90° away and kept at least three quarters of those
  within 45°. The limit of 90° just did that, but it leaves 30% of the birds without a direction. The first version ignored that half of
  those look the wrong way, too.
- **Criteria** for the second part, all sizes together, with intervals from drawing the birds again: at least 70% of the birds that get a
  direction are within 45°, and at most 20% are more than 90° away. A bird that doesn't turn is as often more than 90° away as not, so a
  rule that misses these criteria by a little would still be better than none, but birds that look the wrong way are noticed more.
- **Chosen with the first part** (488 pictures of 262 birds): the direction of the head. 14% of these birds would look more than 90° past a
  point, compared to 32, 20 and 16% with limits of 60, 90 and 120°, and 50% today.
- **Nothing else changes:** birds whose eye or bill was found keep their direction, and layouts still put birds without a visible face at
  the back.
