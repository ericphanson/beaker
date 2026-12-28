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
| Others | 1,837 | 1,257 | COCO, Open Images, PASCAL VOC, COD10K, EntitySeg and OVIS, from [`cutout/`](../cutout/PLAN.md#photos): dev from its validation set, test from `sealed-1`, which has been opened |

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
