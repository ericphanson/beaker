# Results: which shots form a series, and which one is kept

`beaker cull`, measured on 2026-12-26 by [PLAN.md](PLAN.md). But for the one photographer of whole bursts, nobody is in
two parts.

**Changed on 2026-12-27:** `cull` now puts the shot with the most detail across the head first. Test-3 [decided
that](../cull/RESULTS.md#ranking-the-shots-of-a-series). The numbers below are of the order before, by the width of the
edges, unless they say otherwise.

| | Photos / people | Used for |
|---|---|---|
| dev | 2,619 / 567 | examining and changing the rules |
| test-1 | 3,193 / 572 | testing them |
| test-2 | 2,743 / 523 | testing them again, merged with a new detector and a new measure of sharpness, and comparing six other ways to choose |
| test-3 | 2,704 / 530 | choosing between [width and detail](#width-or-detail), in [`cull/`](../cull/RESULTS.md#ranking-the-shots-of-a-series) |

Each test part was [opened once](OPENED.md). In brackets are 95% intervals from drawing whole people again, or whole
series where all are by one. The numbers of test-2 are in [one file](labels/results-test-2-merged.csv), made by
`second.py report`.

**All of this is provisional.** Two AI judges gave the labels, and beaker's author has not answered yet. It is
least so where people marked or finished shots: there the judges said at most which shots are one series.

## What it means for a photographer

- **Do not delete by the stars alone.** In one of seven pairs of neighbours that `cull` puts into one series, each
  shot shows something that one would miss without it: 15% (10 to 19).
- **It spares little work.** Of 100 photos of whole outings, 91 (88 to 93) are left if one of each series is kept.
  Of the neighbours of which one would do, it joins only one pair in four.
- **Its order is better than chance, but no expert's.** A shot that the photographer finished stands above another
  of its series in 65% (58 to 72), one that people marked in 60% (52 to 67). Of 72 whole bursts it put the
  photographer's shot first in 15. Drawing lots would do so in 9.
- **It went by the width of edges in pixels, not by how much the head shows.** So it could prefer a small head to a
  large one with edges a little wider. In 27% of the series another shot has more detail across the head, and there
  the judges would rather keep that one in 65% (58 to 72). [That is why it changed](#width-or-detail).
- **It does not see a bad pose.** Where one shot of a series is spoilt and another is not, it kept the spoilt one in
  24% (9 to 43), few examples. By today's order it is 21% (7 to 38). Taking the first shot would have done so in 60%.

## Which shot is kept

Beaker preferred a head to a bird without one, then the narrowest edges in pixels. Each other way was compared with that
where it keeps another shot, 19 to 158 series in each part. At 50% the judges like both equally. The last three
columns are differences in points, beaker's order less the other:

- **spoilt**: how often the shot that it keeps is spoilt; a minus speaks for beaker's;
- **marked**, **finished**: how often a shot that people marked, or that the photographer finished, stands above
  another of its series; a plus speaks for beaker's.

The numbers are of dev and test-2 together, but those for *finished* of test-2 only, as dev has no such shots.

| Instead | Judges keep beaker's shot | On test-2 alone | Spoilt | Marked | Finished | Follows |
|---|---|---|---|---|---|---|
| The most detail across the head | **35% (28 to 42)** | 34% (25 to 44) | +2 (0 to 4) | **+8 (1 to 14)** | −8 (−19 to 2) | the evidence contradicts itself; the order stayed, until [test-3](../cull/RESULTS.md#ranking-the-shots-of-a-series) |
| Heads of few pixels last, the rule that went on dev | 53% (43 to 62) | 56% (44 to 68) | **−6 (−11 to −2)** | −1 (−2 to 0) | 0 | stays out |
| Edges of the whole head, not of its middle | 51% (42 to 60) | 43% (30 to 56) | +2 (0 to 6) | −2 (−9 to 4) | +3 (−3 to 10) | undecided, the middle stays |
| Heads not before birds without one | **66% (53 to 79)** | 61% (42 to 81) | **−16 (−28 to −6)** | 0 (−2 to 2) | +1 (0 to 1) | a head first stays |
| The first shot | **56% (50.5 to 61)** | 58% (50 to 66) | **−4 (−7 to −2)** | +5 (−5 to 14) | **+29 (18 to 40)** | the order stays |
| The best by PaQ-2-PiQ | 47% (40 to 53) | 53% (43 to 63) | 0 (−2 to 3) | +5 (−5 to 15) | +12 (−4 to 27) | undecided, not adopted |

Bold is clearly on one side. So the choice earns its place next to the first shot, and so does the preference for
heads. The rule of the 32 pixels had looked better on test-1. Here it keeps more spoilt shots, not fewer.

By itself the order passes: above 50% with the whole interval for marked shots, 60% (52 to 67), and for finished
ones, 65% (58 to 72), on test-1 and test-2 together. On test-2 alone the marked ones leave it open, 56% (44 to 68).
The shot that a judge likes best of a whole series is another matter: on test-1 it was the kept one in 44% (35 to
53), a random one in 42%.

### Width or detail?

Beaker compared the width of edges in pixels. The other way, which it uses now, divides the size of the head by that width, which asks
how much of the eye and the feathers one would see. That is not the `detail` of the JSON, which divides the root
of the size.

- **For detail:** both judges prefer its shots, by the same 65%, on dev as on test-2, and by 62 to 67% in each
  source; also where both ways judge the largest bird, which the sheets show closely: 68% (60 to 75).
- **Against it:** the shots that people marked on Wikimedia Commons stand 8 points (1 to 14) lower with it. In that
  very source the judges prefer detail, by 67% (54 to 79).
- **Open:** the shots that one photographer finished stand 8 points (−2 to 19) higher with it on test-2, and level on
  test-1.
- **Known only afterwards**, and no part of the plan: in the second round of
  [sharpness](../sharpness/RESULTS.md#by-what-to-order-them), of two photos the one that both judges would keep comes
  first in 73% (66 to 79) by detail and 61% (54 to 67) by width. They are judges of the same kind.

The plan said before the opening that people's own choices can stop a rule, whatever the judges prefer. So the width
stayed at first. That does not show that it is better. Few shots are marked, for reasons that nobody wrote down, on copies that
were made smaller. And what stopped detail is [not firm](labels/after-test-2.csv), as was reckoned after the opening:

| Marked shots stand lower with detail, points | |
|---|---|
| dev and test-2, which decided | 8 (1 to 14) |
| dev, [known when the plan was written](PLAN.md#g-was-added) | 8 (0.5 to 17) |
| test-2 | 6 (−6 to 18) |
| test-1, which the plan left out | 1 (−7 to 10) |
| all three | 5 (0 to 10), just including 0 |
| dev and test-2, without 22 of the 79 people, whose photos had chosen the measure of blur in `sharpness/` | 5 (−3 to 14): 11 (2 to 22) on dev, −6 (−18 to 9) on test-2 |

By either of the last two, detail would have replaced the width. The plan had left such people out only where the
whole head is compared with its middle. A rule is not changed because of numbers reckoned afterwards, so test-2 left
open which of the two suits photographers better.

#### One photo in two versions

Later it turned out that the marks do not only tell shots apart. People upload a photo and then a crop or an edit of
it, with the same time. Beaker takes the two for two shots, one of them marked, though nobody chose between shots
there. It came to light while a page for the author was made: 5 of its first 43 pairs were one photo twice.
[doubles.py](doubles.py) lays the files of a series on each other and compares the bird in them. From a correlation
of 0.97 on they count as one photo. That was fixed by looking at pairs on both sides of the border, before its effect
on any number was known. Of 479 series of Commons, 74 pairs are doubles, 63 of them of a marked and an unmarked file
([list](labels/doubles.csv)).

| Without them ([numbers](labels/without-doubles.csv)) | As counted | Without doubles |
|---|---|---|
| marked shots stand lower with detail, points, dev and test-2, which decided | 8 (1 to 14) | 6 (−3 to 14) |
| the same, all three parts | 5 (0 to 10) | 3 (−3 to 9) |
| judges keep the shot by width, not by detail | 35% (28 to 42) | 35% (28 to 43) |
| the same, on Commons alone | 33% (21 to 46) | 31% (16 to 48) |

So the reason that stopped detail falls: its interval includes 0. How firmly depends on the border. From 0.9 on it
is 4 points (−4 to 13), but if only files from 0.99 on count as one photo, it stays, with 8 (0.4 to 16). The judges'
preference does not hang on doubles. **No rule changed because of this.** It was reckoned after test-2 was open, so
the choice between width and detail was asked again on test-3, without doubles, by the [plan of `cull/`](../cull/PLAN.md).
There the judges kept the shot by width in 35.5% (27 to 45) of 90 series, and the marked shots did not stand clearly
lower with detail, −1 point (−10 to 8). So [detail replaced the width](../cull/RESULTS.md#ranking-the-shots-of-a-series).

## What forms a series

| Rule | Measure | Dev | Test | Verdict | Now |
|---|---|---|---|---|---|
| A pause of more than 5 s starts a series | joined wrongly, at most 10% | 16% (11 to 22) | test-1: 21% (14 to 28) | **failed** | gone |
| More than 2 s | the same | 11% (6 to 17) | both: **15% (10 to 19)**; test-2 alone 16% (11 to 21) | **failed** | stays, as nothing did better |
| More than 1 s | the same | 8% (3 to 14) | both: 15% (9 to 21); test-2 alone 15% (10 to 22) | undecided | not adopted |
| So does a change of zoom by more than 10% | one shot does not do for both, more than 50% | 33% (18 to 48) | test-1: 38% (26 to 51) | **failed** | gone |
| By more than twice | the same | 74% (44 to 100), 12 people | test-1: 61% (41 to 81), 18 people | undecided | stays |
| So does turning the camera | the same | 52% (37 to 68) | test-1: 42% (26 to 60), 22 people | undecided; with dev 48% (36 to 60) | gone |

**A pause of 1 s is no cure.** One shot does not do for both in 7% (2 to 13) of the pairs taken within the same
second, in 16% (10 to 23) one second apart, in 15% (9 to 23) two, and in 32% (19 to 48) three. A pause of 1 s would
leave 93 photos of 100 instead of 91, and join as many wrongly. The times have whole seconds, so a pause of less than
1 s could not be tested. Reckoned for exact times, 2 s joins as many wrongly.

By the first plan, `cull` would write no stars if no repair of a failed pause held. The second plan, also written
before its part was opened, keeps the 2 s and has the documents say how often they are wrong. That is what was done.

**Other ways to group** did no better on dev. A pause of 10 s cuts 11 points (5 to 19) fewer pairs wrongly than 5 s,
but joins 3 points more wrongly, over the 2 allowed. A pause by the photographer's own rhythm joins 26% wrongly.
Similar pictures, by the loosest hash that joins no more wrongly than beaker, do as well as the 2 s, joining 10%
wrongly instead of 11% and cutting 63% instead of 60%.

No size of bird, number of birds, light or camera differs in *wrongly joined* by more than the intervals.

## Stars, and rules that went

All on dev and test-1.

| Rule | Measure | Dev | Test-1 | Verdict | Now |
|---|---|---|---|---|---|
| One star for the rest | both judges would keep it and reject the kept shot, at most 10% | 2.5% (0 to 6) | 2.8% (1 to 6) | **passed** | stays |
| Three stars for a kept shot that is not sharp, five for a sharp one | rejected more often | −3 points (−8 to 2) | +2 (−3 to 10) | **failed** | all kept shots get five |
| Birds of less than a quarter of the largest one's area do not count | changes any metric | 3 of 351 choices, no metric | – | no effect | gone |
| Judging the eye, or three times its box, instead of the head | moves a metric by more than its interval | no | – | no effect | not adopted |
| The least blur of the bird against that of the whole photo | better in one source at least | −1 point (−12 to 10) | marked +11 (−3 to 24), finished +5 (−9 to 18) | passed, by estimate | stays |

Files: [dev](labels/results-dev-frozen.csv), [test-1](labels/results-test-1-frozen.csv), and each constant off,
halved and doubled, [before](labels/constants-now.csv) and [after](labels/constants-frozen.csv) the changes on dev.

**Two criteria were changed after dev and before test-1**, as PLAN.md says. The turned camera goes by either.
Without it 6 points (3 to 11) fewer pairs are cut wrongly on test-1, and no more joined wrongly. The zoom stays by
the changed one only: by the first, a rule that is undecided would have gone. The 5 s fail by either.

## Before and after

"Before" is the program before any evaluation, with 5 s, a zoom of 10%, the turned camera and the 32 pixels. "After"
is the one that dev and test-1 left. The last column is that one merged with the new detector and the new measure of
sharpness, as it is now. **The second round changed nothing in it.**

| | Dev, before | Dev, after | Test-1, before | Test-1, after | Now, test-1 and test-2 |
|---|---|---|---|---|---|
| joined wrongly | 16% (11 to 22) | 11% (6 to 17) | 21% (14 to 28) | 14% (6 to 22) | 15% (10 to 19) |
| cut wrongly, whole outings | 48% (32 to 62) | 65% (51 to 77) | 73% (62 to 81) | 84% (74 to 91) | 74% (66 to 82) |
| photos left of whole outings, one of each series | 84% (80 to 88) | 90% (86 to 93) | 86% (82 to 90) | 93% (90 to 96) | 91% (88 to 93) |
| a marked shot stands above another | 62% (49 to 73) | 62% (51 to 73) | 59% (48 to 70) | 64% (54 to 73) | 60% (52 to 67) |
| a finished one does | – | – | 61% (50 to 71) | 64% (54 to 73) | 65% (58 to 72) |
| a spoilt shot is kept where another is not spoilt | 35% (10 to 67), 19 answers | 13% (0 to 55), 8 | 16% (0 to 44), 21 | 49% (0 to 100), 9 | 24% (9 to 43), 47 |

The shorter pause costs a photographer six or seven more photos of 100 to look at, and hides fewer moments. Whether
fewer spoilt shots are kept than before cannot be said; the 24% is above the 20% that the first plan allowed, with
an interval that includes it. [Dev](labels/results-dev-after.csv), [test-1](labels/results-test-1-after.csv).

Each program answered itself. `score.py check` finds the same series, order and stars by its own copy of the rules.

Test-2 was asked of commit 17c501b, and `score.py` describes that program. Since then `blur` takes the size of large
heads into account, and the order goes by the width of the edges, which gave the same order until then. With the
program of 4af7735, `score.py run` gives the same series, order and stars on the 2,166 photos of `flickr`, `pairs`
and `commons` in dev, but for one series. In its first three shots 5 or 6 pixels of a head are measured, and all had
a blur of 0, so that the earliest came first; now the one with the narrowest edges does. The same happens in one of the
88 series of `commons` in test-2.

Today's program orders by the detail across the head. `score.py check` agrees with it on dev and test-3, given
`detail=1` among the rules.

## The labels

| Cohen's kappa between the judges | dev | test-1 | dev, second round | test-2 |
|---|---|---|---|---|
| one shot would do for both | 0.81 | 0.84 | 0.76 | 0.79 |
| a fault | 0.81 | 0.77 | 0.87 | 0.68 |
| the same series, of three shots or more | 0.77 | 0.82 | – | 0.73 |
| there is a bird | 1.00 | 1.00 | 1.00 | 1.00 |
| share a best shot, % | 94 | 91 | 93 | 87 |

- **That is no ceiling for people.** All judges are the same kind of model and may err alike.
- **Their answers to repeated questions say nothing.** All but two are the same, but the judges report that they
  recognised many of the pairs and let the earlier answer guide the later one.
- **The controls are too easy to rank the judges.** In the first round each got all 40 right in both parts, in the
  second all 40 on dev and 39 on test-2: both missed the same weak blur. The others were another person's photo, the
  same file twice, and a strong blur.

## Limits

- The author's own answers are missing. A judge whose kappa with the author is below 0.6 is out.
- Whole bursts at full size are by one photographer, and marked shots are few, from copies made smaller.
- Dev is not neutral about the choice of the shot: rules were dropped and tried on it. Test-2 alone points the same
  way in each comparison above that is clear.
- Series with a spoilt and a good shot are rare: 8% (5 to 12) of all, from 26 people on test-1 and test-2.
- *Zoom* and *turned camera* were tested on subjects of every kind. Only 46 answers are about birds with the camera
  turned within 5 s; one shot does not do for both in 29% (13 to 46).
- How often pairs are joined wrongly depends on who took the photos: on dev 6% in whole outings and 16% in the other
  source, on test-1 and test-2 no such difference.
- Of whole outings, 105 of 862 pairs that the program cuts were asked about on test-2, so the share cut wrongly is
  rough.
- The detector learned from photos by 26 of the people, though not from the photos asked about here, as far as
  numbers on Flickr and a hash can tell.
- Whether whole series drift from one subject to another is open: only 5 people had five shots or more.

## Next

- **The author's answers** come before all else. `second.py person DIR --part dev` makes a page for them, on which the
  shots of two ways to choose stand beside each other, and `label.py person` those of the first round.
- **More shots that photographers chose themselves** would show whether they, too, prefer detail to width. No part of the
  test is left, so this needs new photos.
- **Fewer wrong joins** need something other than time, such as what the photos show. No repair is known.
