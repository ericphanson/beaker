# Results: which shots form a series, and which one is kept

Measured on 2026-12-26 by [PLAN.md](PLAN.md): dev has 2,619 photos by 567 people, test-1 has 3,193 by 572.
Test-1 was [opened once](OPENED.md); test-2 and test-3 are closed. In brackets are 95% intervals from drawing
whole people again, or whole series where all are by one.

**All of this is provisional**, because two AI judges gave the labels and beaker's author has not answered
yet. Least so the order within a series, which is held against shots that people marked or finished.

## What it means for a photographer

- **Do not delete by the stars alone.** Of the neighbours that `cull` puts into one series, about one in
  eight shows something that one would miss without it: 12% (8 to 18), both parts together.
- **It spares little work.** Of 100 photos of whole outings, 91 are left if one of each series is kept. Of
  the pairs of which one shot would do it joins a third, in whole outings a quarter.
- **Its order is better than chance, but no expert's.** A shot that people marked, or that the photographer
  finished, stands above another of its series in 64% (54 to 73). But of 37 whole bursts it put the
  photographer's shot first in 6. Drawing lots would do so in 5.
- **It does not see a bad pose.** Where one shot of a series is spoilt and another is not, it often keeps the
  spoilt one: heads turned away, or hidden by a twig. The examples are too few for a rate.

## Each rule

| Rule | Measure | Dev | Test-1 | Verdict | Now |
|---|---|---|---|---|---|
| A pause of more than 5 s starts a series | joined wrongly, at most 10% | 16% (11 to 22); whole outings alone, which decide: 7% (3 to 13) | **21% (14 to 28)** | **failed** | 2 s |
| The same with 2 s | the same | 9% (4 to 15) | 15% (7 to 25) | undecided | default; the limits say so |
| So does a change of zoom by more than 10% | one shot does not do for both, more than 50% | 33% (18 to 48) | 38% (26 to 51) | **failed** on dev | more than twice |
| The same with more than twice | the same | 74% (44 to 100), 12 people | 61% (41 to 81), 18 people | undecided | stays |
| So does turning the camera | the same | 52% (37 to 68) | 42% (26 to 60), 22 people | undecided; with dev 48% (36 to 60) | gone |
| The least blur wins, heads before birds without one | the better shot ranks higher, more than 50% | marked shots: 63% (51 to 73) | marked: 63% (53 to 73); photographer's: 64% (54 to 73) | **passed** | stays |
| That against the least blur of the whole photo | better in one source at least | −1 point (−12 to 10) | +11 (−3 to 24); +5 (−9 to 18) | passed, by estimate | stays |
| That against the first shot | – | +6 (−7 to 19) | +14 (3 to 25); +16 (1 to 30) | better | stays |
| A reject is kept | at most 20%, and less often than the first shot is one | 41% (11 to 72), first shot 17%; 12 people | 39% (10 to 74), first shot 69%; 13 people | **failed** | in the limits |
| Heads before birds without one | without it, more rejects are kept | +43 points (12 to 73) | not a question of the opening; [read afterwards](labels/results-test-1-head-first.csv): +6 (−18 to 32) | – | stays, on the evidence of dev |
| Birds of less than a quarter of the largest one's area do not count | changes any metric | 3 of 351 choices, no metric | – | no effect | gone |
| Heads and birds of fewer than 32 pixels last | changes any metric | 72 of 351 choices, no metric | – | no effect on dev, but see below | gone |
| One star for the rest | both judges would keep it and reject the kept shot, at most 10% | 2.5% (0 to 6) | 2.8% (1 to 6) | **passed** | stays |
| Three stars for a kept shot that is not sharp, five for a sharp one | rejected more often | −3 points (−8 to 2) | +2 (−3 to 10) | **failed** | all kept shots get five |

"Dev" of the choice, the rejects and the one star is that of the program that went into the test, the zoom at
10% and the three stars that of the program before. Files: [dev](labels/results-dev-frozen.csv),
[test-1](labels/results-test-1-frozen.csv), and each constant off, halved and doubled,
[before](labels/constants-now.csv) and [after](labels/constants-frozen.csv) the changes on dev.

**Two criteria were changed after dev and before the opening**, as PLAN.md says. The turned camera goes by either.
Without it 6 points (3 to 11) fewer pairs are cut wrongly on test-1, and no more joined wrongly; on dev 2 (1 to
4) fewer are cut and 2 (0 to 4) more joined wrongly. The zoom stays by the changed one only: by the first, a rule
that is undecided would have gone. The 5 s fail by either.

**Other ways to group** did no better on dev. A pause of 10 s cuts 11 points (5 to 19) fewer pairs wrongly, but
joins 3 points more wrongly, over the 2 allowed. A pause by the photographer's own rhythm joins 26% wrongly.
Similar pictures, by the loosest hash that joins no more wrongly than beaker, miss twice as many pairs; next to the
2 s of now they do as well, joining 10% wrongly instead of 11% and cutting 63% instead of 60%.
**Judging the eye**, or three times its box, instead of the head moved no metric by more than its interval, so
it is not adopted. No size of bird, number of birds, light or camera differs in *wrongly joined* by more than
the intervals.

## Before and after

| | Dev, before | Dev, after | Test-1, before | Test-1, after |
|---|---|---|---|---|
| joined wrongly | 16% (11 to 22) | 11% (6 to 17) | 21% (14 to 28) | 14% (6 to 22) |
| cut wrongly | 31% (20 to 40) | 60% (51 to 69) | 48% (36 to 58) | 70% (61 to 78) |
| photos left of whole outings, one of each series | 84% (80 to 88) | 90% (86 to 93) | 86% (82 to 90) | 93% (90 to 96) |
| the better shot ranks higher, marked shots | 62% (49 to 73) | 62% (51 to 73) | 59% (48 to 70) | 64% (54 to 73) |
| the same, the photographer's shots | – | – | 61% (50 to 71) | 64% (54 to 73) |
| a reject is kept | 35% (10 to 67), 19 answers | 13% (0 to 55), 8 answers | 16% (0 to 44), 21 answers | 49% (0 to 100), 9 answers |

The shorter pause costs a photographer six or seven more photos of 100 to look at, and hides fewer moments.
"After" has 2 s and no turned camera. No decision hung on its column for test-1, which was open by then. Each
program answered itself, and score.py finds the same series, order and stars by its own copy of the rules.
[Dev](labels/results-dev-after.csv), [test-1](labels/results-test-1-after.csv).

**The kept rejects may have become worse.** On test-1 the program before kept 16% (0 to 44) and would have
passed; the one tested keeps 23 points (0 to 53) more. Without the rule of the 32 pixels alone it is 17 points
(0 to 45) more, and on dev 6 points (−15 to 28) fewer. Each rests on some ten series. Nothing is put back on the
evidence of a part that is open, so this is the first question for the next one.
[Test-1](labels/results-test-1-now.csv) and [dev](labels/results-dev-now.csv) with one rule less each.

## The labels

- **The judges agree with each other**: Cohen's kappa is 0.81 on dev and 0.84 on test-1 for whether one shot
  would do, 0.81 and 0.77 for faults, 0.77 and 0.82 for series, and 1.00 for whether there is a bird. In 94%
  and 91% they share a best shot. The controls do not count here.
- **That is no ceiling for people.** Both are the same kind of model and may err alike. On dev one of them says
  far more often that both shots are needed: beaker joins 21% wrongly by the one and 11% by the other. On
  test-1 both say 21%.
- **Their answers to repeated questions say nothing.** All but one are the same, but both report that
  they recognised many of the pairs.
- **All 40 controls in each part are right**, for both. They were easy: another person's photo, the same file
  twice, a strong blur.

## Limits

- The author's own answers are missing. If either judge agrees with him by less than 0.6, that judge is out.
- *Zoom* and *turned camera* were tested on subjects of every kind. Only 46 answers are about birds with the
  camera turned within 5 s; one shot does not do for both in 29% (13 to 46).
- Series with a reject are rare: 19 answers by 12 people on dev, 21 by 13 on test-1.
- The two sources differ on dev and not on test-1, so the share of wrong joins depends much on who took the
  photos.
- The judges' own favourite is the kept shot no more often than a random one, 43% on test-1 for both. They often
  called it a coin toss.
- Whole bursts at full size are by one photographer.
- The detector learned from photos by 26 of the people, though not from the photos asked about here, as far as
  numbers on Flickr and a hash can tell.
- Whether whole series drift from one subject to another is open: only 5 people had five shots or more.

## Next

Test-2 can settle, in this order: whether the rule of the 32 pixels goes back; whether a pause of 1 or 2 s
joins less than 10% wrongly; whether kept shots that are not sharp deserve fewer stars, which at 2 s looks so
on test-1, 12 points (2 to 23), but not on dev, 1 point (−6 to 9). The first needs a sample made for it: more
series with a spoilt shot. The author's answers come before all of these: `label.py person` makes his page for
dev and for test-1.
