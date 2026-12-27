# Culling evaluation

`beaker cull` groups shots into series and keeps the best shot of each. That thins out bursts, but the best shot of a
series can still be blurry. This report evaluates a rule for rejecting blurry shots, and two ways to rank the shots of a
series.

We chose the rule on a validation set, wrote down pass criteria, and then used a held-out test set once. The questions and
criteria are in [PLAN.md](PLAN.md), [OPENED.md](OPENED.md) records the use of the test set, and [results/](results/) has
the full tables. The results are from 27 December 2026.

## Summary

- **Beaker cannot tell blurry shots from good ones reliably enough to reject them by default.** We tested a limit of 11.5
  on the detail of the head. On new photos it rejected 78% of the shots that two AI judges would delete because of blur,
  but also 8% of the shots that both would keep. We had decided beforehand to accept at most 5%, so the rule failed.
- **You can still use the rule with `--min-detail 11.5`**, if you look at the shots that it rejects. It is off by default.
  The [plan](#deviation-from-the-plan) was to remove the option in this case.
- **Without the option, many of the shots that `cull` keeps are blurry.** The judges would delete 21 of 30 shots that it kept
  from bursts on Flickr. It also doesn't save much work outside of bursts: of 100 photos with a bird from whole outings, it
  keeps 86.
- **Small heads are the main problem.** Most blurry shots have a head smaller than 200 pixels, but there the rule also
  rejects 5 of 16 good shots. For the same reason, the limit doesn't work for photos that were scaled down: at 1,024
  pixels, it rejects 45% of the good shots.
- **Shots are now ranked by the size of the head divided by the width of its edges**, instead of by the width of the
  edges alone. If the two disagree, the judges prefer the shot chosen by the new ranking in 64% of the cases.

The numbers in parentheses below are 95% confidence intervals, from resampling whole photographers.

## Rejecting blurry shots

The *detail* of a head is √*s* / *e*. Here *s* is the size of the head in pixels, which is the square root of the area of
its bounding box, and *e* is the width of its edges in pixels. The rule rejects a shot if no head in it has a detail of
at least 11.5, even if it is the best shot of its series. The rule doesn't apply to shots in which beaker detects a bird but
no head. Photos without a detected bird are never kept.

There are two kinds of mistakes. We consider a rejected good shot to be worse than a blurry shot that is kept, because the
photographer might never look at it again.

| Test set, limit 11.5 | By photo | By photographer | Allowed |
|---|---|---|---|
| Good shots rejected | **7.9% (3.4 to 14.8)** | 7.8% (3.4 to 14.2) | at most 5% |
| Blurry shots rejected | **78% (63 to 89)** | 75% (65 to 84) | at least 25% |

The right column gives every photographer the same weight. A *good shot* is one that both judges would keep, and a *blurry
shot* is one that both would delete. There were 132 good shots, of which 10 were rejected, and 101 blurry ones, of which
77 were rejected. Percentages are weighted, since we didn't show all photos to the judges. The remaining 88 shots, on
which the judges disagreed or were unsure, count neither way. The rule rejected 62% (46 to 77) of them.

### Subgroups

| Test set, limit 11.5 | Good shots | Rejected | Blurry shots | Rejected |
|---|---|---|---|---|
| Head smaller than 200 pixels | 16 | **38% (13 to 65)** | 69 | 96% (83 to 100) |
| Head of 200 pixels or more | 114 | 4% (1 to 10) | 21 | 84% (48 to 99) |
| iNaturalist | 40 | 17% (5 to 38) | 78 | 78% (62 to 90) |
| Wikimedia Commons | 91 | 4% (0 to 10) | 2 | too few |
| Flickr, whole shoots | 1 | too few | 21 | 76% (53 to 92) |
| Described as blurry by the photographer | 3 | too few | 31 | 73% (48 to 92) |

According to the plan, a rule that fails for small heads is no longer applied to them, and the rest is tested again. It
would then only reject 10% (3 to 22) of the blurry shots, which is too few.

### Alternatives

| Rule | Good shots rejected, validation | Test | Blurry shots rejected, validation | Test |
|---|---|---|---|---|
| Label "blurred" | 0% (0 to 4) | 1% (0 to 5) | 16% (7 to 29) | 37% (22 to 52) |
| 1 / *e* below 0.65 | 2% (0 to 8) | 7% (3 to 14) | 43% (29 to 57) | 48% (33 to 63) |
| *s* / *e* below 150 | 2% (0 to 8) | 6% (2 to 12) | 83% (71 to 92) | 79% (65 to 90) |
| **√*s* / *e* below 11.5** | 3% (0 to 9) | 8% (3 to 15) | 81% (69 to 90) | 78% (63 to 89) |

All three limits rejected more good shots in the test set than in the validation set, on which we chose them, and all of them
exceeded the allowed 5%. The label "blurred" is safe, but misses two thirds of the blurry shots.

The first choice was *s* / *e* with a limit of 150. Before anyone looked at the test results, beaker's author judged 35 of
their own shots, taken with a long lens. Their heads measure 470 to 1,330 pixels. *s* / *e* rejected none of the 13
shots with a head that the author would delete, √*s* / *e* rejected 5, and 1 / *e* rejected 11, but also 6 of the 15
shots that they would keep. We therefore [switched to √*s* / *e*](PLAN.md#before-the-opening-large-heads). Even so, it misses
8 of 13 blurry shots from this lens.

### Other limits

The table helps you to choose your own value for `--min-detail`. We made it after the test, so it doesn't prove anything.

| Limit | Good shots rejected, validation | Test | Blurry shots rejected, validation | Test |
|---|---|---|---|---|
| 8 | 0% (0 to 4) | 1% (0 to 5) | 70% (57 to 82) | 62% (46 to 75) |
| 9 | 0% (0 to 4) | 1% (0 to 5) | 75% (62 to 85) | 73% (58 to 85) |
| 10 | 1% (0 to 7) | 3% (1 to 9) | 80% (68 to 89) | 75% (60 to 86) |
| 11 | 1% (0 to 7) | 5% (2 to 11) | 81% (68 to 90) | 78% (63 to 89) |
| **11.5** | 3% (0 to 9) | 8% (3 to 15) | 81% (69 to 90) | 78% (63 to 89) |
| 12 | 5% (1 to 12) | 9% (4 to 16) | 83% (71 to 92) | 79% (64 to 89) |
| 13 | 7% (2 to 14) | 13% (7 to 20) | 84% (72 to 93) | 79% (65 to 90) |
| 14 | 12% (6 to 21) | 18% (11 to 26) | 85% (73 to 94) | 80% (66 to 91) |

A limit of 9 looks better than 11.5 on both sets. It rejects almost as many blurry shots and hardly any good ones. We did
not switch to it, because a limit that is chosen on the test set needs a new test set.

### Scaled-down photos

A photo loses detail when it is scaled down, but only if it had fine detail in the first place. We scaled the labeled photos
down to 1,024 pixels, which is the size of the photos from Flickr, and applied the same limit. The photos that were already
that small are left out.

| Test set, limit 11.5 | Photos | Median detail | Rejected | Median detail at 1,024 pixels | Rejected |
|---|---|---|---|---|---|
| Good shots | 130 | 20.6 | 7% (3 to 14) | 11.7 | **45% (35 to 55)** |
| Blurry shots | 76 | 8.0 | 77% (61 to 89) | 7.1 | 72% (56 to 85) |

The limit is therefore useless for small copies: it rejects almost half of the good shots. The result on the validation set is
the same (43%). The labels are for the photos before scaling, and we measured this after the test.

## What is left of a shoot

To see how much `cull` leaves, we ran it on two kinds of photos from Flickr. In both, the camera's file numbers have no gap,
so the photographers probably didn't leave out any shots.

- **Outings** are up to 16 shots in a row by one person, at most 10 minutes apart. They come from the validation set and the
  third test set of [`series/`](../series/RESULTS.md): 2,456 photos by 301 people. Beaker detects a bird in 1,378 of them.
- **Bursts** are at least four shots in a row, at most 5 seconds apart, at least half of them with a bird. They come from our
  validation and test sets: 816 photos by 58 people, after excluding those with implausible capture times. The judges saw at
  most two photos per person, chosen without regard to what `cull` keeps.

| Of 100 photos with a bird, `cull` keeps | Outings | Bursts |
|---|---|---|
| Before this evaluation | 86 (83 to 90) | 33 (27 to 41) |
| Now | 86 (83 to 90) | 33 (27 to 41) |
| With `--min-detail 11.5` | 28 (25 to 32) | 9 (6 to 15) |

The new ranking keeps different shots, but the same number.

| Kept shots from bursts that the judges saw | Shots | Both would delete | Both would keep |
|---|---|---|---|
| Before this evaluation | 27 | 18: 67% (46 to 85) | 5: 19% (4 to 38) |
| Now | 30 | 21: 70% (50 to 87) | 5: 17% (3 to 35) |
| With `--min-detail 11.5` | 8 | 2: 25% (0 to 67) | 4: 50% (11 to 89) |

With `--min-detail 11.5`, nothing is left of 72% (59 to 81) of the 255 series in bursts, and of 67% (63 to 71) of the 1,191
series in outings. The judges saw 22 of the best shots that were rejected. Both would delete 19 of them, and both would
keep one.

These photos are copies of at most 1,024 pixels, for which 11.5 is [too strict](#scaled-down-photos). With larger files, the
option would probably reject fewer shots. We have no whole shoots at full size from enough photographers to measure this.

## Ranking the shots of a series

Until now, `cull` ranked the shots of a series by the width of their edges (*A*, 1 / *e*). The alternative also takes the size
of the head into account (*W*, *s* / *e*), so that a closer shot can win even if its edges are a little wider.
[`series/`](../series/RESULTS.md#width-or-detail) left the question open. We asked two judges about the 90 series in the
third test set of `series/` in which the two rankings chose different shots.

| Third test set | Result | Criterion for switching to *W* |
|---|---|---|
| The judges prefer the shot chosen by *A* | **35.5% (26.9 to 45.4)** | the whole interval is below 50%: met |
| *A* keeps a ruined shot more often than *W*, in points | 1.8 (−4.5 to 6.9) | *W* is not clearly worse: met |
| Shots marked as good on Wikimedia Commons rank higher with *A*, in points | −0.9 (−9.9 to 7.8) | *A* is not clearly better: met |
| The same, in the validation set and all three test sets | 2.1 (−3.1 to 7.1) | *A* is not clearly better: met |

The last two rows leave out pairs in which the marked shot is only another version of the same photo, such as a crop,
as the plan required. This matters: if these pairs are included, *A* is clearly better in the last row, by 5.4 points
(0.5 to 10.3). The evidence from photographers' own choices is therefore weaker than that from the judges.

`cull`, the desktop app and `detect` therefore use *W* now. If a photo has several heads, it is judged by the best one, and
shots without a visible head still come last.

How well does either ranking match the choices of photographers? The table covers all three test sets of `series/`, again
without other versions of the same photo. We made it after the test, and it didn't influence the decision. The intervals
overlap, so it doesn't show which ranking is better.

| | *A* | *W* |
|---|---|---|
| Wikimedia Commons: a shot marked as good ranks above another one | 61% (54 to 68) | 61% (55 to 67) |
| 108 bursts by one photographer: the shot that they edited ranks above another one | 65% (59 to 71) | 69% (63 to 74) |
| 108 bursts by one photographer: the shot that they edited ranks first | 21% (14 to 30) | 26% (18 to 35) |

In 13% of the bursts, a randomly chosen shot would be the edited one.

The ranking uses *s* / *e*, while `--min-detail` uses √*s* / *e*. We compared the two rankings that had been suggested
before, and nobody has judged the shots that √*s* / *e* would choose. On the validation set and the first two test sets
of `series/`, it chooses a different shot than *s* / *e* in 127 of 874 series.

## Data and labels

| | Validation | Test |
|---|---|---|
| Wikimedia Commons and iNaturalist | the first three parts of [`sharpness/`](../sharpness/RESULTS.md) | its fourth part |
| Flickr, whole shoots | 677 photos in 112 runs, by 52 people | 360 photos, by people who are not in the validation set |
| Photos labeled, with a detected bird | 298, by 263 people | 321, by 242 people |

Two AI judges labeled each photo independently as `keep`, `unsure` or `delete`, based only on how sharp the bird is
([instructions](INSTRUCTIONS.md)). Their standard comes from beaker's author, who had judged 30 photos from iNaturalist as if
they were their own. The judges saw ten of these answers as examples.

| | Judge 1 | Judge 2 |
|---|---|---|
| Strongly blurred photos that they would delete, test | 6 of 6 | 6 of 6 |
| Sharp photos that they would keep, test | 12 of 12 | 12 of 12 |
| Same answer when asked twice, test | 31 of 33 | 29 of 33 |
| Agreement with each other, test (kappa) | 0.88 | 0.88 |
| Agreement with the author on 20 photos, validation (kappa) | 0.77 | 0.55 |

In 14 photos of the test set, beaker detected a bird but no head. The judges would delete 86% (49 to 100) of them. `cull`
still keeps such a shot if no other shot of the series has a head, since the plan only asked us to report this number. In
another 10 photos, beaker detected no bird. The judges would keep 2% (0 to 44) of these, so `cull` continues to skip them.

## Deviation from the plan

The plan says that `--min-detail` is removed if the rule fails. We decided after the test to keep it as an option that is off
by default, because beaker's author had asked for exactly this: a way to remove blurry shots. The help text and the README
state both error rates. JSON records contain
`"lacks_detail": true` for every shot that the option rejected.

The rest follows the plan. The limit was not changed after the test, and the order was switched because all criteria were
met.

## Limitations

- **The labels come from two AI judges**, not from photographers. Their standard is that of a single photographer, with whom
  the second judge agreed only moderately.
- **There are few good shots with small heads**, only 16 in the test set, although these decide whether the rule is usable for
  distant birds.
- **Large heads from long lenses are rare** in the public photos. On the author's own shots, the rule missed 8 of 13.
- **The shoots are copies of at most 1,024 pixels**, and we could only guess from file numbers whether the photographer had
  already removed some shots. We have not tested the rule on files straight from several people's cameras.
- **Not the whole test set was labeled.** We showed the judges most photos close to or above the limit, but only a fraction of
  those far below it, and weighted them accordingly.
- **The test set for the ranking is used up.** All three test sets of `series/` have been opened, so any further change to
  the ranking needs new photos.

## Next steps

- Test a limit of 9 on new photos. We would need full-size files from cameras, including the bad shots, by several
  photographers.
- Test whether shots without a visible head should be rejected along with the blurry ones.
