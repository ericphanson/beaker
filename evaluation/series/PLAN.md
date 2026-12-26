# Plan: which shots form a series, and which one is kept

`beaker cull` starts a new series after a pause of more than 5 s, when the zoom changes by more than
10%, or when the camera is turned upright or back. It judges the head of a bird, or all of it when no head
is seen. In each series it prefers a head to a bird without one, then the least blur. After these come
heads and birds of fewer than 32 pixels, the largest first, and photos without a bird. In each photo it
judges the bird that is best by the same order, but none with less than a quarter of the largest one's
area. Stars: 5 kept and sharp, 3 kept and not sharp, 1 the rest, none without a bird.

Written before any test photo was opened and before beaker ran on any of these photos. Changed twice since,
before the first label and after dev, both before a test part was opened: the last two sections say how.
[RESULTS.md](RESULTS.md) says what came out. After that a [second round](#second-round) was planned for test-2.

## Photos

12,214 photos by 2,293 people. Photos / people in each part:

| Source | dev | test-1 | test-2 | test-3 | People's labels |
|---|---|---|---|---|---|
| `flickr` | 1,209 / 149 | 1,109 / 151 | 1,292 / 157 | 1,247 / 152 | none |
| `pairs` | 640 / 320 | 640 / 320 | 636 / 318 | 652 / 326 | none |
| `framing` | 340 / 67 | 338 / 64 | 376 / 73 | 358 / 64 | none |
| `commons` | 317 / 55 | 305 / 61 | 216 / 47 | 253 / 51 | which shot is good, weak |
| `archive` | none | 687 / 1 | 599 / 1 | 552 / 1 | which shot was kept, strong |
| `zebras` | 113 / 7 | 114 / 7 | 119 / 7 | 102 / 6 | which animal it is |

- **flickr**: stretches of the YFCC100M set in which the camera's file numbers have no gap, so no shot was
  held back. At most 1024 pixels, no zoom.
- **pairs**: from the same set, of each further person two uploads in a row, 1 to 5 s apart. Shots between
  them may be missing, so they differ more than two shots in a row do.
- **framing**: two uploads to Wikimedia Commons in a row, at most 5 s apart, between which the zoom changed
  or the camera was turned. Of anything, because birds gave too few.
- **commons**: shots of birds and what the same person took within 30 s, of which people marked some as
  Quality, Featured or Valued Image. Uploads are already a choice, and an unmarked shot was perhaps never
  proposed. Copies 1280 to 3840 pixels wide.
- **archive**: 113 whole bursts of birds as raw files at full size; in 108 the photographer finished
  exactly one shot. One taste and one place. The test parts share no day.
- **zebras**: photos from cars in which people identified zebras and giraffes. No birds.

Words chose the Flickr photos. Of 60 thumbnails each looked at in dev, 43 in `flickr` and 48 in `pairs`
showed a live bird; the labellers sort out the rest. A few capture times on Flickr are wrong; times of
upload and of scanning are out.

`uv run evaluation/series/fetch.py photos DIR` gets the photos, `counts` prints the make-up. Nobody but the
photographer of `archive` is in two parts. Series with a copy of a photo that beaker was trained on are
out. Copies were sought with a hash of 256 bits: between parts none are left, but a crop could escape it.
It missed two, which `fetch.py trained` found after test-1 was opened, by their numbers on Flickr: a pair of
test-2, now out, and one of test-1, about which nothing was asked. The detector also learned from photos by 26
of the people in `flickr` and `pairs`.

## Labels

Nobody has published which shots people count as one series. Two AI labellers answer independently, not
seeing times, file names, sources or what beaker says. A person answers 100 of the same pairs and 50 of
the same series in dev, and again in each opened part, without seeing their answers. A labeller whose
agreement with that person on dev, corrected for chance (Cohen's kappa), is below 0.6 is not used; if none
is left, a person labels or the question stays open. All agreements are reported as the ceiling.

**Every result is provisional until that person, beaker's author, has answered on dev.** `label.py person`
makes the page for it, which works without a network. The AI labellers stand in for him until then.

- **Pairs**, two shots in random order: Is there a live bird? Would one of the two do for both? (Yes, no,
  cannot tell.) Which is better? Which has a fault that spoils it?
- **Series**, all shots in random order, or 12 drawn at random from longer ones: Which belong together?
  Which is best? Which have a fault?

[INSTRUCTIONS.md](INSTRUCTIONS.md) is all that a labeller is told. `label.py sheets` draws the questions,
six pairs or up to three series on a sheet of 1200 pixels: each shot whole, and beside it a piece at the
file's own pixels, by which sharpness is judged. Beaker's detector says where that piece lies: at the head
of the largest bird, or at its body where it sees no head, or where another of the shots has a bird. A
labeller cannot know that. But a head that beaker misses may be missing from the piece too, which favours
beaker.

**Samples.** 130 sheets for each part, so most questions are samples, drawn by hash and weighted back:

| | dev | test-1 |
|---|---|---|
| pairs of `flickr`, up to 5 s | 126 of 200 | 105 of 164 |
| pairs of `flickr`, 5 to 30 s | 60 of 436 | 60 of 389 |
| pairs of `flickr`, longer | 20 of 311 | 20 of 298 |
| pairs of `pairs` | 126 of 320 | 105 of 320 |
| pairs of `framing`, camera turned | 41 of 41 | 32 of 32 |
| pairs of `framing`, zoom only | 45 of 129 | 45 of 137 |
| first and last of a series of `flickr` | 4 of 4 | 5 of 5 |
| series of `commons` | 113 of 113 | 117 of 117 |
| series of `flickr`, three shots or more | 25 of 52 | 25 of 40 |
| series of `archive`, three shots or more | – | 15 of 86 |

The series of `flickr` and `archive` are those that beaker makes. A tenth of the questions comes twice.
Mixed in are 40 controls with a known answer: 10 times the same file saved twice, 10 pairs by different
people, 8 pairs and 7 series with one shot blurred on purpose, 5 series with a shot by somebody else. How
many each labeller gets right is reported.

Where the labellers differ, each answer counts half. "Cannot tell" is reported and left out.

## 1. Do series match what a person would call one?

A series is a stretch without a cut, so pairs of neighbours decide.

**Metrics**, on birds, except in `framing`:
- *Wrongly joined*: share of joined pairs of which one does not do for both. The harm: the only shot of a
  bird gets one star, and may be deleted.
- *Wrongly cut*: share of the pairs of which one would do that are cut. The harm: more photos to look at.
- *Drift*: the first and last shot of each joined series of five or more get the same question.

**Alternatives.** Never join; pauses of 1, 2, 10 and 30 s; a pause above 3 times the median of the ten
before; similar pictures (hash of 256 bits), alone and with a pause of up to 30 s. The threshold of the
hash is set on dev, as loose as it can be without joining a larger share wrongly than beaker does. Then
the one that wrongly cuts fewer is better.

**Failure:**
- More than 10% wrongly joined: whoever deletes by the stars would lose one moment in ten joins. The whole
  interval above 10% is a failure, the whole interval below it a pass, anything else undecided, and said
  so. `flickr` and `pairs` count together; if they differ by more than their intervals, `flickr` decides.
- An alternative wrongly cuts at least 5 points fewer pairs, the interval of the difference above 0, and
  joins at most 2 points more wrongly.
- *Zoom* and *turned camera*, each on its pairs in `framing`: the rule stays only if one shot does **not**
  do for both in more than half of them, with the whole interval. Otherwise it cuts as many good series as
  bad ones, and goes.

**Reported, not decisive.** `zebras`: how many pairs that show the same animal are cut, and how many that
share none are joined. The bursts of `archive` are no test of grouping: while the parts were counted, it
was seen from times and zoom that the rules cut 77 of the 113.

**Expected intervals** (95%, `score.py expect`: three quarters birds, correlation 0.1 within a person), in
points, for dev and test-1: wrongly joined ±4 and ±5 at 10%, with `flickr` alone ±7; wrongly cut ±12; zoom
±13 and ±14; the turned camera ±15 and ±18. So a part shows that beaker passes if it joins 5% wrongly, but
not if it joins 7%; and that the camera's turn is a good reason to cut if it is one in 7 of 10 pairs.

## 2. Is the kept shot the one a person would keep?

For `archive` and `commons` each series gets a folder of its own and `--gap 1000000`; what the zoom still
cuts counts as separate series. Of `commons` only shots count that the labellers put in one series. For the
rejects, beaker groups as it does for users.

**Metrics**, on birds:
- *Chance*: how likely a kept or marked shot ranks above another of its series. A random order gives 50%.
- *First*: how often the shot in first place is the kept one. In `archive` a random shot is in 12 to 14%.
- *Rejects*: among series of `flickr`, `pairs` and `archive` in which the labellers reject one shot and not
  another, how often beaker keeps a reject.

**Alternatives.** A random shot, the first, the middle one, the largest file, the best by PaQ-2-PiQ, the
least blur of the whole photo. Dev shows which is the strongest; the tests compare with that one.

**Failure:**
- *Chance* is not above 50% with the whole interval in `archive` and in `commons`: the choice has not earned
  its place, and the first shot is as good.
- The strongest alternative does as well or better in both: it replaces the rule. If the two disagree, the
  result holds for one photographer, and is reported so.
- Beaker keeps a reject in more than 20% of the series, or no less often than the first shot is one.
  At one in five, a user has to check every series himself. Here the estimate decides, not its interval,
  which will be wide.

**Expected intervals.** *Chance*: ±10 points in `archive` (37 series in test-1), ±8 to 9 in `commons`,
before the labellers leave some out. A part can show that the choice beats chance if the truth is above
some 60%, but not which of two good rules is better. *Rejects*: ±9 at 20% if 75 series have a choice; dev
shows how many do.

## 3. Do the stars mean something?

On the series of question 2.

- **One star.** Failure: in more than 10% of the series both labellers would keep a one-star shot and
  reject the one beaker kept. Then `--xmp` writes no single star, because programs offer to delete those.
- **Five against three.** Failure: labellers do not reject kept shots with three stars more often than
  those with five, the interval of the difference above 0. Then all kept shots get the same stars.

## Every constant

On dev, each is switched off, halved and doubled with the rest unchanged: the pause of 5 s, the 10% of
zoom, the turned camera, the head first, the 32 pixels, the quarter of the area. One that changes no metric
by more than its interval goes. `archive` has no dev part, so only `commons` and the labellers judge the
constants of the choice. Of `flickr` and `pairs` no zoom is known, so only `framing` and `commons` judge
that rule, and nothing tells whether it should cut at 5% already.

One candidate from the [list](../README.md#candidates): judge the eye, or three times its box, where one is
found and has 32 pixels. It is adopted if it raises *chance* in `commons` or lowers *rejects* on dev, the
interval of the difference on one side of 0, and does not make the other worse; and then has to hold in a
test part.

The variants are computed by rules written once more in `score.py`, from what the program says of each
photo. `score.py check` compares them with the program: on all 2,619 photos of dev they give the same series,
order and stars. The final numbers come from the program.

## Subgroups

Pause (up to 1 s, 5 s, 30 s, longer); birds below and above 2% of the picture; one bird or more; phones,
compact cameras, cameras with changeable lenses; dark and bright, by mean brightness; series of 2, 3 to 5,
more; source. Groups of fewer than 30 people are reported without a verdict.

## If it fails

1. An alternative that is as good and simpler replaces the rule.
2. Otherwise the rule is repaired on dev and the next part is opened. Candidates: a pause that follows the
   photographer's rhythm; joining across a pause when the pictures match.
3. If no repair holds, `cull` shows series and order but writes no stars.
4. If that is of no use either, the feature goes. What failed stands under the limits of `cull`.

## What cannot be answered

- **Whether the choice suits photographers in general.** Whole bursts at full size with the
  photographer's pick were found from one person only. The set made for this, Princeton's photo triage
  (15,545 photos, 5,953 series), is gone from its server, and no copy was found. Ten or more photographers
  giving whole shoots and their picks would settle it.
- **Whether fine blur picks well for many people.** `flickr` and `pairs` are too small to show it, and
  `commons` is reduced. Only `archive` has full size.
- **Whether zoom and turning part series of birds.** Tested on subjects of every kind.
- **Whether people agree with the stars.** No published ratings include the shots that were turned down.

## Changed before the first label

On 2026-12-26, before a labeller answered and before anybody looked at a photo, a sheet or a result of a
test part. Not blind to dev: tries of `score.py` with made-up answers printed real results where people's
own labels count, the marks of `commons` and the animals of `zebras`.

- **The zoom was invisible to beaker.** `fetch.py` had written it into the photos in a form that EXIF does
  not allow. It is a fraction now, as cameras write it, and beaker reads every time and every known zoom in
  dev.
- **130 sheets for each part** instead of all pairs, so the intervals of question 1 are wider than planned.
- **A new detector**, with a threshold of its own for each class. The rules of `cull` did not change; their
  description above did, because it had the 32 pixels in the wrong place.
- **More is asked and fixed**: controls and repeats; which pairs are better or have a fault; the eye as a
  candidate; an alternative may join at most 2 points more wrongly; *rejects* are decided by the estimate.
- **Provisional** until a person has answered.

## Changed after dev, before test-1

Written on 2026-12-26 from dev alone. No photo, sheet or result of test-1 was looked at. One thing reached
the author of this section nonetheless: the judges' remarks on their work name some questions of test-1 and
some answers, but no totals.

**Changes to the program.** `now` is the program before them, `frozen` the one after.

| Rule | Dev | Change |
|---|---|---|
| zoom of more than 10% | one shot does not do for both in 33% (18 to 48): fails | only more than twice the focal length: 74% (44 to 100). From 10% to twice: 17% (4 to 31) |
| birds of less than a quarter of the largest one's area | changes 3 kept shots of 351, and no metric | gone |
| heads and birds of fewer than 32 pixels last | changes 72 kept shots of 351, and no metric | gone |
| three stars for a kept shot that is not sharp | rejected no more often than those with five: −2.8 points (−7.9 to 2.1) | gone, all kept shots get five |
| a head first | without it, 43 points (12 to 73) more rejects are kept, once the other two are gone | stays |
| the eye, or three times its box | no metric rises by more than its interval | not adopted |

**What is compared on test-1**, in one go:

    score.py report DIR --part test-1 --variants frozen now --rules zoom=0.5,area=0,smallest=0 --open

`frozen` and `now` are answers of the two programs. The rest is computed from the facts by the rules of
`frozen` with one thing changed.

| Rule | Passes | Otherwise |
|---|---|---|
| pause of 5 s | *wrongly joined* below 10% with the whole interval, in the source that decides. If test-1 leaves it undecided, dev and test-1 together decide, for the 5 s were chosen on neither | the default becomes 2 s, and is held to the same test |
| zoom of more than twice | one does not do for both in more than half, with the whole interval | below half: the rule goes. Above it, but not with the whole interval: undecided, stays |
| turned camera | the same; if test-1 leaves it undecided, dev and test-1 together | the same |
| choice | *chance* above 50% with the whole interval in `archive` and in `commons` | in one of them: it stays, and holds for that one only. In none: the first shot is kept |
| choice against the strongest alternative of dev, the least blur of the whole photo | better in one of the two at least | as good or better in both: the alternative replaces the rule |
| kept rejects | in at most 20% of the series, and less often than the first shot is one | the documents say how often, and promise no choice that can be trusted unseen |
| one star | in at most 10% of the series both judges would keep a one-star shot and reject the kept one | no more single stars |

**Two criteria are other than before**, both because a lost moment costs more than one more photo to look at:

- *Pause*. An undecided 5 s would have stayed. Now it has to pass, or 2 s replaces it. On dev 5 s joins 7% (3
  to 13) wrongly in `flickr` and 22% (15 to 30) in `pairs`; 2 s joins 5% (2 to 9) wrongly in `flickr`.
- *Turned camera, zoom*. An undecided rule would have gone. That weighs a lost moment like one more photo,
  against the 10% allowed above. On dev the camera's turn is a good reason in 52% (37 to 68), so this
  change is what keeps the rule. The verdict by the first criterion is reported all the same.

**Reported besides:** each judge alone; the pause in steps; how many photos are left to look at; how often the
kept shot is one that a judge would keep. Of 21 pairs on the sheets of test-1 the zoom more than doubles, as
the focal lengths say, so that rule can pass only if it is right in some three of four.

# Second round

Written on 2026-12-26, before anything of test-2 was labelled. The rules for the detector, for sharpness and for
series, evaluated apart so far, are now one program, that of commit 17c501b. This round measures it on test-2
and settles what the first left open. Nobody has seen a photo, sheet, label or answer of test-2; only its
capture times were counted.

[second.py](second.py) draws the questions, computes every number, and says what follows from it by the tables
below. It was tried on dev, with answers drawn by lot. `score.py check` finds the same series, order and stars
as the program on all 2,619 photos of dev. Judges, sheets and the meaning of *wrongly joined* and *wrongly cut*
are those of the first round, and the results are as provisional until a person has answered.

## 1. Which shot of a series is kept?

This matters most, because the rule for small heads was removed on dev and then missed on test-1.

| | Rule | Dev: series in which it keeps another shot than A | by people |
|---|---|---|---|
| A | The program: a head before a bird without one, then the least blur. Of a head the middle 60% is measured | | |
| B | A, but what has fewer than 32 measured pixels comes last, the largest first: heads under 54 pixels | 55 | 49 |
| C | A, but the whole box of the head is measured, as in the first round | 59 | 52 |
| D | A without "a head before a bird without one" | 22 | 21 |
| E | The first shot | 158 | 125 |
| F | The best by PaQ-2-PiQ of those with a bird; only in series of two shots | 124 | 113 |

Dev has 320 series of two shots or more (`second.py cases`). They are those that the program makes of `flickr`
and `pairs`. The series of `commons` are known, so there a pause ends none.

**Cases.** Where two rules keep the same shot, no judge can tell them apart. So every series of dev and of
test-2 in which an alternative keeps another shot is asked about, with these two shots beside each other. In
`commons`, where they may be 30 s apart, a case counts only if the judge says that one of them would do for
both.

**Metrics.** Each judge counts half.
- *Preference*: the share of cases in which A's shot is the one to keep; "either" is a half. At 50% the rules
  are equally good.
- *Spoilt*: in how many more of the cases A's shot is thrown away for a fault than the other's.

**Pooled: dev and test-2.** Dev is not neutral: on it the rule for small heads went and "a head first" stayed.
So test-2 alone must not contradict it. Test-1 stays out, since it raised the question about B. C is judged
without the people in `commons` whose photos ../sharpness used to choose the middle 60%, 12 in dev and 15 in
test-2 (`fetch.py known`).

| On dev and test-2 together | B, C, F: a rule, a measurement or a model more | D, E: simpler |
|---|---|---|
| *Preference* below 50% with the whole interval, on test-2 alone not above 50%, and A has not clearly fewer *spoilt* | replaces A | replaces A |
| Otherwise *preference* at most 50%, and A has not clearly fewer *spoilt* | A stays | replaces A; E only if in test-2 neither the marked nor the finished shots rank higher with A |
| Anything else | A stays | A stays |

B also replaces A if A has clearly more *spoilt*, on test-2 alone not fewer, and *preference* is not clearly for
A. "Clearly" is with the whole 95% interval. Unless one of the metrics is clearly for A, the documents call the
comparison undecided. If more than one passes, the one with the lowest *preference* for A replaces it, and the
others wait for test-3: five comparisons give luck five chances. What a change means:

- B: the rule goes back into `series.rs`. D: least blur decides, whatever was measured.
- C: `cull` measures the whole head for the order, while "sharp", "soft" and "blurred" stay with its middle.
- E: `cull` keeps the first shot and the documents say that it does not choose. F: `cull` also runs the quality
  model.

**Expected intervals** of the preference, if test-2 has as many cases as dev: ±11 points for B, ±10 for C, ±16
for D, ±6 for E, ±7 for F. So only a large fault of "a head first" would show.

Reported besides: each judge, each source, each part, and for B the cases in which both shots have few pixels.

## 2. How long may a pause be?

2 s, as now, or 1 s. *Wrongly joined* has to be below 10% with the whole interval, in `flickr` and `pairs`
together, or in `flickr` alone if they differ by more than their intervals.

| | Done |
|---|---|
| 2 s passes | it stays |
| only 1 s passes | it becomes the default |
| neither passes | 2 s stays, and the documents give the number |

**Pooled: test-1 and test-2.** Neither pause was chosen on test-1: 1 s is among the alternatives of the first
plan, and 2 s was taken on the evidence of dev before test-1 was opened. Dev stays out because 2 s was chosen on
it. Test-1 alone is known, 14% (6 to 22) for 2 s and 13% (3 to 26) for 1 s, so test-2 is reported alone too.

All pairs of test-2 that the program joins are asked about: 282 by 179 people up to 2 s, 189 by 111 up to 1 s.
By themselves they give ±4 and ±5 points at 10%. So a pause passes only if the truth is some 6% or less.

**Whole seconds.** All photos of `flickr` and `pairs` have times in whole seconds. "Up to 2 s" there includes
pauses of nearly 3 s, which a camera that notes fractions would not join. So the share is also reckoned for
exact times, with the pairs at the limit counted half. This is reported and decides nothing.

## 3. How often is a spoilt shot kept, and the marked one found?

For the README, so nothing hangs on it. Of A and each alternative, on test-2 alone and with test-1:

- of the series in which a judge throws away one shot and not another, and of all series, how many keep a spoilt
  one. Series of `flickr` and `pairs`; a series of two shots comes from the questions about two, a longer one
  from those about more;
- how often the shot that people marked (`commons`) or the photographer finished (`archive`) stands above
  another one, and comes first. `archive` needs no judges.

The README gets the numbers of both parts together, because spoilt shots are rare. Test-1 did not shape the
order of the shots. It did end the rule of the turned camera and bring the 2 s, as fixed beforehand, so for
question 4 it is not quite neutral; that is why test-2 stands beside it. If a rule of question 1 changes, the
README gets the numbers of the new one, and if the pause does, all are computed with it.

## 4. Whole outings

For the README, of `flickr`, on test-2 alone and with test-1: how many photos are left if one of each series is
kept, how many pairs are joined wrongly, and how many cut wrongly.

## Sample

| Test-2 | Asked |
|---|---|
| pairs that the program joins, `flickr` and `pairs` | all |
| pairs of `flickr` that it cuts: up to 5 s, up to 30 s, longer | at most 60, 60 and 20, drawn by hash and weighted back; fewer, but at least 20 each, if the sheets are too many |
| series of `commons` | all |
| series of `flickr`, three shots or more | all |
| cases of question 1 in longer series, if not among these | all |

Dev is a set of sheets of its own with the 271 pairs of question 1. Its answers from the first round are not
used, since other judges gave them, but show how steady judges are. Each set has at most 130 sheets, at least 40
controls, and a tenth of the questions twice, with at least a third of the sheets of their kind between them.
New among the controls is a blur a third as strong, because in the first round nobody missed one; there it
counts only that the other shot is preferred.

The [instructions](INSTRUCTIONS.md) now say what counts for the better shot, and that shots can come up again.

Not asked again: the turned camera, the zoom, the stars. Test-3 stays closed.
