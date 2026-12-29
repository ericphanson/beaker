# Culling: plan

**The results are in [RESULTS.md](RESULTS.md).** Written before any judge saw a sheet and before a rule was compared with their answers. What dev said, the
first rule and the sample of the test were added on 2026-12-27, before beaker ran on a sealed part. The author's own
shots then [chose another rule](#before-the-opening-large-heads), before anybody had seen what the test says. The
[protocol](../README.md) applies. Culling is to remove the shots that are blurred or out of focus. Today `cull`
keeps the best shot of each series, even if every shot of it is blurred, and a single blurred shot gets five stars.

1. [Which shots does `cull` throw out because the bird is not sharp?](#1-what-is-thrown-out) The main question.
2. [By what are the shots of a series ordered?](#2-the-order)

| File | What it does |
|---|---|
| `fetch.py`, `shoots.parquet` | whole shoots from Flickr: chooses, splits, downloads; the list has checksums |
| `rules.py`, `test_rules.py` | runs the program, applies the rules, makes every number; tests on made-up answers |
| `sheets.py`, [INSTRUCTIONS.md](INSTRUCTIONS.md) | makes the sheets for the judges, reads what they answer |
| `order.py`, `test_order.py` | the same for question 2, with the scripts of [`series/`](../series/PLAN.md) |
| `results/` | the numbers |
| `labels/` | the author's answers, the judges' answers, photos left out and why |

## What was known before

Beaker's author judged [30 photos](labels/author.csv) of iNaturalist, one per photographer, spread over beaker's blur:
imagine that it is your photo, and judge only how sharp the bird is. Of these, 19 were deleted, 3 kept, and 8 left as unsure. Among
the 19 are one that beaker calls sharp and ten that it calls soft. So the author is stricter than beaker's words, and does not
make allowance for a bird of few pixels; the judges of [`sharpness/`](../sharpness/RESULTS.md) were asked to.

*e* is the width of an edge in pixels, *s* the size of the head: the root of width times height of its box. Of two
photos that got different answers, the better liked one comes first in 83% by 1/e, 91% by s/e and 93% by √s/e
(`rules.py known`). These photos are few, and the measures were tried on them and on 34 photos of the author's own. They are
development data and never test data.

## Data

| Part | Source | |
|---|---|---|
| dev | `sharpness/` dev, test1, test2: birds of Wikimedia Commons and iNaturalist | opened before, for other questions |
| dev | `shoots-dev`: whole shoots from Flickr | see below |
| test | `sharpness/` test3: the same two sources | sealed |
| test | `shoots-test`: whole shoots | sealed |

**Whole shoots.** What people upload is mostly what they like. To see what a camera brings home, `fetch.py` looks for
runs of four shots or more by one person whose file numbers have no gap, at most 5 s apart: there nothing was held
back. At least one title or tag has to name a bird. Of these, only runs in which beaker finds a bird in at least half
the shots count. All photos are under Creative Commons licences, named in the list; many forbid commercial use or
changes, so neither photos nor sheets are passed on.

**Split.** By person. Whoever is in an opened part of [`series/`](../series/PLAN.md), or whose photos somebody has
looked at, is in `shoots-dev`. The others are in `shoots-test`, 18 of them also in the closed test-3 of
`series/`, which is opened at the same time. Runs with a photo like one that beaker was trained on are out.

| | Photos | Runs | People |
|---|---|---|---|
| `shoots-dev` | 1,646 | 237 | 81 |
| … runs with birds | 677 | 112 | 52 |
| `shoots-test` | 654 | 102 | 41 |

How many of the test runs have birds is not known. If it is the same share, about 48 runs. 489 runs were found, but
145 are no longer on Flickr. A run that is only partly there is out, since somebody may have deleted the bad shots.

Nobody sees a photo of the test, and beaker does not run on it, until the rule and this plan are frozen.

## Labels

Two AI judges who work alone answer about each photo: `keep`, `unsure` or `delete`, how sharp the bird is, and what of
it is there. They read ten of the author's 30 answers as the standard; the other 20 are among the sheets, unmarked.

A photo that **both keep is a good shot**, one that **both delete is a dud**. The rest is reported, but throwing it out
is neither right nor wrong.

- **Sheet.** The whole photo, and beside it the head, or the bird if no head was found, enlarged up to three times by
  repeating pixels, never smoothed. A head too large for that is shown made smaller and in part at its own size, so
  that the sheet favours neither the width of edges nor the detail.
- **Sample.** From each photographer at most two photos, drawn by hash, never two of one series. They are the pool, and
  every share stands for it. It is divided by source and by what the rules say: *below* or *above* every
  plausible limit, *near* one, where the rules *disagree*, *no head*, *no bird*. Plausible are limits on √s/e
  from 6.5 to 18, and limits on the others that throw out as many heads. Below, near and above are drawn in part, and
  each photo counts for as many as it stands for.
- **Left out:** photos in which a person can be recognised ([list](labels/left-out.csv)), and 75 in which the
  rules judge different birds, since a sheet shows one.
- **Checks.** A tenth is asked twice, half a set apart and mirrored. 24 controls: 12 heads that the judges of
  `sharpness/` called sharp, as they are and blurred by 1/40 or 1/120 of the head's size.

| Stratum | Commons | iNaturalist | Flickr |
|---|---|---|---|
| above | 14 of 55 | 8 of 20 | 2 |
| near, likely good | 16 of 46 | 32 of 82 | 6 |
| disagree, likely good | 34 of 87 | 46 of 122 | 6 |
| disagree, likely dud | 5 of 11 | 46 of 422 | 29 |
| near, likely dud | 1 of 3 | 14 of 202 | 5 |
| below | – | 10 of 328 | 3 |
| no head | – | 8 of 154 | 13 |
| no bird | 2 of 8 | 6 of 94 | 5 |

The pool has 1,703 photos; of Flickr all are drawn. "Likely good" is √s/e from 10.7, about halfway between the lowest
value that the author keeps and the highest but one that the author deletes. With the author's 20, 33 repeats and the controls,
that makes 388 items on 130 sheets. The SHA-256 of the key, which the judges do not get, is
`099029434cf3c13e0006bb5aa9616f55d3ef00b2cbf3fd86fc84c88e8d953efe`.

**Expected intervals**, if the judges draw the line where the author does (`sheets.py expect`): about 120 good shots,
worth 103 because of their weights. If 4% are lost, the interval is 1 to 10%, so a rule passes the test only if it
loses hardly more. If 60% of the duds are caught, it is 43 to 76%. A single source or kind of head gives no firm answer.

**The judges count** if each deletes at least 5 of the 6 strongly blurred controls, keeps at least half of the 12
untouched ones, and answers alike when asked twice in at least 70%. If a judge fails, another takes the job. Their
agreement with each other and with the author's 20 answers is reported as weighted kappa. If one of them keeps more
than a quarter of what the author deletes, the author is stricter than the judges, and the documents say so beside every number.

**On dev both count.** They deleted 6 of 6 and 6 of 6 of the strongly blurred controls, kept 12 and 12 of the 12
untouched ones, and answered alike in 32 and 31 of 33 photos asked twice. Their kappa with each other is 0.89, with
the author's 20 answers 0.77 and 0.55. Neither is clearly stricter or laxer than the author: of the 13 that the author deletes,
they keep none. Where they differ from the author, one is laxer once; the other is laxer three times and stricter three
times, each time by one step. So their answers are used as they are. Both had seen a list of the author's 30 photos by
their numbers, but no sheet has such a number.

**A second opinion:** the judges of `sharpness/` said of heads in the same parts whether they are sharp, soft
or blurred, but were asked to allow for few pixels. How c, d and e tell their "sharp" from the rest is reported
(`rules.py opinion`) and decides nothing.

## 1. What is thrown out

| Rule | Throws out a photo if its best head has |
|---|---|
| a | nothing: today's |
| b | the word "blurred" |
| c | 1/e below a limit: edges too wide |
| d | s/e below a limit: too few real pixels across the head, nearly the `resolved` of the JSON |
| e | √s/e below a limit: between the two |

No other rule, exponent or model is tried. A limit is a round number: steps of 0.05, 10 and 0.5.

A mistake is not symmetric. A good shot thrown out may be missed for ever, a dud kept costs a glance. `cull` deletes no
file, but its copies and stars leave the shot out.

**Metrics**, each over photos and over photographers, who then weigh the same:

- *lost*: of the good shots, the share thrown out;
- *caught*: of the duds, the share thrown out.

Photos in which beaker finds no bird are not counted, since `cull` never keeps them.

**On dev**, in this order (`rules.py report`):

1. The limit of each rule is the largest round one that loses at most 3% of the good shots, by photos. That is less
   than the test allows, because a fitted limit does worse on new photos.
2. c, d and e are compared by the duds caught, averaged over all limits that lose up to 10%. A single point would hang
   on two or three photos.
3. The best one is taken if it beats the others with the whole interval. Otherwise the first of d, c, e that is not
   clearly worse than it: d can be explained in one sentence and settles question 2, c is what beaker shows today.
4. The rule stays only if it catches clearly more than b does at the same loss. Otherwise b is taken.
5. The limit must not throw out any of the three photos that the author keeps. If it does, it is lowered.

**What dev said** ([numbers](results/dev.csv)): 298 photos with a bird by 263 people, of them 89 good shots and 126
duds. In brackets the 95% interval.

| Rule | Lost, of photos | of photographers | Caught, of photos | of photographers |
|---|---|---|---|---|
| the word "blurred" | 0% (0 to 4) | 0% (0 to 4) | 16% (7 to 29) | 9% (4 to 15) |
| 1/e below 0.65 | 2% (0 to 8) | 2% (0 to 8) | 43% (29 to 57) | 23% (15 to 31) |
| √s/e below 11.5 | 3% (0 to 9) | 5% (1 to 12) | 81% (69 to 90) | 71% (62 to 79) |
| s/e below 160 | 3% (0 to 9) | 5% (1 to 12) | 84% (72 to 93) | 82% (74 to 89) |
| **s/e below 150** | 2% (0 to 8) | 4% (0 to 10) | 83% (71 to 92) | 81% (73 to 88) |

At the same loss, s/e catches 34 points more than 1/e (21 to 47), as many as √s/e (−1 to 3), and 53 more than the
word (40 to 74). So by the plan the rule is s/e, with a limit of 160.

150 is easier to remember than 160, loses no more and catches 1 point less, so the first rule was: a shot is thrown out
if s/e is below 150 for every head in it. It held until the next section.

### Before the opening: large heads

Added on 2026-12-27 at 07:00 UTC. The rule above was frozen and the program had run on the test, but nobody had
seen an answer or a photo of it, and of its numbers only the detail of five photos in the list for the author's
page. The author had not yet judged the photos below.

**What was missed.** The duds of dev have small heads. Only 13 of the 126 have one from 200 px. A long lens gives larger
ones: in 35 shots of the author's own, two birds in bursts, the heads measure 470 to 1,330 px. They are not published,
and were known before. Nine were noted down as soft at a first look, and s/e below 150 throws out none of those with a
head. The plan had compared the rules over all duds together, so it could not show this. √s/e catches as many duds on
dev and more of the large ones.

| Caught on dev | Heads under 200 px (93 duds) | from 200 px (13 duds) |
|---|---|---|
| s/e below 150 | 99% (90 to 100) | 79% (39 to 98) |
| √s/e below 11.5 | 95% (83 to 99) | 94% (55 to 100) |
| 1/e below 0.65 | 43% (25 to 59) | 94% (55 to 100) |

**So the author judges the 35 shots**, seen as the head and at full size: delete, unsure or keep. Then c, d and e are compared
once more, with the limits that dev gave them (0.65, 150 and 11.5), none of which is moved:

1. A rule that throws out more than one of the shots that the author keeps is out.
2. For each of the others: the mean of three shares caught, of dev's duds with small heads, of those with large heads, and
   of the shots that the author deletes. The highest wins. d stays if the winner is less than 5 points ahead.
3. If the author gives no answers, the notes of the first look stand in for them, and the results say so.

Shots without a head do not count. The 35 shots come from one person, so they choose between the rules and prove
nothing. Nor was the outcome wide open: when these steps were written it was known that √s/e throws out 4 of the 8 heads
noted as soft, and none noted as sharp. The test decides about the chosen rule by the table below, which does not
change. Its sample was drawn for s/e, but the weights hold for any rule. The other rules' numbers are reported beside it.

Question 2 keeps s/e as W, whichever rule wins here, because its sheets were drawn for that.

**What the author said**, by 12:05 UTC on 2026-12-27: 15 keep, 6 unsure, 14 delete, one of these without a head
([counts](results/own.csv), `rules.py own`).

| Thrown out | Kept | Unsure | Deleted | Small heads, dev | Large heads, dev | Mean of the last three |
|---|---|---|---|---|---|---|
| 1/e below 0.65 | **6 of 15** | 4 of 6 | 11 of 13 | 43% | 94% | 74%, but it is out |
| s/e below 150 | 0 of 15 | 0 of 6 | 0 of 13 | 99% | 79% | 59% |
| **√s/e below 11.5** | 0 of 15 | 0 of 6 | 5 of 13 | 95% | 94% | **76%** |

1/e falls at step 1. √s/e is 16 points ahead of s/e, more than the 5 of step 2, and takes its place.

**The rule: a shot is thrown out if no head in it has a detail of 11.5.** The detail is √s/e: the root of the head's size,
divided by the width of its edges, both in pixels. So a head four times as large may have edges twice as wide: 0.9 px
in one of 100 px, 1.7 in one of 400. `cull` has it as `--min-detail 11.5`, where `0` throws nothing out, and `detect` prints
each head's detail. s/e, which was called so before, is no longer shown.

Of the author's 30 photos of iNaturalist it throws out 18 of the 19 that the author deletes, 5 of the 8 unsure ones, and
none of the 3 kept ones.

**Weak spots**, known beforehand:

- *The author's own duds*: 8 of 13 stay. No limit was tried on them, since they had only to choose between rules.
- *Heads under 200 px*: 4 of their 10 good shots are lost, of the 79 of larger heads none. Such heads are most of the
  duds, too: if they were left alone, only 11% would be caught.
- *It loses more than s/e did*: on dev 2.8% of the good shots over photos and 4.8% over photographers, just under the 5%
  that the test allows. By `rules.py limits` 11 would lose 1.3% and 2.4% and catch 1 and 3 points less. The limit stays,
  because the steps above were fixed without a choice of it.
- *Small copies*: in the shoots, copies of 1,024 px, 465 of 677 photos are thrown out. Of the 64 with a bird
  that the judges were asked about, both delete 40 and keep 7; the rule throws out 26 and 2 of these.

### The test

**On the test**, once, with the rule and limit frozen in `rules.py`:

| | Result |
|---|---|
| *lost* at most 5% by the estimate and 10% by the end of its interval, over photos and over photographers; *caught* at least 25% by the estimate and 10% by the start of its interval | **passes**, becomes the default |
| *lost* above 5% by the estimate, or *caught* below 25% | **fails**: `cull` throws nothing out, shows each shot's detail, and the documents say that beaker cannot tell |
| anything else | **not shown**: the rule is there as an option, off unless asked for |

The limit is not changed on the test. Shares are compared as they are, not rounded.

What is done then:

| | `cull` and the window | Documents |
|---|---|---|
| passes | stay as they are now | the numbers of the test replace those of dev |
| fails | throw nothing out; `--min-detail` goes, the detail is still shown | beaker cannot tell a dud from a good shot |
| not shown | `--min-detail` stays, with 0 as its default | what the option did on the test, and that it is not proven |

**Sample of the test** (`sheets.py expect EVAL --part test`): one round of at most 130 sheets. The strata are those of
the rule that was frozen when it was drawn, s/e below and above 150 and "far" from half and from twice that. Nearly
all photos above it are asked about, most of those down to 75, and few of the rest, where dev had no good shot. If
test3 is like dev:

| Stratum | Commons | iNaturalist | Flickr |
|---|---|---|---|
| far above | 79 of 92 | 13 | 2 |
| above | 25 | 51 | 3 |
| below | 8 | 79 of 110 | 7 |
| far below | 2 | 20 of 217 | 15 |
| no head | – | 8 of 51 | 7 |
| no bird | 5 | 6 of 31 | 3 |

With a tenth asked twice and 24 new controls that makes 390 items. About 119 of them will be good shots, and 106 duds,
worth 46 because of their weights. If all good shots weighed the same, the rule would pass with up to 5 lost, and fail
from 6 on. If 4% are really lost, it passes in two of three cases; if 4.8%, as √s/e does on dev over photographers, in
one of two. For s/e, with 3.6%, it would have been three of four. If 80% of the duds are caught, the interval is 66 to 90%.

**Subgroups:** heads below and from 200 px, the three sources, photos that their photographers call blurry. A subgroup
fails if its whole interval of *lost* is above 10%; the rule then leaves such photos alone, or if beaker cannot know
that a photo belongs to it, the documents name it. If a size of head is left alone, the rest has to pass by the
table above, or the rule is only an option ("not shown"). For small heads that may well happen. If the truth is 3 in 10,
as on dev, one of three such tests loses 4 of 10, and then they are left alone. But most duds have small heads, so the
rest would catch too little, and the rule would be off by default.

**The author** answers about 30 photos of iNaturalist that are also on the sheets, one per photographer, two thirds of
them with s/e between 100 and 225 (`sheets.py page`, drawn for the first rule). The answers are reported beside the rule
and the judges, by the measures above, and decide nothing, because they are few.

**Fixed whatever the rule:**

- *A whole series is thrown out:* none of its shots is kept. `cull` says so for the series and at the end, with the
  number of shots, so that nobody takes the silence for an empty card. A single shot is a series of one.
- *Only a part is thrown out:* the best of the others is kept, by the order of question 2.
- *Beaker finds a bird but no head:* the rules do not apply, since all of them were made for heads. Today such a shot
  is kept if none of its series has a head. That stays: it does not take the place of a blurred head. How many of them
  both judges delete is reported.
- *Beaker finds no bird:* today such a shot is never kept and gets no stars. That stays. How many of them both judges
  keep is reported, and if it is over 10%, `cull` has to name these shots as not looked at, instead of leaving them out
  in silence.

## 2. The order

Of the shots of a series, `cull` puts the one with the narrowest edges first: order A, by 1/e. In
[`series/`](../series/RESULTS.md#width-or-detail) judges preferred order G, by s/e, in 65% of the series in which it
is another shot. The marks on Wikimedia Commons stopped it. That reason
[fell](../series/RESULTS.md#one-photo-in-two-versions) when photos in two versions were left out, though not if only
nearly identical files count as such.

**The candidate** W orders by s/e, so it is G. It was to be the measure that question 1 chooses, and the sheets were drawn
when that was s/e. By √s/e nobody was asked.

**Cases.** All series of `series/` test-3 in which A and W put another shot first, from every source with birds; or
if they need more than 130 sheets, a random part by hash. No doubles: `../series/doubles.py` finds them, with its
border of 0.97 as it is. Judges, sheets and question are those of the [second round](../series/PLAN.md) there: which would you keep, if only one? `a`, `b` or `ab`, where `ab` is a half
for each. Test-3 decides alone, because the other parts are known.

| On test-3 | Result |
|---|---|
| judges keep the shot of A in less than 50%, with the whole interval; the shot of W is not clearly more often spoilt; marked shots do not stand clearly lower with W, neither on test-3 nor on all four parts together, without doubles | W **replaces** A in `cull`, the window and `detect` |
| anything else | A **stays**, and the documents give the numbers |

"Clearly" is with the whole 95% interval. If dev repeats itself, with 35% for A in about 100 cases, the interval is
25 to 45%.

**Cases on the open parts.** Dev, test-1 and test-2 have 84, 108 and 95 such cases without doubles (`order.py
cases`), 28 and 21 of the last two in `archive`, which one person took. Whole people are drawn for the intervals, so this one
counts once; the share without `archive` is reported. All series of Commons are asked about too, 51 people's, because
the marks need to know which shots are one series. If W replaces A, a series still keeps only shots with enough detail,
and `detect` still shows both numbers. If A stays, nothing changes. `order.py`, tried on test-2, gives the numbers that
the second round published.

Question 2 is asked whatever question 1 brings on the test, and the reverse. If one fails, the other stands.

## Opening

`sharpness/` test3, `shoots-test` and `series/` test-3 are opened together, once. Before that, the limit goes into
`rules.py`, and it is committed with this plan. Then the program runs on the test, and the sheets are drawn, unseen:
`sheets.py draw EVAL --part test` and `order.py sheets EVAL`. What they print goes to a file that is read with the
results. Two new judges answer, `rules.py report EVAL --part test --open` and `order.py report EVAL --open` reckon.
Every opening is in [OPENED.md](OPENED.md).

- **People in photos.** Whoever draws the sheets may not look at them, so photos in which somebody can be recognised are
  not left out, as they were on dev. Sheets are not passed on. Whoever shows a photo of the test looks for people first.
- **Commons is slow**, so of each photographer in test3 only the first two photos by the pool's hash are downloaded, first
  one of each, then the second ones, until the sheets are drawn. More than two are never drawn, but where one is unfit,
  no other takes its place.
- **The program** is built from commit 9326b41 with `cargo build --profile fast -p beaker-cli`. Its SHA-256 is
  `022fbf630ac6c72f37544584cab5a44bfaf5733f62832c55cdc4b25bfc093988`. Of all 4,153 photos of dev it throws out and
  keeps the same as `rules.py`, asked with the stored answers of `detect` (`rules.py check --lines`). 600 of them it
  also got as photos, and said the same detail. The first rule was in a program built from 825f66a.

## Limits known beforehand

- Two AI judges stand in for photographers. Their standard is one photographer's, from ten photos.
- The author saw the heads enlarged with smoothing, the judges see repeated pixels.
- The shoots are copies of 1,024 px, not files from a camera. Large heads at full size come from Commons, whose photos
  were good enough to be nominated.
- In 104 of the 237 runs of dev and 35 of the 102 of the test, times look like those of an upload. For them only the
  numbers of the files show that nothing was held back.
- Some runs show aeroplanes or feeders, because beaker saw birds in them. They stay in, as they would in a camera.
- Whether somebody on Flickr is also on Commons or iNaturalist under another name cannot be seen.
- iNaturalist gives most duds, often taken with a phone or through a telescope.
