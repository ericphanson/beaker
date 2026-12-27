# Culling: plan

Written before any judge saw a sheet and before a rule was compared with their answers. The
[protocol](../README.md) applies. Culling is to remove the shots that are blurred or out of focus. Today `cull`
keeps the best shot of each series, even if every shot of it is blurred, and a single blurred shot gets five stars.

1. [Which shots does `cull` throw out because the bird is not sharp?](#1-what-is-thrown-out) The main question.
2. [By what are the shots of a series ordered?](#2-the-order)

| File | What it does |
|---|---|
| `fetch.py`, `shoots.parquet` | whole shoots from Flickr: chooses, splits, downloads; the list has checksums |
| `rules.py`, `test_rules.py` | runs the program, applies the rules, makes every number; tests on made-up answers |
| `sheets.py`, [INSTRUCTIONS.md](INSTRUCTIONS.md) | makes the sheets for the judges, reads what they answer |
| `labels/` | the author's answers, the judges' answers, photos left out and why |

## What was known before

Beaker's author judged [30 photos](labels/author.csv) of iNaturalist, one per photographer, spread over beaker's blur:
imagine that it is your photo, and judge only how sharp the bird is. He deletes 19, keeps 3, and is unsure of 8. Among
the 19 are one that beaker calls sharp and ten that it calls soft. So he is stricter than beaker's words. He does not
make allowance for a bird of few pixels; the judges of [`sharpness/`](../sharpness/RESULTS.md) were asked to.

*e* is the width of an edge in pixels, *s* the size of the head: the root of width times height of its box. Of two
photos that he judged differently, the one that he likes better comes first in 83% by 1/e, 91% by s/e and 93% by √s/e
(`rules.py known`). These photos are few, and the measures were tried on them and on 34 photos of his own. They are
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
value that the author keeps and the highest but one that he deletes. With the author's 20, 33 repeats and the controls,
that makes 388 items on 130 sheets. The SHA-256 of the key, which the judges do not get, is
`099029434cf3c13e0006bb5aa9616f55d3ef00b2cbf3fd86fc84c88e8d953efe`.

**Expected intervals**, if the judges draw the line where the author does (`sheets.py expect`): about 120 good shots,
worth 103 because of their weights. If 4% are lost, the interval is 1 to 10%, so a rule passes the test only if it
loses hardly more. If 60% of the duds are caught, it is 43 to 76%. A single source or kind of head gives no firm answer.

**The judges count** if each deletes at least 5 of the 6 strongly blurred controls, keeps at least half of the 12
untouched ones, and answers alike when asked twice in at least 70%. If a judge fails, another takes the job. Their
agreement with each other and with the author's 20 answers is reported as weighted kappa. If one of them keeps more
than a quarter of what he deletes, he is stricter than the judges, and the documents say so beside every number.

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

**On the test**, once, with the rule and limit frozen in `rules.py`:

| | Result |
|---|---|
| *lost* at most 5% by the estimate and 10% by the end of its interval, over photos and over photographers; *caught* at least 25% by the estimate and 10% by the start of its interval | **passes**, becomes the default |
| *lost* above 5% by the estimate, or *caught* below 25% | **fails**: `cull` throws nothing out, shows each shot's detail, and the documents say that beaker cannot tell |
| anything else | **not shown**: the rule is there as an option, off unless asked for |

The limit is not changed on the test.

**Subgroups:** heads below and from 200 px, the three sources, photos that their photographers call blurry. A subgroup
fails if its whole interval of *lost* is above 10%; the rule then leaves such photos alone, or if beaker cannot know
that a photo belongs to it, the documents name it.

**Fixed whatever the rule:**

- *A whole series is thrown out:* none of its shots is kept. `cull` says so for the series and at the end, with the
  number of shots, so that nobody takes the silence for an empty card. A single shot is a series of one.
- *Only a part is thrown out:* the best of the others is kept, by the order of question 2.
- *Beaker finds a bird but no head:* the rules do not apply, since all of them were made for heads. Today such a shot
  is kept if none of its series has a head. That stays. How many of them both judges delete is reported.
- *Beaker finds no bird:* today such a shot is never kept and gets no stars. That stays. How many of them both judges
  keep is reported, and if it is over 10%, `cull` has to name these shots as not looked at, instead of leaving them out
  in silence.

## 2. The order

Of the shots of a series, `cull` puts the one with the narrowest edges first: order A, by 1/e. In
[`series/`](../series/RESULTS.md#width-or-detail) judges preferred order G, by s/e, in 65% of the series in which it
is another shot. The marks on Wikimedia Commons stopped it. That reason
[fell](../series/RESULTS.md#one-photo-in-two-versions) when photos in two versions were left out, though not if only
nearly identical files count as such.

**The candidate** W orders by the measure that question 1 chooses. If that is c or b, W is G, because the question about
detail is open all the same.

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

Question 2 is asked whatever question 1 brings on the test, and the reverse. If one fails, the other stands.

## Opening

`sharpness/` test3, `shoots-test` and `series/` test-3 are opened together, once. Before that, the limit goes into
`FROZEN` in `rules.py`, and it is committed with this plan. Then the program runs on the test, and `sheets.py` with
`--part test` draws the sample by the same rules: `look`, to leave out photos in which people can be recognised, then
`draw`. Two new judges answer, and `rules.py report EVAL --part test` reckons. Every opening is in
[OPENED.md](OPENED.md).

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
